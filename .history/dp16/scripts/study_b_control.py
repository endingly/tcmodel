"""S0/S1 control retiming study. Operate on the mapped cmodel graph, without RTL."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import subprocess

from study_b_shift import FF, DRIVERS, PERIOD, load_lib, map_cells, netlist, read_graph


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def buffer_tree(cells, size):
    """Drive every sink through a bounded tree, including upper levels of shared controls."""
    loads = defaultdict(list)
    for _, _, pins in cells:
        for pin, wire in pins.items():
            if pin not in DRIVERS and wire != 'clk':
                loads[wire].append((pins, pin))
    for wire, sinks in loads.items():
        while len(sinks) > size:
            parents = []
            for start in range(0, len(sinks), size):
                buf = f'buf{len(cells)}'
                for pins, pin in sinks[start:start+size]:
                    pins[pin] = buf
                parent = dict(A=wire, Y=buf)
                cells.append(('BUFx3', 'b'+buf, parent))
                parents.append((parent, 'A'))
            sinks = parents


def source(j, bit):
    """Position j = (row*2 + col)*16 + k. Use a single source for each A or B."""
    dot, k = divmod(j, 16)
    return (dot//2*2 if bit <= 16 else dot%2)*16 + k


def share_s0(cells):
    # Share only primary A/B, identical preselection logic and the S0 data FF.
    alias, drop = {}, set()
    for _, inst, pins in cells:
        if inst.startswith('src'):
            q = pins['Q']
            pos, bit = map(int, q[1:].split('_rw'))
            leader = source(pos, bit)
            if leader != pos:
                alias[q] = f'x{leader}_rw{bit}'
                drop.add(inst)
    for prefix in ('pre', 'data'):
        table = {}
        for kind, inst, pins in cells:
            if prefix == 'pre' and pins.get('Y', '').startswith('x') and '_rw' in pins['Y']:
                output = 'Y'
            elif prefix == 'data' and inst.startswith('data'):
                output = 'Q'
            else:
                continue
            key = (kind, tuple((pin, alias.get(w, w)) for pin, w in pins.items() if pin != output))
            net = table.setdefault(key, pins[output])
            if net != pins[output]:
                alias[pins[output]] = net
                drop.add(inst)
    return [(kind, inst, {pin: alias.get(w, w) for pin, w in pins.items()})
            for kind, inst, pins in cells if inst not in drop]


def build(graph, count, span, kind, fanout):
    # At edge R operands and four decoded controls are already available.
    # S0 samples at R+1; S1 samples at R+2. Only the latter two FF banks are charged.
    early = kind in ('early', 'combined', 'fork_early')
    dual = kind in ('local', 'combined', 'phase')
    split = kind == 'local'
    base, controls = map_cells(graph, 100000)
    cells = []

    def ff(name, d, q):
        cells.append((FF, name, dict(CLK='clk', D=d, Q=q)))

    for c in controls:
        ff(f'ctrl{c}', f's{c}', f'r{c}')
    if dual or early:
        cells.append(('INVx1', 'inv_pre', dict(A='r2', Y='rn2')))
    for j in range(count):
        unit = f'x{j}_'
        bank = f'p{j//span}_'
        if j % span == 0:
            for c in controls:
                if c == 2 and kind == 'fork_early':
                    # No remaining byte-controlled mux after the register cut.
                    continue
                ff(f'mode{bank}{c}', f'r{c}', bank+f'c{c}')
                if dual and c == 2:
                    ff('mode'+bank+'n2', 'rn2', bank+'n2')
                else:
                    cells.append(('INVx1', f'inv{bank}{c}', dict(A=bank+f'c{c}', Y=bank+f'n{c}')))
            if split:
                ff('mode'+bank+'ic2', 'r2', bank+'ic2')
                ff('mode'+bank+'in2', 'rn2', bank+'in2')

        raw = {f'w{i}' for i in range(1, 33)}
        for w in sorted(raw):
            ff('src'+unit+w, 'd'+unit+w, unit+'r'+w)
        capture = raw.copy()
        pre, aliases = set(), {}
        # Identify the 19 input muxes and two masks on the two 8×4 extensions.
        for _, _, pins in base:
            if ('c2' in pins.values() and raw.intersection(pins.values())):
                pre.add(pins['Y'])
                if pins.get('B1') in ('w9', 'w10', 'w11'):
                    aliases[pins['B1']] = pins['Y']
        require(len(pre) == 21 and len(aliases) == 3, 'input cone changed')
        if early:
            # For wide products the 3×3 corner can reuse the selected A high bits.
            # In byte mode the corner has no consumer. B[10:8] is already shared.
            capture = pre | {f'w{i}' for i in (*range(1, 9), *range(17, 28))}
        for w in sorted(capture):
            ff('data'+unit+w, unit+'r'+w, unit+w)
        for cell, inst, pins in base:
            if inst.startswith(('src', 'ctrl')) or (cell == 'INVx1' and pins['A'] in {f'c{c}' for c in controls}):
                continue
            front = pins.get('Y') in pre

            def connect(w):
                if w == 'clk':
                    return w
                if w.startswith(('c', 'n')) and w[1:].isdigit():
                    if front and early:
                        return 'r2' if w == 'c2' else 'rn2'
                    return bank+('i' if front and split else '')+w
                if early and front:
                    return unit+'r'+w
                if early and w in raw:
                    w = aliases.get(w, w)
                    require(w in capture, 'unlatched raw operand')
                return unit+w

            label = 'dst'+unit+inst[3:] if inst.startswith('dst') else unit+inst
            cells.append((cell, label, {pin: connect(w) for pin, w in pins.items()}))
    if count == 128:
        cells = share_s0(cells)
        require(sum(name.startswith('data') for _, name, _ in cells) ==
                (2848 if early else 1536), 'S0 sharing')
    buffer_tree(cells, fanout)
    return cells


def measure(cells, spec, lib, work, hold=False, extra_paths=(), *, stage_paths=None):
    area, cap, limit, libs = lib
    totals, loads = Counter(), Counter()
    for kind, name, pins in cells:
        if not name.startswith(('ctrl', 'src', 'sink')):
            totals[kind] += 1
        for pin, wire in pins.items():
            if pin not in DRIVERS and wire != 'clk':
                loads[wire] += cap[kind, pin]
    ratio = max(loads[w]/limit[kind, p] for kind, _, pins in cells
                for p, w in pins.items() if p in DRIVERS)
    require(ratio <= 1, 'max capacitance')
    tag = '_'.join(map(str, spec.values()))
    netlist(cells, work / f'{tag}.v')
    commands = libs + [f'read_verilog {tag}.v', 'link_design position',
                       f'create_clock -period {PERIOD} clk', 'set_clock_transition 10 [get_clocks clk]',
                       'report_check_types -max_transition -all_violators']
    paths = [('src', 'src', 'data'), ('ctrl', 'ctrl_mode' if hold else 'ctrl', 'data* mode'),
             ('data', 'data', 'dst'), ('mode', 'mode', 'dst')]
    if hold:
        paths += [('enable', 'ctrl_we', 'data'), ('feedback', 'data', 'data')]
    if stage_paths is not None:
        paths = list(stage_paths)
    paths.extend(extra_paths)
    for label, start, end in paths:
        if start is None and end is None:
            commands += [f'puts BEGIN_{label}', 'report_checks -digits 4']
            continue
        commands += [f'puts BEGIN_{label}', f'report_checks -from [get_cells {{{start}*}}] '
                     f'-to [get_cells {{{end}*}}] -digits 4']
    (work / f'{tag}.tcl').write_text('\n'.join(commands)+'\n')
    p = subprocess.run(['sta', '-no_init', '-exit', f'{tag}.tcl'], cwd=work, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    (work / f'{tag}.log').write_text(p.stdout)
    require(not re.search('Error:|Warning:', p.stdout) and
            'VIOLATED' not in p.stdout.split('BEGIN_')[0], f'check {tag}.log')
    t = {}
    for section in p.stdout.split('BEGIN_')[1:]:
        name = section.splitlines()[0]
        t[name+'_ps'] = round(PERIOD-float(re.search(r'(-?[0-9.]+)\s+slack', section)[1]), 3)
    require(len(t) == len(paths), tag)
    ctrl_bits = sum(name.startswith('mode') for _, name, _ in cells)
    s0 = sum(name.startswith('data') for _, name, _ in cells)
    return dict(spec, s0=s0, ctrl=ctrl_bits, s1=totals[FF]-s0-ctrl_bits, buf=totals['BUFx3'],
                um2=round(sum(area[k]*n for k, n in totals.items()), 5),
                cap_ratio=round(ratio, 4), **t, worst_ps=max(t.values()))


def stimulus(trace, count):
    """Each bit in a Python integer denotes one cycle, LSB first."""
    rng = random.Random(20261218)
    # The first stream changes mode at each instruction boundary. The second is
    # stronger than the ISA: every ordered mode pair is exercised between batches.
    sequence = [0, 0, 1, 0, 2, 0, 3, 1, 1, 2, 1, 3, 2, 2, 3, 3]
    vec = defaultdict(int)
    expected, transitions = [], set()
    reuse = 0
    last_mode = None
    a = [0]*count
    for cycle, (reset, tag, fire, result, per) in enumerate(trace):
        if reset:
            last_mode = None
        mode = (tag//per if per == 128 else sequence[tag % len(sequence)]) % 4
        if tag < 0:
            mode = rng.randrange(4)
        if per == 64 and tag >= 0 and fire >= 0:
            transitions.add((last_mode, mode))
        if tag >= 0:
            if tag % per == 0 or last_mode != mode:
                a = [rng.getrandbits(16) for _ in range(count)]
            else:
                reuse += 1
            last_mode = mode
        b = [rng.getrandbits(16) for _ in range(count)]
        if count == 128:
            a = [a[source(j, 1)] for j in range(count)]
            b = [b[source(j, 17)] for j in range(count)]
        for key in (1, 2, 3, 4):
            vec[f'r{key}'] |= int(bool(key & (1 << mode))) << cycle
        for i, (x, y) in enumerate(zip(a, b)):
            for k in range(32):
                vec[f'x{i}_rw{k+1}'] |= (((x | y << 16) >> k) & 1) << cycle
        if tag >= 0 and cycle+2 < len(trace) and not any(line[0] for line in trace[cycle+1:cycle+3]):
            require(trace[cycle+1][2] == trace[cycle+2][3] == tag, 'R/F/S1 skew')
            expected.append((cycle+2, mode, a, b))
    require(len(transitions) == 16 and reuse > 1000, 'control coverage')
    require(len(expected) == sum(row[3] >= 0 for row in trace), 'unexpected retirement')
    return dict(vec), expected, (1 << len(trace))-1, reuse


def simulate(cells, launch, mask, hazard=False):
    """Evaluate every connection, including both register boundaries and all buffers."""
    values = launch.copy()
    todo = []
    for kind, inst, pins in cells:
        if inst.startswith(('ctrl', 'src')):
            require(pins['Q'] in launch, 'missing launch')
        else:
            todo.append((kind, inst, pins))
    feedback = []
    while todo:
        pending = []
        for kind, inst, p in todo:
            hold = inst.startswith('hold_')
            if any(net not in values for pin, net in p.items()
                   if pin not in DRIVERS and pin != 'CLK' and not (hold and pin == 'B1')):
                pending.append((kind, inst, p))
                continue
            if kind == FF:
                # Deliberate negative control: current booking directly drives old S0 shift.
                delay = 0 if hazard and inst.startswith('mode') and inst.endswith('_2') else 1
                values[p['Q']] = (values[p['D']] << delay) & mask
            elif hold:
                # Solve D[t] = (new[t] & write[t]) | (D[t-1] & hold[t]).
                # A bit represents one cycle. Check against the actual buffered Q below.
                require(kind == 'AO22x1', 'bad feedback gate')
                data = values[p['A1']] & values[p['A2']]
                keep = values[p['B2']]
                require(keep ^ values[p['A2']] == mask, 'non-complementary hold')
                step = 1
                while keep:
                    data |= keep & (data << step)
                    keep &= keep << step
                    step *= 2
                values[p['Y']] = data
                feedback.append(p)
            elif kind in ('OR3x1', 'OR4x1', 'OR5x1', 'AND3x1', 'AND4x1', 'AND5x1'):
                is_or = kind.startswith('OR')
                word = 0 if is_or else mask
                for pin, wire in p.items():
                    if pin != 'Y':
                        word = word | values[wire] if is_or else word & values[wire]
                values[p['Y']] = word
            elif kind == 'OR2x2':
                values[p['Y']] = values[p['A']] | values[p['B']]
            elif kind == 'XOR2x1':
                values[p['Y']] = values[p['A']] ^ values[p['B']]
            elif kind == 'AO21x1':
                values[p['Y']] = (values[p['A1']] & values[p['A2']]) | values[p['B']]
            elif kind == 'AO22x1':
                values[p['Y']] = ((values[p['A1']] & values[p['A2']]) |
                                  (values[p['B1']] & values[p['B2']]))
            else:
                a = values[p['A']]
                if kind == 'BUFx3':
                    values[p['Y']] = a
                elif kind == 'INVx1':
                    values[p['Y']] = mask ^ a
                elif kind == 'AND2x2':
                    values[p['Y']] = a & values[p['B']]
                else:
                    require(kind in ('FAx1', 'HAxp5'), kind)
                    b = values[p['B']]
                    c = values[p['CI']] if 'CI' in p else 0
                    values[p['SN']] = mask ^ a ^ b ^ c
                    values[p['CON']] = mask ^ ((a & b) | (b & c) | (a & c))
        require(len(pending) < len(todo), 'open pin or combinational loop')
        todo = pending

    for pins in feedback:
        require(values[pins['B1']] == (values[pins['Y']] << 1) & mask, 'feedback Q mismatch')
    return values


def replay(cells, graph, stim, hazard=False, allow_errors=False):
    launch, expected, mask, _ = stim
    values = simulate(cells, launch, mask, hazard)
    wrong = adjacent = 0
    active = {t for t, *_ in expected}
    for i in range(len(expected[0][2])):
        bits = [values[f'x{i}_q{j}'] for j in range(len(graph['out']))]
        for t, mode, a, b in expected:
            n, w = (1, 2, 2, 4)[mode], (11, 8, 4, 2)[mode]
            products = [0]*n
            for data, (lane, pos) in zip(bits, graph['taps'][mode]):
                products[lane] += ((data >> t) & 1) << pos
            field = (1 << w)-1
            target = [((a[i] >> (k*w)) & field)*((b[i] >> (k*w)) & field) for k in range(n)]
            if products != target:
                require(hazard or allow_errors, (t, mode, i, products, target))
                wrong += 1
                adjacent += t+1 in active
    return wrong, adjacent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary_dir', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--fanout', type=int, default=8, choices=[4, 8, 12, 16])
    parser.add_argument('--logic-only', action='store_true')
    parser.add_argument('--shared', action='store_true')
    args = parser.parse_args()
    graphs = {g['layout']: g for g in read_graph(args.binary_dir/'shift_probe')}
    trace = subprocess.check_output([args.binary_dir/'group_schedule', '--trace'], text=True)
    schedule = [tuple(map(int, line.split())) for line in trace.splitlines()]
    lib = None if args.logic_only else load_lib(args.work)
    rows = []
    for count in ((128,) if args.shared else (1, 16)):
        stim = stimulus(schedule, count)
        for kind in ('fork', 'group', 'phase', 'local', 'early', 'combined', 'fork_early'):
            graph = graphs['fork' if kind.startswith('fork') else 'group']
            spans = [1] if count == 1 else [16, 4, 1]
            if args.shared:
                spans = [16, 4] if kind in ('local', 'early', 'combined') else [16]
            for span in spans:
                cells = build(graph, count, span, kind, args.fanout)
                replay(cells, graph, stim)
                if count == 16 and span == 4 and kind == 'early':
                    errors, adjacent = replay(cells, graph, stim, hazard=True)
                    require(errors > 0 and adjacent > 0, 'negative test missed')
                    print(f'unsafe direct control: {errors} incorrect position-outputs, {adjacent} before valid next S1')
                if lib:
                    spec = dict(kind=kind, count=count, span=span, fanout=args.fanout)
                    rows.append(measure(cells, spec, lib, args.work))
        print(f'{count} positions: {len(stim[1])} valid S1 batches, {stim[3]} A reuses on booking')
    if lib:
        label = 'shared' if args.shared else 'control'
        with (args.work/f'{label}{args.fanout}.csv').open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
