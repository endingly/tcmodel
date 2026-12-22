"""M4N2 S0 candidates under the actual first-A / every-B delivery contract."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import random
import subprocess

from study_b_shift import FF, load_lib, read_graph
from study_b_control import build, buffer_tree, measure, replay, require, source


def latch(cells, name, d, q, enable=None):
    if enable:
        feedback = 'next_' + q
        cells.append(('AO22x1', 'hold_' + q, dict(A1=d, A2=enable, B1=q, B2='n'+enable,
                                                 Y=feedback)))
        d = feedback
    cells.append((FF, name, dict(CLK='clk', D=d, Q=q)))


def front(graph, kind, fanout):
    """Keep the original Dadda order, control banks and S1 packing, change only PP inputs."""
    kind, _, block = kind.partition('_')
    span = int(block) if block else 0
    mixed = kind == 'mixed'
    cells = []
    base = build(graph, 128, 16, 'combined' if mixed else 'phase', 100000)
    latch(cells, 'ctrl_we_a', 'load_a', 'load')
    cells.append(('INVx1', 'inv_load', dict(A='load', Y='nload')))
    if mixed:
        # right byte sources U (A) in byte mode, B_low in wide mode.
        # Three bits of b1 source V_hi (B) in byte mode, A_hi in wide mode.
        latch(cells, 'ctrl_we_v', 'valid', 'fire')
        for signal, sel in [('right', 'rn2'), ('b1', 'r2')]:
            cells.extend([
                ('AND2x2', 'update_'+signal, dict(A=sel, B='fire', Y='write_'+signal)),
                ('INVx1', 'inv_update_'+signal, dict(A='write_'+signal, Y='keep_'+signal)),
                ('AND2x2', 'block_'+signal, dict(A='keep_'+signal, B='nload', Y='n'+signal)),
                ('INVx1', 'enable_'+signal, dict(A='n'+signal, Y=signal))])

    # Discover the two extensions from the exported PP connections.
    pp = [(f'w{i}', f'w{x}', f'w{y}') for i, (op, x, y, _, _) in enumerate(graph['nodes'], 33)
          if op == 0]
    require(len(pp) == 137, 'B-group PP count')
    mapping = {}
    for i, (wire, _, _) in enumerate(pp[:64]):
        mapping[wire] = (f'a{i//8}', f'b{i%8}')
    mixed_en = {f'w{i+1}': 'load' for i in range(8)}
    inputs = set()
    for n, (wire, x, y) in enumerate(pp[64:128]):
        j, i = divmod(n//2, 8)
        inputs.add(x)
        if int(y[1:]) > 32:
            inputs.add(y)
        if n % 2:
            # Transpose byte mode *inside* each 4×4. i+j and the 4-bit group stay fixed.
            mapping[wire] = (f'ha{4*(i//4)+j}', f'hb{i}')
            mixed_en[x] = 'right'
            if j < 3:
                mixed_en[y] = 'b1'
        else:
            mapping[wire] = (f'la{i}', f'lb{j}')
            mixed_en[x] = 'load'
    for n, (wire, _, _) in enumerate(pp[128:]):
        mapping[wire] = (f'ha{n//3}', f'lb{n%3}')
    require(len(inputs) == 21, 'extension input layout changed')

    for cell, inst, pins in base:
        if inst.startswith('ctrl'):
            inst = 'ctrl_mode'+inst[4:]
        if inst.startswith('data'):
            if mixed:
                key = pins['Q'].split('_')[1]
                latch(cells, inst, pins['D'], pins['Q'], mixed_en.get(key))
            continue
        if not mixed and inst.startswith('x'):
            unit, wire = pins.get('Y', '_').split('_')
            if wire in inputs:
                continue
            if wire in mapping:
                require(cell == 'AND2x2', 'PP gate changed')
                a, b = mapping[wire]
                pos = int(unit[1:])
                pins = dict(A=f'x{source(pos, 1)}_{a}', B=f'x{source(pos, 17)}_{b}', Y=pins['Y'])
        cells.append((cell, inst, pins))
    if not mixed:
        for row in range(4):
            for k in range(16):
                operand(cells, kind, 'a', 32*row+k, span)
        for col in range(2):
            for k in range(16):
                operand(cells, kind, 'b', 16*col+k, span)
    n = sum(name.startswith('data') for _, name, _ in cells)
    require(n == {'mixed': 2848, 'split': 2176, 'compact': 1664, 'tight': 1536}[kind], n)
    buffer_tree(cells, fanout)
    return cells


def operand(cells, kind, side, pos, span):
    """Each FF belongs to one A row or one B column, never to a row-column pair."""
    prefix = f'x{pos}_'
    is_a = side == 'a'
    en = 'load' if is_a else None

    # One local pair of byte enables per A (or B) vector and span K positions.
    local = bool(span and (is_a or kind == 'tight'))
    bank = f'leaf{side}{pos//span}_' if local else f'p{pos//16}_'
    if local and pos % span == 0:
        latch(cells, 'mode'+bank+'pos', 'r2', bank+'c2')
        latch(cells, 'mode'+bank+'neg', 'rn2', bank+'n2')

    def raw(i):
        return prefix + 'rw' + str((1 if is_a else 17)+i)

    def store(field, data):
        latch(cells, 'data'+prefix+field, data, prefix+field, en)

    def select(field, yes, no=None, late=False):
        # A late mux is shared by both columns; B by all four rows.
        c, nc = (bank+'c2', bank+'n2') if late else ('r2', 'rn2')
        y = prefix + ('' if late else 'pre') + field
        if yes == no:
            store(field, yes)
            return
        if no is None:
            cells.append(('AND2x2', 'mask'+y, dict(A=yes, B=c, Y=y)))
        else:
            cells.append(('AO22x1', 'mux'+y, dict(A1=yes, A2=c, B1=no, B2=nc, Y=y)))
        if not late:
            store(field, y)

    for i in range(8):
        store(f'{side}{i}', raw(i))
    if is_a:
        for i in range(8):
            select(f'ha{i}', raw(8+i), raw(8+i%4) if i%4 < 3 else None)
            if kind == 'split':
                select(f'la{i}', raw(8+i), raw(i))
            else:
                select(f'la{i}', prefix+f'ha{i}', prefix+f'a{i}', late=True)
    else:
        for i in range(3):
            store(f'lb{i}', raw(8+i))
        select('lb3', raw(11))
        if kind == 'tight':
            for i in range(4):
                store(f'v{i}', raw(12+i))
        for i in range(8):
            if kind == 'tight':
                select(f'hb{i}', prefix+f'v{i%4}', prefix+f'b{i}', late=True)
            else:
                select(f'hb{i}', raw(12+i%4), raw(i))


def vectors(trace, stress=False):
    """Full bus on heads only. Absent A and bubble operands deliberately change every cycle."""
    rng = random.Random(417)
    expected, vec = [], defaultdict(int)
    a = None
    heads = reuses = poisoned = 0
    modes = [0, 0, 1, 0, 2, 0, 3, 1, 1, 2, 1, 3, 2, 2, 3, 3]
    for t, (reset, tag, fire, result, per) in enumerate(trace):
        if reset:
            a = None
        valid = tag >= 0
        head = valid and (stress or tag % per == 0)
        mode = modes[tag % 16] if stress else tag//per % 4
        if not valid:
            mode = rng.randrange(4)
        x = [rng.getrandbits(16) for _ in range(64)]
        y = [rng.getrandbits(16) for _ in range(32)]
        if head:
            heads += 1
            a = x
        elif valid:
            require(a is not None and x != a, 'A was not poisoned')
            reuses += 1
        if not head:
            poisoned += 1
        vec['load'] |= int(head) << t
        vec['fire'] |= int(valid) << t
        for c in (1, 2, 3, 4):
            vec[f'r{c}'] |= int(bool(c & (1 << mode))) << t
        for i, value in enumerate(x+y):
            pos = (i//16*32+i%16) if i < 64 else i-64
            for bit in range(16):
                wire = bit+(1 if i < 64 else 17)
                vec[f'x{pos}_rw{wire}'] |= ((value >> bit) & 1) << t
        if valid and not any(line[0] for line in trace[t+1:t+3]):
            require(trace[t+1][2] == tag == trace[t+2][3], 'hold tag skew')
            av = [a[j//32*16+j%16] for j in range(128)]
            bv = [y[j%32] for j in range(128)]
            expected.append((t+2, mode, av, bv))
    require(len(expected) == sum(row[3] >= 0 for row in trace), 'lost batch')
    print(f'{heads} A loads, {reuses} B-only bookings, {poisoned} poisoned A cycles, '
          f'{len(expected)} S1 batches')
    return dict(vec), expected, (1 << len(trace))-1, reuses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary_dir', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--fanout', type=int, default=8, choices=[4, 8, 12, 16])
    parser.add_argument('--logic-only', action='store_true')
    args = parser.parse_args()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout'] == 'group')
    trace = subprocess.check_output([args.binary_dir/'group_schedule', '--trace'], text=True)
    schedule = [tuple(map(int, line.split())) for line in trace.splitlines()]
    stim = vectors(schedule)
    if args.logic_only:
        cells = front(graph, 'compact_4', args.fanout)
        replay(cells, graph, stim)
        # Deliberately overwrite the holding bank on every batch. No other control changes.
        launch, expected, mask, count = stim
        broken = dict(launch, load=launch['fire']), expected, mask, count
        errors, _ = replay(cells, graph, broken, allow_errors=True)
        require(errors > 0, 'corrupt overwrite went unnoticed')
        print(f'negative control: {errors} bad position outputs')
        replay(cells, graph, vectors(schedule, stress=True))
        return
    lib = load_lib(args.work)
    rows = []
    for kind in ('mixed', 'split', 'compact', 'tight', 'compact_8', 'compact_4',
                 'compact_2', 'compact_1', 'tight_2'):
        cells = front(graph, kind, args.fanout)
        replay(cells, graph, stim)
        row = measure(cells, dict(kind=kind, fanout=args.fanout), lib, args.work, hold=True)
        print(row)
        rows.append(row)
    if rows:
        with (args.work/f'hold{args.fanout}.csv').open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
