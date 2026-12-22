"""Full cell-graph S1->D R78 evaluation and mixed-format replay."""

import argparse
from collections import defaultdict
import csv
import io
import subprocess
import sys
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model/cmodel/src/tensor_core/dp16'))
from r78 import Rank78
from study_b_control import simulate
from study_b_shift import FF, DRIVERS
from study_mx4_math import decode, raw_samples, s5_samples, stress
from study_mx64_timing import (
    BASE,
    CONFIG,
    LAYOUTS,
    WindowGraph,
    add_to_d,
    buffer_tree,
    cases,
    check,
    final_cpa,
    drive,
    finalize,
    load_lib,
    make,
    measure,
    merge,
    read_graph,
    require,
    scale_path,
    shifted_cases,
    stimuli,
)

DEST = BASE / 'docs/experiments/r78_hw'


def vectors(binary, graph):
    raw, frames, oracle = cases(binary, graph)
    tests = [t for t in raw if (t.desc >> 10 & 7) != 7]
    tests, answers = shifted_cases(binary, tests, frames, oracle)
    pairs = [
        (t, frames[t.tag // 8][2][t.tag % 8][4] & 0xFFFFFFFF, b if b != -1 else a)
        for t, (a, b) in zip(tests, answers)
    ]
    pairs.extend(stimuli(graph))
    Random(20261227).shuffle(pairs)
    return tuple(zip(*pairs))


def build(graph, name, fanout, ue4=None):
    g = WindowGraph()
    s5 = final_cpa(g, make(g, graph['taps'], 2, True, True))
    pair = merge(g, s5, 'split')
    rank = Rank78(g, s5, pair, name, ue4) if name != 'MX64' else None
    root = finalize(g, s5, *CONFIG['encoded'], mx=scale_path(g), pair=pair)
    cuts, _, fast = LAYOUTS['early12']
    out = add_to_d(g, root, cuts + tuple(rank.labels[9:-2]) if rank else cuts, s5, fast, pair, rank)
    buffer_tree(g.cells, fanout)
    require(not rank or rank.labels[6:] == out.stages, 'cut mismatch')
    return g, out, rank


# Inject real S5 register values in a copy of the simulation graph. The sign,
# permutation, exponents, C and all S6..D logic still come from connected gates.
def planes(words, width):
    n = (len(words) + 7) // 8
    for i in range(width):
        packed = bytearray(n)
        for j, x in enumerate(words):
            if x >> i & 1:
                packed[j // 8] |= 1 << (j % 8)
        yield int.from_bytes(packed, 'little')


def edge_cases(binary):
    samples = [*s5_samples(binary), *raw_samples(binary), *stress()]
    data = ''.join(f'{t.slots} {t.scales} {t.negative} {t.c}\n' for t in samples)
    trace = subprocess.check_output([binary / 'mx4_rank'], input=data, text=True).splitlines()
    require(len(samples) == len(trace) == 97303, 'short R78 reference')
    cases = []
    for sample, line in zip(samples, trace):
        d, sign, lo, hi, *bases = map(int, line.split())
        if sample.golden is not None:
            require(d == sample.golden, 'R78 vs independent answer')
        special = decode(sample)[2] is not None
        cases.append((sample, d, sign, lo + (hi << 64), bases, special))
    return cases


def replay(g, out, rank, records, ue4=False):
    s5 = rank.s5
    flags = s5.fp4_flags if ue4 else s5.fp4_flags[::2]
    override = set(s5.rows[0][:64] + flags)
    require(len(override) == 64 + len(flags) and None not in override, 'S5 ports')
    cells = [
        (k, 'ctrl_slots' if pins.get('Q') in override else inst, pins) for k, inst, pins in g.cells
    ]
    delay = len(rank.labels)
    src = {field: w for w, field in g.src.items()}
    for start in range(0, len(records), 8192):
        rows = records[start : start + 8192]
        samples, answer, sign, mag, levels, special = zip(*rows)
        size = len(rows)
        mask = (1 << size) - 1
        time_mask = (1 << (size + delay)) - 1
        live = mask ^ next(planes(special, 1))
        wave = {wire: 0 for wire in g.src}
        wave[src['run', 0]] = time_mask
        wave[src['valid', 0]] = mask
        # A legal block16 ID=0 always selects four pairs. Force an
        # unrelated NaN on the unused C bus when enable_input_d is clear.
        desc = 8 | (8 << 4) | (3 << 8) | (3 << 10) | (1 << 13)
        desc |= int(ue4) << 12
        for bit in range(20):
            wave[src['desc', bit]] = mask if desc >> bit & 1 else 0
        wave[src['desc', 20]] = next(planes([t.c >= 0 for t in samples], 1))
        fields = [
            (s5.rows[0][:64], [t.slots for t in samples], 4),
            (flags, [t.negative for t in samples], 4),
            ([src['scales', i] for i in range(64)], [t.scales for t in samples], 0),
            (
                [src['c', i] for i in range(32)],
                [t.c if t.c >= 0 else 0xFFFFFFFF for t in samples],
                4,
            ),
        ]
        for wires, words, offset in fields:
            for w, bit in zip(wires, planes(words, len(wires))):
                wave[w] = bit << offset
        data = simulate(cells, wave, time_mask)
        require(data[out.valid] == mask << delay, 'continuous II=1')

        def match(stage, wires, values, age, valid):
            for i, (w, bits) in enumerate(zip(wires, planes(values, len(wires)))):
                errors = ((data.get(w, 0) >> age) ^ bits) & valid
                if errors:
                    j = (errors & -errors).bit_length() - 1
                    raise AssertionError((rank.variant, stage, start + j, i, rows[j]))

        for i, base in enumerate(rank.levels7):
            match('base' + str(i), base, [b[i] + 320 for b in levels], 6, live)
        match('magnitude', rank.magnitude, mag, delay - 2, live)
        match('sign', [rank.signbit], sign, delay - 2, live)
        match('D', out.data, answer, delay, mask)
    print('S5 edge replay', rank.variant, len(records), flush=True)


def validate_types(g, out, rank, tests, inputs, answers):
    """Deliberately inject invalid UE4M3 and bubbles, clear tokens at different ages."""
    quad = [(t, c, d) for t, c, d in zip(tests, inputs, answers) if t.desc >> 10 & 7 == 3]
    require(len(quad) == 96, 'missing quad S1')
    tokens = quad * 4
    delay = len(rank.labels)
    n = len(tokens)
    mask = (1 << (n + delay)) - 1
    samples, cs, ds = zip(*tokens)
    wave = drive(samples, {w: src for w, src in g.src.items() if src[0] != 'c'})
    src = {v: k for k, v in g.src.items()}
    for i, plane in enumerate(planes(cs, 32)):
        wave[src['c', i]] = plane << 4
    ue4 = sum(1 << t for t in range(0, n, 3))
    bubble = sum(1 << t for t in range(1, n, 7))
    flush = sum(1 << t for t in (4, 18, 32, 72, 179, 201, 333))
    wave[src['desc', 12]] = ue4
    wave[src['valid', 0]] = ((1 << n) - 1) ^ bubble
    wave[src['run', 0]] = mask ^ flush
    data = simulate(g.cells, wave, mask)
    live = wave[src['valid', 0]] & ~ue4
    for j in range(delay):
        live &= ~(flush >> j)
    require(data[out.valid] == live << delay, 'UE4, flush or bubble escaped')
    for w, expected in zip(out.data, planes(ds, 32)):
        require(not ((data[w] >> delay ^ expected) & live), 'quad batch mismatched after flush')


def logic_cone(g, out, area, labels):
    """Trace across registers from D and valid; no rebuffering or STA claims."""
    drivers = {
        x: i for i, (_, _, pins) in enumerate(g.cells) for pin, x in pins.items() if pin in DRIVERS
    }
    live = set()
    todo = [*out.data, out.valid]
    while todo:
        i = drivers.get(todo.pop())
        if i is None or i in live:
            continue
        live.add(i)
        todo.extend(x for pin, x in g.cells[i][2].items() if pin not in DRIVERS and pin != 'CLK')

    def counted(i):
        return not g.cells[i][1].startswith(('src', 'ctrl', 'sink'))

    def measure_set(ids):
        kinds = [g.cells[i][0] for i in ids if counted(i)]
        return len(kinds), kinds.count(FF), round(sum(area[k] for k in kinds), 5)

    # Attribute each live gate to its receiving stage, counting shared cones once.
    owners = defaultdict(set)
    todo = []
    for i in live:
        kind, inst, pins = g.cells[i]
        if kind == FF and counted(i):
            label = next(s for s in labels if inst.startswith(s))
            owners[i].add(label)
            todo.append((pins['D'], label))
    while todo:
        x, label = todo.pop()
        i = drivers[x]
        kind, inst, pins = g.cells[i]
        if kind == FF or label in owners[i]:
            continue
        owners[i].add(label)
        todo.extend((pinwire, label) for pin, pinwire in pins.items() if pin not in DRIVERS)
    require(set(owners) == {i for i in live if counted(i)}, 'unattributed cells')
    stages = defaultdict(list)
    for i, used in owners.items():
        label = next(iter(used)) if len(used) == 1 else 'shared'
        stages[label].append(i)
    detail = {label: measure_set(ids) for label, ids in stages.items()}
    values = measure_set(range(len(g.cells))) + measure_set(sorted(live))
    require(abs(sum(row[2] for row in detail.values()) - values[5]) < 1e-4, 'area discrepancy')
    return values, detail


def old_results(graph, tests, inputs, answers):
    # Replay original MX64 on every legacy sample, not just the error count.
    g = WindowGraph()
    s5 = final_cpa(g, make(g, graph['taps'], 2, True, True))
    pair = merge(g, s5, 'split')
    root = finalize(g, s5, *CONFIG['encoded'], mx=scale_path(g), pair=pair)
    cuts, _, fast = LAYOUTS['early12']
    out = add_to_d(g, root, cuts, s5, fast, pair)
    buffer_tree(g.cells, 8)
    items = [row for row in zip(tests, inputs, answers) if row[0].desc >> 10 & 3 != 3]
    observed = []
    check(g, out, *zip(*items), observed)
    return observed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary_dir', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('--logic-only', action='store_true')
    p.add_argument('--save', action='store_true')
    p.add_argument('--stress', action='store_true')
    p.add_argument('--cone', action='store_true', help='FO8 live-cone cross-check only')
    p.add_argument('--fanouts', nargs='+', type=int, default=[8])
    p.add_argument(
        '--variants',
        nargs='+',
        default=['D12n'],
        choices=[
            'A12raw',
            'B12raw',
            'A12t',
            'B12t',
            'B12e',
            'B12p',
            'C12p',
            'D12p',
            'D13p',
            'D12n',
        ],
    )
    args = p.parse_args()
    graph = next(g for g in read_graph(args.binary_dir / 'shift_probe') if g['layout'] == 'group')
    if args.cone:
        area = load_lib(args.work)[0]
        lines = ['layout,cells,ff,um2,live_cells,live_ff,live_um2']
        regions = ['layout,stage,live_cells,live_ff,live_um2']
        for variant in ('MX64', 'A12t', 'C12p', 'B12p', 'D12p', 'D13p', 'D12n'):
            g, out, _ = build(graph, variant, 8)
            labels = ['s2', 's3', 's4', 's5', 's6', 's7'] + out.stages
            values, detail = logic_cone(g, out, area, labels)
            for label in labels + ['shared']:
                regions.append(','.join(map(str, (variant, label, *detail.get(label, (0, 0, 0))))))
            table = (
                DEST / (variant + '.csv')
                if variant != 'MX64'
                else DEST.parent / 'mx64' / 'split.csv'
            )
            base = next(
                r for r in csv.DictReader(table.read_text().splitlines()) if int(r['fanout']) == 8
            )
            require(float(base['um2']) == values[2], 'cone total mismatch')
            lines.append(','.join(map(str, (variant, *values))))
        for filename, report in [('cone.csv', lines), ('stages.csv', regions)]:
            path = DEST / filename
            content = '\n'.join(report) + '\n'
            if args.save:
                path.write_text(content)
            else:
                require(path.read_text() == content, 'cone drift: ' + filename)
        print('\n'.join(lines))
        return
    tests, inputs, answers = vectors(args.binary_dir, graph)
    baseline = old_results(graph, tests, inputs, answers)
    records = edge_cases(args.binary_dir) if args.stress else []
    lib = None if args.logic_only else load_lib(args.work)
    for variant in args.variants:
        rows = []
        for fanout in args.fanouts:
            g, out, rank = build(graph, variant, fanout)
            validate_types(g, out, rank, tests, inputs, answers)
            observed = []
            checked, dual, delta = check(g, out, tests, inputs, answers, observed)
            legacy = [value for value, t in zip(observed, tests) if t.desc >> 10 & 3 != 3]
            require(len(legacy) == 12709 and legacy == baseline, 'legacy drift')
            if records and fanout == 8:
                replay(g, out, rank, records)
            require(checked == len(tests) and delta == 38 and dual == 4389, 'coverage')
            print(variant, fanout, checked, dual, delta, flush=True)
            if not lib:
                continue
            labels = rank.labels
            paths = [(b, a, b) for a, b in zip(['src'] + labels, labels)]
            paths += [
                ('c', 'ctrl_c', 's6'),
                ('flush', 'src', '* '.join(labels[1:])),
                ('global', None, None),
            ]
            spec = dict(layout=variant, fanout=fanout)
            data = measure(g.cells, spec, lib, args.work, stage_paths=paths)
            spec.update({k: data[k + '_ps'] for k, _, _ in paths})
            require(data['worst_ps'] == data['global_ps'], 'missing timing path')
            dff = sum(k == FF and not n.startswith(('src', 'ctrl', 'sink')) for k, n, _ in g.cells)
            spec.update(
                worst_ps=data['worst_ps'],
                um2=data['um2'],
                dff=dff,
                checked=checked,
                legacy=len(legacy),
                quad=checked - len(legacy),
                window_diff=delta,
            )
            print(spec, flush=True)
            rows.append(spec)
        if rows:
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
            path = DEST / (variant + '.csv')
            if args.save:
                require(args.fanouts == [4, 8, 12, 16], 'save only a complete sweep')
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text(buf.getvalue())
            elif len(rows) == 4:
                require(path.read_text() == buf.getvalue(), 'timing drift')


if __name__ == '__main__':
    main()
