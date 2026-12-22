"""UE4M3 A/B comparison at the D12n S1-Q .. D boundary."""

import argparse
import csv
import io
import subprocess
from pathlib import Path
from types import SimpleNamespace

from study_r78_hw import (
    BASE,
    build,
    cases,
    check,
    edge_cases,
    load_lib,
    logic_cone,
    measure,
    read_graph,
    replay,
    require,
    vectors,
)

DEST = BASE / 'docs/experiments/ue4_hw'


def samples(binary):
    raw = subprocess.check_output([binary / 'ue4_math', '--vectors'], text=True)
    records = []
    for line in raw.splitlines():
        slots, scales, flags, c, d, sign, lo, hi, *levels = map(int, line.split())
        sample = SimpleNamespace(slots=slots, scales=scales, negative=flags, c=c)
        records.append((sample, d, sign, lo + (hi << 64), levels, (d & 0x7FFFFFFF) >= 0x7F800000))
    require(len(records) == 36814 and sum(not row[-1] for row in records) == 36555, 'UE4 reference')
    return records


def mixed(binary, graph):
    old = vectors(binary, graph)
    g, out, _ = build(graph, 'D12n', 8)
    expected = []
    check(g, out, *old, expected)
    raw, frames, oracle = cases(binary, graph)
    ue4 = [
        (t, frames[t.tag // 8][2][t.tag % 8][4] & 0xFFFFFFFF, oracle[t.tag][0])
        for t in raw
        if (t.desc >> 10 & 7) == 7
    ]
    require(len(ue4) == 96, 'UE4 S1 coverage')
    # Put UE4 and UE8 next to each other within the fault-injection window.
    quad = []
    rest = []
    for row, value in zip(zip(*old), expected):
        (quad if row[0].desc >> 10 & 7 == 3 else rest).append((row, value))
    require(len(quad) == 96, 'UE8 S1 coverage')
    rows = []
    for i, (a, b) in enumerate(zip(ue4, quad)):
        # Both UE4 -> UE8 and UE8 -> UE4, as well as transitions into
        # and out of the other formats. All lie in the first 384 issues.
        scaled = [(a, a[2]), b]
        rows.extend(scaled[::-1] if i % 2 else scaled)
        rows.append(rest[i])
    rows.extend(rest[len(quad) :])
    tests, baseline = zip(*rows)
    return tuple(zip(*tests)), list(baseline)


def label_paths(g, rank):
    # Rename instances only, after buffering. Same loads and eligibility for
    # global timing; also report each branch separately with no false paths.
    aligned = set(rank.rows8[0] + rank.rows8[1])
    for i, (k, name, pins) in enumerate(g.cells):
        if 'Q' not in pins:
            continue
        if name.startswith(('s6', 's7')):
            tag = 'ue' if pins['Q'] in getattr(rank, 'ue4_regs', ()) else 'old'
            name = name[:2] + tag + name[2:]
        elif pins['Q'] in aligned:
            name = 'distanceRows' + name[len('distance') :]
        g.cells[i] = k, name, pins


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary_dir', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('--logic-only', action='store_true')
    p.add_argument('--save', action='store_true')
    p.add_argument('--stress', action='store_true')
    p.add_argument('--variants', nargs='+', choices=['A', 'B', 'base'], default=['A', 'B'])
    p.add_argument('--fanouts', nargs='+', type=int, default=[8])
    args = p.parse_args()
    graph = next(g for g in read_graph(args.binary_dir / 'shift_probe') if g['layout'] == 'group')
    tests, expected = mixed(args.binary_dir, graph)
    records = samples(args.binary_dir) if args.stress else []
    ue8 = edge_cases(args.binary_dir) if args.stress else []
    lib = None if args.logic_only else load_lib(args.work)
    for variant in args.variants:
        rows = []
        for fanout in args.fanouts:
            base = variant == 'base'
            g, out, rank = build(graph, 'D12n', fanout, None if base else variant)
            label_paths(g, rank)
            got = []
            skip = {i for i, t in enumerate(tests[0]) if base and (t.desc >> 10 & 7) == 7}
            selected = [[v for i, v in enumerate(stream) if i not in skip] for stream in tests]
            n, dual, delta = check(g, out, *selected, got)
            require(
                (n, dual, delta) == (len(expected) - len(skip), 4389, 38)
                and got == [v for i, v in enumerate(expected) if i not in skip],
                'legacy or UE4 drift',
            )
            print(variant, fanout, n, dual, delta, flush=True)
            if records and fanout == 8:
                if not base:
                    replay(g, out, rank, records, True)
                replay(g, out, rank, ue8)
            if not lib:
                continue
            labels = rank.labels
            paths = [(b, a, b) for a, b in zip(['src'] + labels, labels)]
            paths += [
                ('c', 'ctrl_c', 's6'),
                ('flush', 'src', '* '.join(labels[1:])),
                ('global', None, None),
            ]
            paths += [('old8', 's7old', 'distanceRows')]
            if not base:
                paths += [
                    ('ue6', 's5', 's6ue'),
                    ('ue7', 's6ue', 's7ue'),
                    ('ue8', 's7ue', 'distanceRows'),
                ]
            spec = dict(layout='D12n' if base else 'D2' + variant, fanout=fanout)
            data = measure(g.cells, spec, lib, args.work, stage_paths=paths)
            spec.update({k: data[k + '_ps'] for k, _, _ in paths})
            counts, _ = logic_cone(g, out, lib[0], labels)
            require(
                data['worst_ps'] == data['global_ps'] and data['um2'] == counts[2],
                'STA/area mismatch',
            )
            spec.update(zip(['cells', 'ff', 'um2', 'live_cells', 'live_ff', 'live_um2'], counts))
            spec.update(checked=n, legacy=12805, ue4=n - 12805, window_diff=delta)
            if base:
                table = (DEST.parent / 'r78_hw/D12n.csv').read_text().splitlines()
                ref = next(row for row in csv.DictReader(table) if int(row['fanout']) == fanout)
                require(
                    all(float(ref[k]) == spec[k] for k in [*labels, 'c', 'flush', 'global', 'um2']),
                    'baseline drift',
                )
            print(spec, flush=True)
            rows.append(spec)
        if rows and args.fanouts == [4, 8, 12, 16]:
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
            path = DEST / (variant + '.csv')
            if args.save:
                DEST.mkdir(exist_ok=True, parents=True)
                path.write_text(buf.getvalue())
            else:
                require(path.read_text() == buf.getvalue(), 'timing drift')


if __name__ == '__main__':
    main()
