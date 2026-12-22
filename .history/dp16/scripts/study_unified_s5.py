"""Load the winning S4 boundary with an unsegmented CPA; no S6/S7 timing assumed."""
import argparse
import csv
import io
from pathlib import Path

from study_unified import (BASE, WindowGraph, buffer_tree, cases, check, drive, fp4_edges,
                           load_lib, make, measure, read_graph, require, simulate)
from unified import final_cpa


def check_sum(g, s4, s5, tests, wave):
    # Check both uninterrupted issue and a second run with bubbles and kills.
    for stress in (False, True):
        n = 128 if stress else len(tests)
        mask = (1 << (n+4))-1
        launch = {w: bits & mask for w, bits in wave.items()}
        valid = [i < n and (not stress or i%7 not in (2, 3)) for i in range(n+4)]
        run = [not stress or i not in (6, 18, 55, 80) for i in range(n+4)]
        for wire, (field, _) in g.src.items():
            if field in ('valid', 'run'):
                launch[wire] = sum(int(x) << i for i, x in enumerate(valid if field == 'valid' else run))
        val = simulate(g.cells, launch, mask)
        for t in range(n+4):
            active = t >= 4 and valid[t-4] and all(run[t-4:t])
            require((val[s5.valid] >> t & 1) == active, 'S5 valid or flush')
            if not active:
                continue

            def read(wires, cycle=t):
                return sum(((val[w] >> cycle) & 1) << i for i, w in enumerate(wires) if w)
            case = tests[t-4]
            require(read(s5.descriptor) == case.desc and read(s5.scales) == case.scales
                    and read(s5.top) == case.top, 'S5 sideband')
            require(read(s5.flags) == read(s4.flags, t-1), 'flags')
            word = read(s5.rows[0])
            require(word == (sum(read(r, t-1) for r in s4.rows) & ((1 << 85)-1)), 'CPA')
            for i, (target, width, _, flags, _) in enumerate(case.blocks):
                block = i*4//len(case.blocks)
                raw = word >> (16*block)
                if len(case.blocks) > 1:
                    require(raw & 65535 == 512*(64//len(case.blocks))+target, 'packed carry')
                    status = read(s5.fp4_flags) >> (2*block)
                    require(status & 3 == int(flags.all_neg_zero)+2*int(flags.all_negative), 'FP4 sign')
                require(raw & ((1 << width)-1) == target % (1 << width), 'signed S5 value')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary_dir', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('--save', action='store_true')
    p.add_argument('--logic-only', action='store_true')
    args = p.parse_args()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout'] == 'group')
    tests, frames, oracle = cases(args.binary_dir, graph)
    tests += list(fp4_edges(graph))
    lib = None if args.logic_only else load_lib(args.work)
    rows = []
    for fanout in ((8,) if args.logic_only else (4, 8, 12, 16)):
        g = WindowGraph()
        s4 = make(g, graph['taps'], 2, True, True)
        s5 = final_cpa(g, s4)
        buffer_tree(g.cells, fanout)
        wave = drive(tests, g.src)
        metrics = check(g, s4, tests, wave, oracle, frames)
        check_sum(g, s4, s5, tests, wave)
        print(fanout, metrics, flush=True)
        if lib:
            spec = dict(architecture='final', fanout=fanout)
            paths = [('s2','src','s2'), ('s3','s2','s3'), ('s4','s3','s4'),
                     ('s5','s4','dst'), ('flush','src','s3* s4* dst')]
            result = measure(g.cells, spec, lib, args.work, stage_paths=paths)
            spec.update({k: result[k] for k in ('s2_ps','s3_ps','s4_ps','s5_ps','flush_ps','worst_ps','um2')})
            rows.append(spec)
            print(spec, flush=True)
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        path = BASE/'docs/experiments/unified/s5.csv'
        if args.save:
            path.write_text(buf.getvalue())
        else:
            require(path.read_text() == buf.getvalue(), 'S5 STA drift')


if __name__ == '__main__':
    main()
