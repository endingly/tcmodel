"""Single physical FP16 / BF16 / TF32 S2-S4 graph, with real S1 wire replay."""
import argparse
import csv
import io
from pathlib import Path

from study_max_timing import WindowGraph
from study_s2_s4 import BASE, ar, vectors
from study_unpack import build, read_graph
from study_b_control import buffer_tree, measure, require, simulate
from study_b_shift import load_lib
from max_align import WindowPipeline, Layout


def shared(mapping, cut, fanout, banked):
    g = WindowGraph()
    # Valid matching wide types have A_type[1:0] = 00/01/11.
    tag = [g.source('tag', j) for j in range(2)]
    fp, bf, tf = g.inv(tag[0]), g.both(tag[0], g.inv(tag[1])), tag[1]
    signs, terms, keys, flags = [], [], [], []
    for j in range(16):
        cols = [[] for _ in range(22)]
        for i, col in enumerate(mapping):
            cols[col].append(g.source(('uv', j), i))
        prod = g.cpa(*[[c[row] if row < len(c) else None for c in cols] for row in range(2)])
        exponent = [g.source(('meta', j), i) for i in range(9)]
        sign, zero, inf, nan = [g.source(('meta', j), i) for i in (12, 16, 20, 22)]
        active = g.inv(tf) if j >= 8 else None
        # In the banked candidate, delay the mode mask until after presence
        # has been independently computed on the two banks of eight slots.
        eligible = g.inv(g.tree([zero, inf, nan])) if banked else None
        if active:
            sign, zero, inf, nan = [g.both(active, x) for x in (sign, zero, inf, nan)]
        valid = g.inv(g.tree([zero, inf, nan])) if not banked else eligible
        neg_zero = g.both(sign, zero)
        flags.append((nan, g.both(inf, g.inv(sign)), g.both(inf, sign),
                      g.tree([neg_zero, tf]) if active else neg_zero,
                      g.tree([sign, tf]) if active else sign))
        signs.append(sign)
        keys.append((exponent[4:], g.both(valid, active) if active and not banked else valid))
        # S1 produces zero magnitude for inactive TF32 positions. Also gate
        # the TF32 selection away from the upper eight physical positions.
        fine = g.shift(prod, exponent[:4], 0, 37)
        shifted = []
        for i in range(39):
            choices = []
            for offset, length, select in ((2, 37, fp), (5, 31, bf), (0, 37, tf)):
                if 0 <= i-offset < length and not (select == tf and j >= 8):
                    choices.append((fine[i-offset], select))
            shifted.append(g.reg('s2', g.choose(choices)))
        terms.append(([None]*44+shifted, [g.reg('s2', e) for e in exponent[4:]], g.reg('s2', sign)))

    def forward(q):
        return g.reg('dst', g.reg('s3', q))

    maximum = g.maximum(keys, True, g.inv(tf) if banked else None)
    top = [g.reg('s2', g.tree([fp, x]) if j < 2 else g.both(tag[0], x)) for j, x in enumerate(maximum)]
    meta = [forward(g.reg('s2', x)) for x in tag]+[forward(x) for x in top]
    meta += [forward(g.reg('s2', g.tree(bits, 'OR2x2' if i < 3 else 'AND2x2')))
             for i, bits in enumerate(zip(*flags))]
    rows = []
    for fine, coarse, negative in terms:
        delta, _ = g.difference(top, coarse)
        shifted = g.right(fine, delta, 4, len(fine))
        rows.append([g.xor(x, negative) for x in shifted+[None]*2])
    for group in (signs[:8], signs[8:]):
        rows.append([g.reg('s2', x) for x in g.popcount(group)]+[None]*81)
    for _ in range(cut):
        rows = g.layer(rows)
    rows = [[g.reg('s3', x) for x in row] for row in rows]
    while len(rows) > 2:
        rows = g.layer(rows)
    outputs = [[g.reg('dst', x) for x in row] for row in rows]
    buffer_tree(g.cells, fanout)
    return g, meta, outputs


def samples(binary, graph):
    wave, frames, _ = vectors(binary)
    states = simulate(build(graph, False, 8), wave, (1 << (len(frames)+2))-1)
    buckets = {0: [], 1: [], 3: []}
    for i, (code, _, cases) in enumerate(frames, 2):
        if code not in (0, 17, 51) or cases[0][3] != 2:
            continue
        for dot in range(8):
            def read(name, width):
                return sum(((states[name+str(k)] >> i) & 1) << k for k in range(width))
            payload = tuple((read(f'x{p}_q', 60), read(f'meta{p}_', 24))
                            for p in range(dot*16, dot*16+16))
            require(read('oid', 10) == code, 'S1 format')
            buckets[code & 15].append(payload)
    require(all(len(x) == 96 for x in buckets.values()), 'coverage')
    # Interleave formats between consecutive issue edges, without gaps.
    issues = [ar.Issue(i*3+j, t*17, buckets[t][i]) for i in range(96)
              for j, t in enumerate((0, 1, 3))]
    # The TF32 upper half must not select the exponent or affect the flags,
    # even with stale data. Sweep every legal FP16 exponent sum with maximal U/V.
    dirty = ((1 << 42)-1, (508 | (1 << 12)))
    issues.append(ar.Issue(len(issues), 51, buckets[3][24][:8]+(dirty,)*8))
    # Encode 2047² in U[21:0] and a zero V row using the exported column order.
    word, seen = 0, set()
    for wire, (_, col) in enumerate(graph['taps'][0]):
        if col not in seen:
            word |= ((2047**2 >> col) & 1) << wire
            seen.add(col)
    for exp in range(2, 61):
        issues.append(ar.Issue(len(issues), 0, ((word, exp),)*16))
    return issues


def check(stim, taps, g, meta, outputs):
    wave = {}
    for wire, (field, bit) in g.src.items():
        def get(case):
            if field == 'tag':
                return case.code
            return case.payload[field[1]][int(field[0] == 'meta')]
        wave[wire] = sum(((get(case) >> bit) & 1) << j for j, case in enumerate(stim))
    val = simulate(g.cells, wave, (1 << (len(stim)+3))-1)
    full = ar.Pipeline(taps)
    window = WindowPipeline(taps, Layout(85, 4, 1, 2))
    for cycle in range(len(stim)+3):
        current = stim[cycle] if cycle < len(stim) else None
        left = full.tick(current if current and not current.code else None)
        right = window.tick(current if current and current.code else None)
        if cycle < 3:
            continue
        result = left or right
        block = result.blocks[0]

        def read(xs):
            return sum(((val[w] >> cycle) & 1) << i for i, w in enumerate(xs) if w)
        ty = read(meta[:2])
        require(ty*17 == result.code and result.tag == cycle-3, 'shared tag')
        anchor = read(meta[2:7])
        require(block.base == (-48 if not ty else 16*anchor-(317 if ty == 1 else 318)), 'base')
        require(ty or anchor == 3, 'FP16 fixed anchor')
        expected = block.flags
        flags = (expected.nan, expected.pos_inf, expected.neg_inf,
                 expected.all_neg_zero, expected.all_negative)
        require(read(meta[7:]) == sum(int(x) << i for i, x in enumerate(flags)), 'classification')
        require((sum(map(read, outputs))-sum(block.rows)) % (1 << 85) == 0, ('shared sum', cycle))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary_dir', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('--save', action='store_true')
    p.add_argument('--logic-only', action='store_true')
    args = p.parse_args()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout'] == 'group')
    stim = samples(args.binary_dir, graph)
    lib = None if args.logic_only else load_lib(args.work)
    rows = []
    for fanout in ((8,) if args.logic_only else (4, 8, 12, 16)):
        for cut, banked in ((2, False), (3, False), (2, True), (3, True)):
            g, meta, outputs = shared([c for _, c in graph['taps'][0]], cut, fanout, banked)
            check(stim, graph['taps'], g, meta, outputs)
            if lib:
                spec = dict(arch='banked' if banked else 'shared', fanout=fanout, layers3=cut)
                paths = [('s2','src','s2'), ('s3','s2','s3'), ('s4','s3','dst')]
                result = measure(g.cells, spec, lib, args.work, stage_paths=paths)
                spec.update({key: result[key] for key in ('s2_ps','s3_ps','s4_ps','worst_ps','um2')})
                print(spec, flush=True)
                rows.append(spec)
    print(len(stim), 'interleaved dots per graph')
    if rows:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        path = BASE/'docs/experiments/max_align/shared.csv'
        if args.save:
            path.write_text(buf.getvalue())
        else:
            require(buf.getvalue() == path.read_text(), 'STA drift')


if __name__ == '__main__':
    main()
