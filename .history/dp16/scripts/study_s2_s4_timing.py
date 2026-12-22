"""Specialized, single-block paths: S2 fine alignment, S3 coarse alignment/CSA, S4 CSA."""
import argparse
import csv
from pathlib import Path
import random
from study_b_control import buffer_tree, measure, require, simulate
from study_b_shift import FF, load_lib, read_graph
from study_s0_hold import latch
from study_unpack import Gates
from study_s2_s4 import ar, BASE

# name, type code, mode, scale groups
CASES = [('fp16', 0, 0, 0), ('bf16', 1, 0, 0), ('tf32', 3, 0, 0),
         ('e5m2', 5, 2, 0), ('s8u8', 10, 1, 0),
         ('fp4b16', 8, 3, 4), ('fp4b32', 8, 3, 2)]


class PathGraph(Gates):
    def __init__(self):
        super().__init__([])
        self.src = {}
        self.serial = 0

    def source(self, word, bit):
        n = 'i'+str(len(self.src))
        latch(self.cells, 'src'+n, 'd'+n, n)
        self.src[n] = word, bit
        return n

    def reg(self, stage, x):
        if not x:
            return None
        q = stage+str(self.serial)
        self.serial += 1
        latch(self.cells, q, x, q+'q')
        return q+'q'

    def cpa(self, a, b):
        p = [self.xor(x, y) for x, y in zip(a, b)]
        g = [self.both(x, y) for x, y in zip(a, b)]
        propagate = p.copy()
        step = 1
        while step < len(p)-1:
            for i in range(len(p)-2, step-1, -1):
                if g[i-step] and propagate[i]:
                    if g[i]:
                        g[i] = self.gate('AO21x1', A1=propagate[i], A2=g[i-step], B=g[i])
                    else:
                        g[i] = self.both(propagate[i], g[i-step])
                if i >= 2*step:
                    propagate[i] = self.both(propagate[i], propagate[i-step])
            step *= 2
        return [p[0]]+[self.xor(x, c) for x, c in zip(p[1:], g)]

    def counter(self, a, b, c):
        live = [v for v in (a, b, c) if v]
        if len(live) < 2:
            return (live[0] if live else None), None
        label = f'count{len(self.cells)}'
        pins = dict(A=live[0], B=live[1], SN=label+'s', CON=label+'c')
        if len(live) == 3:
            pins['CI'] = live[2]
        self.cells.append(('FAx1' if len(live) == 3 else 'HAxp5', label, pins))
        return self.inv(pins['SN']), self.inv(pins['CON'])

    def layer(self, rows):
        out = []
        stop = len(rows)//3*3
        for j in range(0, stop, 3):
            s, c = zip(*(self.counter(*x) for x in zip(*rows[j:j+3])))
            out.extend([list(s), [None, *c[:-1]]])
        return out+rows[stop:]

    def popcount(self, signs):
        width = len(signs).bit_length()
        rows = [[s]+[None]*(width-1) for s in signs]
        while len(rows) > 2:
            rows = self.layer(rows)
        return self.cpa(*rows)

    def shift(self, data, selects, start, width):
        for i, select in enumerate(selects, start):
            amt = 1 << i
            inv = self.inv(select)
            nxt = []
            for col in range(min(width, len(data)+amt)):
                a = data[col-amt] if col >= amt else None
                b = data[col] if col < len(data) else None
                nxt.append(self.choose([(a, select), (b, inv)]))
            data = nxt
        return data


def probe(case, taps, fine_bits, cut, split):
    name, ty, mode, groups = case
    size, width, _ = ar.geometry(ty | (9 if mode == 1 else ty) << 4 | mode << 8,
                                 ((2, 127, 127),)*groups)
    pbits = 16 if mode == 1 else 2*ar.FLOAT[ty][0]
    max_shift = 0 if mode == 1 else 2*ar.FLOAT[ty][2]-2
    f = min(fine_bits, max_shift.bit_length())
    g = PathGraph()
    signs, terms, mappings = [], [], []
    for j in range(size):
        # The tap order is the same as the physical S1 output. Drop positions that
        # are necessarily zero for the fixed type, keeping product bit 21.
        cols = [[] for _ in range(pbits)]
        slot = j % ar.COUNTS[mode]
        mapping = [col for lane, col in taps[mode] if lane == slot and col < pbits]
        mappings.append(mapping)
        for i, col in enumerate(mapping):
            cols[col].append(g.source(('uv', j), i))
        rows = [[c[r] if r < len(c) else None for c in cols] for r in range(2)]
        product = g.cpa(*rows)
        shifts = []
        if mode != 1:
            exp = [g.source(('e', j), i) for i in range((max_shift+2).bit_length())]
            # Exact exponent minus two. Column 0 is unchanged.
            shifts = [exp[0], g.inv(exp[1])]
            shifts += [g.xor(exp[i], g.inv(g.tree(exp[1:i]))) for i in range(2, len(exp))]
            shifts = shifts[:max_shift.bit_length()]
        signs.append(g.source(('sign', j), 0))
        fine = g.shift(product, shifts[:f], 0, min(width, pbits+min(max_shift, (1<<f)-1)))
        terms.append(([g.reg('s2', x) for x in fine], [g.reg('s2', x) for x in shifts[f:]],
                      g.reg('s2', signs[-1])))
    stride = size//2 if split else size
    correction = [[g.reg('s2', x) for x in g.popcount(signs[j:j+stride])]
                  for j in range(0, size, stride)]
    rows = []
    for fine, coarse, sign in terms:
        aligned = g.shift(fine, coarse, f, width)
        rows.append([g.xor(x, sign) for x in aligned+[None]*(width-len(aligned))])
    for word in correction:
        rows.append(word+[None]*(width-len(word)))
    for _ in range(cut):
        rows = g.layer(rows)
    require(len(rows) > 2, 'empty S4')
    rows = [[g.reg('s3', x) for x in row] for row in rows]
    tail = 0
    while len(rows) > 2:
        rows = g.layer(rows)
        tail += 1
    outputs = [[g.reg('dst', x) for x in row] for row in rows]
    buffer_tree(g.cells, 8)
    # Independent legal finite shifts, random dual rows, all-negative and extreme shifts.
    rng = random.Random(20261221)
    count = 96
    vectors, sums = {}, [0]*count
    for j, mapping in enumerate(mappings):
        for t in range(count):
            shift = max_shift if t < 2 else rng.randrange(max_shift+1)
            negative = t == 0 or (t > 1 and rng.randrange(2))
            while True:
                uv = rng.getrandbits(len(mapping))
                value = sum((uv >> i & 1) << col for i, col in enumerate(mapping))
                if value < (1 << pbits):
                    break
            sums[t] += (-value if negative else value) << shift
            for key, number in [('uv', uv), ('sign', negative), ('e', shift+2)]:
                vectors.setdefault((key, j), []).append(number)
    wave = {wire: sum((v >> bit & 1) << t for t, v in enumerate(vectors[key]))
            for wire, (key, bit) in g.src.items()}
    val = simulate(g.cells, wave, (1 << (count+3))-1)
    for t, target in enumerate(sums, 3):
        actual = sum((val[w] >> t & 1) << i for row in outputs for i, w in enumerate(row) if w)
        require((actual-target) % (1 << width) == 0, ('datapath', name, t))
    return g.cells, dict(name=name, block=size, width=width, fine=f, counters=len(correction), layers3=cut, layers4=tail)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary_dir', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--logic-only', action='store_true')
    args = parser.parse_args()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout'] == 'group')
    lib = None if args.logic_only else load_lib(args.work)
    rows = []
    for case in CASES:
        if args.cases and case[0] not in args.cases:
            continue
        layers = 4 if case[0] in ('e5m2', 's8u8', 'fp4b32') else 3
        for split in ((False,) if case[0] == 'tf32' else (False, True)):
            cells, spec = probe(case, graph['taps'], 4, layers, split)
            print(spec, flush=True)
            if lib:
                paths = [('s2', 'src', 's2'), ('s3', 's2', 's3'), ('s4', 's3', 'dst')]
                record = measure(cells, spec, lib, args.work, stage_paths=paths)
                spec.update({k: record[k] for k in ('s2_ps', 's3_ps', 's4_ps', 'worst_ps')})
                print(spec, flush=True)
                rows.append(spec)
    if rows:
        with (args.work/'timing.csv').open('w', newline='') as out:
            w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        if not args.cases:
            path = BASE/'docs/experiments/s2_s4/timing.csv'
            if args.save:
                path.write_bytes((args.work/'timing.csv').read_bytes())
            else:
                require(path.read_text() == (args.work/'timing.csv').read_text(), 'STA drift')


if __name__ == '__main__':
    main()
