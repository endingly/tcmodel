"""ASAP7 register paths of runtime exponent selection and windowed S2-S4."""
import argparse
import csv
import io
from pathlib import Path
import random

from study_s2_s4_timing import PathGraph, buffer_tree, measure, require, simulate, load_lib, read_graph
from study_max_align import BASE, FORM, MODES, Layout, ar


class WindowGraph(PathGraph):
    def difference(self, a, b):
        """a-b, parallel prefix borrow. Discarded slots have zero magnitude."""
        x = [self.xor(l, r) for l, r in zip(a, b)]
        generate = [self.both(self.inv(l), r) for l, r in zip(a, b)]
        prop = [self.inv(v) for v in x]
        step = 1
        while step < len(x):
            for i in range(len(x)-1, step-1, -1):
                generate[i] = self.gate('AO21x1', A1=prop[i], A2=generate[i-step], B=generate[i])
                if i >= 2*step:
                    prop[i] = self.both(prop[i], prop[i-step])
            step *= 2
        return [x[0]]+[self.xor(t, c) for t, c in zip(x[1:], generate)], generate[-1]

    def maximum(self, keys, occupied, upper_enable=None):
        if not occupied:
            words = [[self.both(e, valid) for e in word] for word, valid in keys]
            while len(words) > 1:
                nxt = []
                for a, b in zip(words[::2], words[1::2]):
                    _, borrow = self.difference(a, b)
                    nxt.append([self.choose([(y, borrow), (x, self.inv(borrow))])
                                for x, y in zip(a, b)])
                words = nxt
            return words[0]
        # One-hot bucket presence, then parallel suffix OR and one-hot to binary.
        size = len(keys[0][0])
        present = []
        for j in range(1, 1 << size):
            matches = [self.tree([valid]+[x if j >> i & 1 else self.inv(x)
                                           for i, x in enumerate(word)], 'AND2x2')
                       for word, valid in keys]
            if upper_enable is None:
                present.append(self.tree(matches))
            else:
                require(len(matches) == 16, 'expected two banks of eight')
                present.append(self.gate('AO21x1', A1=self.tree(matches[8:]),
                                         A2=upper_enable, B=self.tree(matches[:8])))
        suffix = present.copy()
        step = 1
        while step < len(present):
            for i in range(len(present)-step):
                suffix[i] = self.tree([suffix[i], suffix[i+step]])
            step *= 2
        winners = [self.both(bit, self.inv(higher)) for bit, higher in zip(present, suffix[1:])]
        winners.append(present[-1])
        return [self.tree(bit for j, bit in enumerate(winners, 1) if j >> i & 1)
                for i in range(size)]

    def right(self, mag, distance, fine, payload):
        data = mag
        for i, sel in enumerate(distance, fine):
            step = 1 << i
            if step >= payload:
                overflow = self.tree(distance[i-fine:])
                return [self.both(b, self.inv(overflow)) for b in data]
            data = [self.choose([(b, self.inv(sel)), (data[j+step] if j+step < payload else None, sel)])
                    for j, b in enumerate(data)]
        return data


def make(ty, layout, mapping, occupied):
    g = WindowGraph()
    k, payload, pad, _ = layout.shape(ty)
    p = ar.FLOAT[ty][0]*2
    f = layout.fine
    signs, fine, codes, flags, valid = [], [], [], [], []
    for lane in range(k):
        cols = [[] for _ in range(p)]
        for i, col in enumerate(mapping):
            if col < p:
                cols[col].append(g.source(('uv', lane), i))
        uv = [[c[r] if r < len(c) else None for c in cols] for r in range(2)]
        prod = g.cpa(*uv)
        exponent = [g.source(('e', lane), i) for i in range(9)]
        sign, zero, inf, nan = [g.source((x, lane), 0) for x in ('sign', 'zero', 'inf', 'nan')]
        valid.append(g.inv(g.tree([zero, inf, nan])))
        flags.append([nan, g.both(inf, g.inv(sign)), g.both(inf, sign), g.both(zero, sign), sign])
        signs.append(sign)
        codes.append(exponent)
        fine.append([g.reg('s2', x) for x in g.shift(prod, exponent[:f], 0, payload)])
    correction = [[g.reg('s2', x) for x in g.popcount(signs[j:j+8])] for j in range(0, k, 8)]
    polarity = [g.reg('s2', s) for s in signs]

    def forward(w):
        return g.reg('dst', g.reg('s3', w))

    flags_out = [forward(g.reg('s2', g.tree(bits, 'AND2x2' if i >= 3 else 'OR2x2')))
                 for i, bits in enumerate(zip(*flags))]
    outputs = []
    end = 8 if layout.bands == 2 else 9
    coarse = [[g.reg('s2', x) for x in exp[f:end]] for exp in codes]
    owners = [g.reg('s2', exp[8]) for exp in codes] if end == 8 else []
    for band in range(layout.bands):
        keys = []
        for e, v in zip(codes, valid):
            if end == 8:
                v = g.both(v, e[8] if band else g.inv(e[8]))
            keys.append((e[f:end], v))
        top = [g.reg('s2', bit) for bit in g.maximum(keys, occupied)]
        out_top = [forward(x) for x in top]
        rows = []
        for j in range(k):
            diff, _ = g.difference(top, coarse[j])
            data = g.right([None]*pad+fine[j], diff, f, payload)
            if owners:
                enable = owners[j] if band else g.inv(owners[j])
                data = [g.both(x, enable) for x in data]
            rows.append([g.xor(x, polarity[j]) for x in data+[None]*(layout.width-payload)])
        rows.extend(row+[None]*(layout.width-len(row)) for row in correction)
        for _ in range(layout.cut):
            rows = g.layer(rows)
        rows = [[g.reg('s3', bit) for bit in row] for row in rows]
        while len(rows) > 2:
            rows = g.layer(rows)
        outputs.append((out_top, [[g.reg('dst', x) for x in row] for row in rows]))
    buffer_tree(g.cells, 8)
    return g, flags_out, outputs


def validate(ty, layout, mapping, g, flags, outputs):
    """Check raw finite arithmetic as well as zero/Inf/NaN masking on the mapped graph."""
    k, payload, _, _ = layout.shape(ty)
    rng = random.Random(20261221)
    p, samples = 2*ar.FLOAT[ty][0], 256+507
    vectors, probes = {}, []
    for t in range(samples):
        items = []
        for j in range(k):
            kind = rng.randrange(10) if t > 50 else (0 if t == 0 else 9)
            zero, inf, nan = kind == 0, kind == 1, kind == 2
            sign = (t == 0) or (t > 2 and rng.randrange(2))
            e = rng.randint(2, 508)
            if 1 <= t <= 10:
                e = 508 if not j else (2, 508, 255, 256, 493, 492, 444, 443, 412, 411)[t-1]
            if t in (11, 12, 13):
                e = (2, 255, 256)[t-11]
            if t >= 256:
                # Exhaust every exponent distance, including all saturated buckets.
                zero = inf = nan = False
                e = 508 if not j else 508-(t-256)
            if zero or inf or nan:
                raw = mag = 0
                e = 510 if zero or nan else 509
            else:
                while True:
                    raw = rng.getrandbits(len(mapping))
                    mag = sum(((raw >> i) & 1) << col for i, col in enumerate(mapping))
                    if 0 < mag < (1 << p):
                        break
            for key, x in [('uv', raw), ('e', e), ('sign', sign), ('zero', zero), ('inf', inf), ('nan', nan)]:
                vectors.setdefault((key, j), []).append(x)
            items.append((mag, e, sign, zero, inf, nan))
        probes.append(items)
    wave = {wire: sum(((x >> bit) & 1) << t for t, x in enumerate(vectors[key]))
            for wire, (key, bit) in g.src.items()}
    val = simulate(g.cells, wave, (1 << (samples+3))-1)
    for t, items in enumerate(probes, 3):
        def word(bits):
            return sum(((val[x] >> t) & 1) << i for i, x in enumerate(bits) if x)
        truth = [any(x[5] for x in items), any(x[4] and not x[2] for x in items),
                 any(x[4] and x[2] for x in items), all(x[2] and x[3] for x in items),
                 all(x[2] for x in items)]
        require(word(flags) == sum(int(b) << i for i, b in enumerate(truth)), 'flags')
        for band, (exponent, rows) in enumerate(outputs):
            selected = [(x, e, s) for x, e, s, *_ in items
                        if x and (layout.bands == 1 or e >> 8 == band)]
            top = max((e for _, e, _ in selected), default=0)
            require(word(exponent) == ((top >> layout.fine) & ((1 << len(exponent))-1)), 'anchor')
            high = top | ((1 << layout.fine)-1)
            target = sum((-1 if s else 1)*((x << (payload-p)) >> (high-e)) for x, e, s in selected)
            require((sum(map(word, rows))-target) % (1 << layout.width) == 0, ('shift/CSA', t, band))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary_dir', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('--type', choices=FORM, type=int, required=True)
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--save', action='store_true')
    p.add_argument('--logic-only', action='store_true')
    args = p.parse_args()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout'] == 'group')
    lib = None if args.logic_only else load_lib(args.work)
    rows = []
    ty = args.type
    mapping = [col for lane, col in graph['taps'][0] if col < 2*ar.FLOAT[ty][0]]
    for arch, fine, bands, occupied in [('B1', 0, 1, False), ('B8', 3, 1, True),
                                        ('B16', 4, 1, True), ('C16', 4, 2, True)]:
        for cut in (3, 2):
            layout = Layout(args.width, fine, bands, cut)
            g, flags, outputs = make(ty, layout, mapping, occupied)
            validate(ty, layout, mapping, g, flags, outputs)
            spec = dict(ty=FORM[ty], mode=arch, width=args.width, layers3=cut)
            print(spec, flush=True)
            if lib:
                paths = [('s2', 'src', 's2'), ('s3', 's2', 's3'), ('s4', 's3', 'dst')]
                record = measure(g.cells, spec, lib, args.work, stage_paths=paths)
                spec.update({k: record[k] for k in ('s2_ps', 's3_ps', 's4_ps', 'worst_ps', 'um2')})
                print(spec, flush=True)
                rows.append(spec)
    if rows:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        path = BASE/f'docs/experiments/max_align/{FORM[ty]}_w{args.width}.csv'
        if args.save:
            path.parent.mkdir(exist_ok=True)
            path.write_text(buf.getvalue())
        else:
            require(path.read_text() == buf.getvalue(), 'STA drift')


if __name__ == '__main__':
    main()
