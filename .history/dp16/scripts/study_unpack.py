"""Raw 256-bit vector to compact_4, S1 carry-save products and their numeric metadata."""
import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
import random
import subprocess

from study_b_control import buffer_tree, measure, require, simulate
from study_b_shift import load_lib, read_graph
from study_s0_hold import front, latch

# name -> (TcType, Mode, exponent, fraction), matching tc_idesc.hpp
FORMATS = dict(f16=(0, 0, 5, 10), bf16=(1, 0, 8, 7), tf32=(3, 0, 8, 10),
               e4=(4, 2, 4, 3), e5=(5, 2, 5, 2), e23=(6, 2, 2, 3),
               e32=(7, 2, 3, 2), e21=(8, 2, 2, 1), fp4=(8, 3, 2, 1),
               u8=(9, 1, 0, 0), s8=(10, 1, 0, 0))
LANES = (1, 2, 2, 4)


class Gates:
    """Shared combinational nodes. None denotes a compile-time zero."""
    def __init__(self, cells, prefix='z'):
        self.prefix = prefix
        self.cells = cells
        self.cache = {}

    def gate(self, kind, **pins):
        key = kind, tuple(pins.values())
        if key not in self.cache:
            y = f'{self.prefix}{len(self.cache)}'
            self.cells.append((kind, 'g'+y, dict(**pins, Y=y)))
            self.cache[key] = y
        return self.cache[key]

    def inv(self, a):
        return self.gate('INVx1', A=a)

    def both(self, a, b):
        if a is None or b is None:
            return None
        return self.gate('AND2x2', A=a, B=b)

    def xor(self, a, b):
        if not a or not b:
            return a or b
        return self.gate('XOR2x1', A=a, B=b)

    def tree(self, bits, kind='OR2x2'):
        v = list(dict.fromkeys(x for x in bits if x))
        if not v:
            return None
        while len(v) > 1:
            v = [self.gate(kind, A=a, B=b) for a, b in zip(v[::2], v[1::2])] + (v[-1:] if len(v)%2 else [])
        return v[0]

    def choose(self, terms):
        # Fuse two terms of the one-hot decode per AO22.
        items = [(x, key) for x, key in terms if x]
        outputs = [self.gate('AO22x1', A1=a, A2=b, B1=c, B2=d)
                   for (a, b), (c, d) in zip(items[::2], items[1::2])]
        if len(items)%2:
            outputs.append(self.both(*items[-1]))
        return self.tree(outputs)

    def add(self, x, y):
        # Parallel prefix. Packed narrow exponents leave a zero bit above each field.
        p = [self.xor(a, b) for a, b in zip(x, y)]
        g = [self.both(a, b) for a, b in zip(x, y)]
        prop = p.copy()
        for step in (1, 2, 4, 8):
            for i in range(len(p)-1, step-1, -1):
                g[i] = self.gate('AO21x1', A1=prop[i], A2=g[i-step], B=g[i])
                if i >= 2*step:
                    prop[i] = self.both(prop[i], prop[i-step])
        return [p[0]] + [self.xor(a, b) for a, b in zip(p[1:], g)] + [g[-1]]


def decode(g, raw, side, high, correction):
    """39 S0 fields, LSB first. Unused TF32 upper positions produce no terms."""
    terms = [[] for _ in range(39)]
    for name, (_, mode, eb, fb) in FORMATS.items():
        if name == 'tf32' and high:
            continue
        control = side+'_'+name

        def emit(i, bit):
            if bit:
                terms[i].append((bit, control))

        n = LANES[mode]
        for lane in range(n):
            x = raw[13:] if name == 'tf32' else raw[lane*16//n:16]
            if not eb:
                signed = name == 's8'
                for j in range(8):
                    bit = x[j]
                    if signed and not correction and j:
                        # Conditional two's complement: toggle above the first set bit.
                        bit = g.xor(bit, g.both(x[7], g.tree(x[:j])))
                    emit(lane*8+j, bit)
                if signed:
                    emit(27+lane, x[7])
                emit(31+lane, g.inv(g.tree(x[:8])))
                continue
            frac, exponent = x[:fb], x[fb:fb+eb]
            present = g.tree(exponent)
            nonzero = g.tree(frac)
            special = None
            if mode == 0 or name == 'e5':
                special = g.tree(exponent, 'AND2x2')
                emit(35+lane, g.both(special, g.inv(nonzero)))
                emit(37+lane, g.both(special, nonzero))
            if name == 'e4':
                special = g.tree(exponent+frac, 'AND2x2')
                emit(37+lane, special)
            emit(27+lane, g.xor(x[eb+fb], side+'_neg'))
            emit(31+lane, g.inv(g.tree([present, nonzero])))
            for j, bit in enumerate(exponent):
                emit(16+lane*12//n+j, bit if j else g.tree([bit, g.inv(present)]))
            for j, bit in enumerate(frac+[present]):
                emit(lane*(8//n)+j, g.both(bit, g.inv(special)) if special else bit)
    return [g.choose(row) for row in terms]


def metadata(g, x, y):
    bits = g.add(x[:11], y[:11])
    bits += [g.xor(a, b) for a, b in zip(x[11:15], y[11:15])]
    zero, inf, nan = [], [], []
    for i in range(4):
        z = g.tree([x[15+i], y[15+i]])
        if i < 2:
            f = g.tree([x[19+i], y[19+i]])
            bad = g.tree([x[21+i], y[21+i], g.both(z, f)])
            nan.append(bad)
            inf.append(g.both(f, g.inv(bad)))
            z = g.both(z, g.inv(bad))
        zero.append(z)
    return bits+zero+inf+nan


def flip_map(graph):
    # Identify sign-weight bits by logical coordinate after the H transpose.
    pp = [f'w{i}' for i, node in enumerate(graph['nodes'], 33) if node[0] == 0]
    flip = {}
    for index, wire in enumerate(pp[:128]):
        if index < 64:
            i, j = divmod(index, 8)
        else:
            bit, k = divmod((index-64)//2, 8)
            i, j = (4*(k//4)+bit, 4+k%4) if index%2 else (k, bit)
        if i == 7 or j == 7:
            flip[wire] = 'ab' if i == j else 'a' if i == 7 else 'b'
    require(len(flip) == 30, 'INT sign locations')
    return flip


def build(graph, correction, fanout, *, gates=Gates, combine=metadata, fold=False):
    cells = []
    g = gates(cells)
    flip = flip_map(graph) if correction else {}
    for cell, inst, pins in front(graph, 'compact_4', 100000):
        if inst.startswith('src'):
            continue
        unit, _, wire = pins.get('Y', '').partition('_')
        if wire in flip:
            require(cell == 'AND2x2', 'missing PP')
            enable = f'bw{int(unit[1:])//16}_{flip[wire]}'
            cells.append((cell, inst, dict(pins, Y='raw'+pins['Y'])))
            cells.append(('XOR2x1', 'invert'+inst, dict(A='raw'+pins['Y'], B=enable, Y=pins['Y'])))
        else:
            cells.append((cell, inst, pins))

    for side in ('a', 'b'):
        for key in [*FORMATS, 'neg']:
            q = side+'_'+key
            latch(cells, 'ctrl_mode_'+q, 'd_'+q, q)
    # Per-pipe 4+4 type bits and two packing bits follow the results to S1.
    for i in range(10):
        latch(cells, f'ctrl_mode_id{i}', f'id{i}', f'rid{i}')
        latch(cells, f'mode_id{i}', f'rid{i}', f'fid{i}')
        latch(cells, f'dst_id{i}', f'fid{i}', f'oid{i}')
    if correction:
        for dot in range(8):
            for key, value in [('a', 'a_s8'), ('b', 'b_s8'), ('ab', g.xor('a_s8', 'b_s8'))]:
                q = f'bw{dot}_{key}'
                latch(cells, 'mode'+q, value, q)
    fields = {}
    for side, count in [('a', 4), ('b', 2)]:
        for v in range(count):
            raw = []
            for j in range(256):
                q = f'{side}{v}raw{j}'
                latch(cells, 'src'+q, 'd'+q, q)
                raw.append(q)
            for k in range(16):
                j = k*16
                inputs = raw[j:j+16]+raw[j+128:j+144]
                bits = decode(g, inputs, side, k >= 8, correction)
                require(len(bits) == 39 and all(bits), 'unconnected S0')
                unit = (2*v if side == 'a' else v)*16+k
                for i, bit in enumerate(bits[:16]):
                    y = f'x{unit}_rw{i+(1 if side == "a" else 17)}'
                    cells.append(('BUFx3', 'drive'+y, dict(A=bit, Y=y)))
                ff = []
                if fold:
                    # Exceptional code {Z,I}: finite=00, zero=10, Inf=01, NaN=11.
                    for i in range(2):
                        for j in (31, 35):
                            bits[j+i] = g.tree([bits[j+i], bits[37+i]])
                    bits = bits[:37]
                for i, bit in enumerate(bits[16:]):
                    q = f'{side}{v}m{k}_{i}'
                    latch(cells, 'data'+q, bit, q, 'load' if side == 'a' else None)
                    ff.append(q)
                fields[side, v, k] = ff
    for pos in range(128):
        dot, k = divmod(pos, 16)
        bits = combine(g, fields['a', dot//2, k], fields['b', dot%2, k])
        for i, bit in enumerate(bits):
            q = f'meta{pos}_{i}'
            latch(cells, 'dst'+q, bit, q)
    buffer_tree(cells, fanout)
    return cells


def vectors(binary):
    """A changing idle bus, repeated B-only issues, every supported multiplicand pairing."""
    rng = random.Random(120218)
    narrow = [f for f, (_, m, _, _) in FORMATS.items() if m == 2]
    pairs = [*product(['f16', 'bf16'], repeat=2), ('tf32', 'tf32'), *product(narrow, repeat=2),
             ('fp4', 'fp4'), *product(['s8', 'u8'], repeat=2)]
    wave = defaultdict(int)
    keys = {}
    frames = []

    def vector(fmt, negate, side, v, t, fill):
        tid, mode, eb, fb = FORMATS[fmt]
        n = LANES[mode]
        words = []
        for k in range(8 if fmt == 'tf32' else 16):
            word = 0
            for i in range(n):
                size = eb+fb+1 if eb else 8
                value = rng.getrandbits(size)
                if fill == 0:
                    value = [0, 1, (1 << (size-1)), (1 << size)-1,
                             (1 << (size-1))-1, ((1 << eb)-1) << fb, 2, 3][(k+v+i)%8]
                if fill == 1:
                    value = (1 << (size-1))-1
                if fill == 2:
                    value = 0
                word |= value << (i*16//n)
            words.append(word << 13 if fmt == 'tf32' else word)
        encoded = [keys.setdefault((tid, mode, negate, x), len(keys)) for x in words]
        if fmt == 'tf32':
            words = [x & 65535 for x in words]+[x >> 16 for x in words]
            encoded += [None]*8
        for k, word in enumerate(words):
            for bit in range(16):
                wave[f'{side}{v}raw{k*16+bit}'] |= ((word >> bit) & 1) << t
        return encoded

    for turn in range(4):
        for a, b in pairs:
            mode = FORMATS[a][1]
            for batch in range(6):
                t = len(frames)
                idle = batch == 2
                head = batch == 0
                wave['load'] |= int(head) << t
                code = FORMATS[a][0] | (FORMATS[b][0] << 4) | (mode << 8)
                for bit in range(10):
                    wave[f'rid{bit}'] |= ((code >> bit) & 1) << t
                for key in (1, 2, 3, 4):
                    wave[f'r{key}'] |= int(bool(key & (1 << mode))) << t
                for side, fmt, count, flag in [('a', a, 4, 1), ('b', b, 2, 2)]:
                    negate = int(mode != 1 and bool(turn & flag))
                    for key in FORMATS:
                        wave[f'{side}_{key}'] |= int(key == fmt) << t
                    wave[side+'_neg'] |= negate << t
                    fill = (turn if head else 3) if side == 'a' else (batch if turn != 3 else 3)
                    current = [vector(fmt, negate, side, v, t, fill) for v in range(count)]
                    if side == 'a' and head:
                        resident = current
                frames.append(None if idle else (code, resident, current))
    data = ''.join(' '.join(map(str, key))+'\n' for key in keys)
    lines = subprocess.check_output([binary, '--vectors'], input=data, text=True).splitlines()
    require(len(lines) == len(keys), 'short S0 oracle')
    table = [tuple(map(int, row.split())) for row in lines]
    # For each active integer dot compare both downstream policies with the
    # independent fmodel. These operations are outside the timed S1 circuit.
    raw = [key[-1] for key in keys]
    dots = []
    for frame in frames:
        if frame is None or frame[0] >> 8 != 1:
            continue
        code, av, bv = frame
        for dot in range(8):
            operands = [str((raw[idx] >> shift) & 255) for group in (av[dot//2], bv[dot%2])
                        for idx in group for shift in (0, 8)]
            dots.append(f'{code & 15} {(code >> 4) & 15} ' + ' '.join(operands))
    results = subprocess.check_output([binary, '--int-dots'], input='\n'.join(dots)+'\n', text=True)
    require(len(results.splitlines()) == len(dots), 'short integer oracle')
    return wave, frames, table, [list(map(int, row.split())) for row in results.splitlines()]


def verify(cells, graph, stimulus, correction, *, aliases=None, reference=None):
    wave, frames, table, oracle = stimulus
    dot_index = 0
    values = simulate(cells, wave, (1 << (len(frames)+2))-1)
    if aliases:
        values.update({name: values[wire] for name, wire in aliases.items()})
    controls = [values[f'oid{i}'] for i in range(10)]
    results = [[values[f'x{pos}_q{i}'] for i in range(60)] for pos in range(128)]
    metadata_bits = [[values[f'meta{pos}_{i}'] for i in range(24)] for pos in range(128)]
    if reference is not None:
        # Every observed carry-save wire, not just U+V, must match on the same edge.
        for mode, taps in graph['taps'].items():
            valid = sum(1 << t for t, f in enumerate(frames, 2) if f and f[0] >> 8 == mode)
            for pos in range(128):
                for j in range(len(taps)):
                    key = f'x{pos}_q{j}'
                    require(not ((values[key] ^ reference[key]) & valid), ('dual row', key, mode))
                for j in range(24):
                    key = f'meta{pos}_{j}'
                    require(not ((values[key] ^ reference[key]) & valid), ('metadata', key, mode))
    checked = 0
    for t, frame in enumerate(frames, 2):
        if frame is None:
            continue
        code, av, bv = frame
        tag = sum(((x >> t) & 1) << j for j, x in enumerate(controls))
        require(code == tag, 'format drift')
        mode = tag >> 8
        w, n = (11, 8, 4, 2)[mode], LANES[mode]
        sa, sb = (tag & 15) == 10, ((tag >> 4) & 15) == 10
        offset = ((sa+sb)*16256 + (sa != sb)*16384) if correction else 0
        sums = [0]*8
        for pos in range(128):
            dot, k = divmod(pos, 16)
            x, y = av[dot//2][k], bv[dot%2][k]
            parts = [0]*n
            for wire, (lane, j) in zip(results[pos], graph['taps'][mode]):
                parts[lane] += ((wire >> t) & 1) << j
            bits = sum(((v >> t) & 1) << j for j, v in enumerate(metadata_bits[pos]))
            if x is None:
                require(y is None and not bits and not any(parts), 'inactive TF32 slots')
                continue
            # Always use unsigned magnitudes from the independent absolute-value model.
            lhs, rhs = table[x][0], table[y][0]
            flags = 0
            for lane in range(n):
                def flag(value, bit):
                    return (value >> (bit+lane)) & 1

                sign = flag(lhs ^ rhs, 27)
                z = flag(lhs | rhs, 31)
                inf = flag(lhs | rhs, 35) if lane < 2 else 0
                nan = (flag(lhs | rhs, 37) or (z and inf)) if lane < 2 else 0
                flags |= sign << (lane+12) | (z and not nan) << (lane+16)
                flags |= (inf and not nan) << (lane+20) | nan << (lane+22)
                e = lane * (12//n)
                submask = (1 << (12//n-1))-1
                flags |= (((lhs >> (16+e)) & submask) + ((rhs >> (16+e)) & submask)) << e
                m = (1 << w)-1
                mag = ((lhs >> (w*lane)) & m)*((rhs >> (w*lane)) & m)
                if correction and mode == 1:
                    mag = (-mag if sign else mag)+offset
                require(mag == parts[lane], ('value', correction, t, pos, lane, tag, mag, parts))
                if mode == 1:
                    sums[dot] += -parts[lane] if not correction and sign else parts[lane]
                checked += 1
            require(bits == flags, ('metadata', t, pos, tag, hex(bits), hex(flags)))
        if mode == 1:
            for total in sums:
                final = []
                for c in (0, 2**31-1, -2**31):
                    exact = total - 32*offset + c
                    final.extend([exact % 2**32, max(-2**31, min(2**31-1, exact)) % 2**32])
                require(final == oracle[dot_index], 'integer total or final saturation')
                dot_index += 1
    require(dot_index == len(oracle) == 640, 'integer dot count')
    print(f'{checked} active products, {len(frames)} launch edges, correction={correction}')
    return {key: value for key, value in values.items() if '_q' in key or key.startswith('meta')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary_dir', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--logic-only', action='store_true')
    parser.add_argument('--fanout', type=int, default=8, choices=[4, 8, 12, 16])
    args = parser.parse_args()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout'] == 'group')
    lib = None if args.logic_only else load_lib(args.work)
    stimulus = vectors(args.binary_dir/'raw_unpack')
    rows = []
    for correction in (False, True):
        cells = build(graph, correction, args.fanout)
        verify(cells, graph, stimulus, correction)
        if lib:
            spec = dict(kind='pp' if correction else 'abs', fanout=args.fanout)
            paths = [('decode', 'src', 'dataa* datab'), ('product_meta', 'data', 'dstmeta')]
            row = measure(cells, spec, lib, args.work, hold=True, extra_paths=paths)
            print(row)
            rows.append(row)
    if rows:
        with (args.work/f'unpack{args.fanout}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
