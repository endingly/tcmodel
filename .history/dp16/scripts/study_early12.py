"""Real TC frontend -> SMEM/TMEM -> 12-stage SM. No GPU or third-party package for CTest."""
import argparse
from itertools import product
from pathlib import Path
from random import Random
import subprocess
import sys

F16, BF, F32, TF, E4, E5, E23, E32, E21, U8, S8, S32 = range(12)
HALF, TENSOR, NARROW, INTEGER = range(4)
BFMT, TFMT = (HALF, BF, BF, F32), (TENSOR, TF, TF, F32)
COMMIT = 'd96b82180ac9041c09295f3a6a3c2c4e592ddce6'
ARCHIVE = Path(__file__).resolve().parents[1]/'docs/experiments/early12'


def formats():
    yield HALF, F16, F16, F32
    yield HALF, F16, F16, F16
    yield HALF, F16, BF, F32
    yield HALF, BF, F16, F32
    yield BFMT
    yield TFMT
    yield from product([NARROW], range(E4, E21+1), range(E4, E21+1), (F32, F16))
    yield from product([INTEGER], (S8, U8), (S8, U8), [S32])


def sample(rng, t):
    if t == BF:
        return (rng.getrandbits(1) << 15) | (rng.randint(119, 135) << 7) | rng.getrandbits(7)
    if t == TF:
        return (rng.getrandbits(1) << 31) | (rng.randint(119, 135) << 23) | (rng.getrandbits(10) << 13)
    return rng.getrandbits((16, 16, 32, 32, 8, 8, 6, 6, 4, 8, 8, 32)[t])


def run(binary, m, n, c, ops, pause=False):
    data = [m, n, len(ops), int(pause), *c]
    for fmt, flags, shift, load, a, b in ops:
        data.extend((*fmt, flags, shift, int(load), *a, *b))
    out = subprocess.run([binary], input=' '.join(map(str, data))+'\n', text=True,
                         stdout=subprocess.PIPE, check=True).stdout
    words = list(map(int, out.split()))
    if len(words) != 6+2*m*n:
        raise AssertionError('incomplete D')
    return words[:6], words[6::2], words[7::2]


def equal(label, got, expected):
    if got != expected:
        i = next(i for i, (x, y) in enumerate(zip(got, expected)) if x != y)
        raise AssertionError((label, i, hex(got[i]), hex(expected[i])))


def basic(binary):
    rng = Random(2026122101)
    def test(m, n, modes, idx, load, windows=1, peak=False):
        d = modes[0][3]
        c = [sample(rng, d) for _ in range(m*n)]
        if d == S32:
            c = [0x7fffffff, 0x80000000, 1, 0xffffffff]*(m*n//4)
        elif d == F16:
            c[:8] = [0xdead0000 | x for x in (0, 0x8000, 1, 0x7c00, 0xfc00, 0x7e00, 0x3c00, 0x7bff)]
        else:
            c[:8] = [0, 0x80000000, 1, 0x7f800000, 0xff800000, 0x7fc00000, 0x3f800000, 0x7f7fffff]
        ops = []
        for j, fmt in enumerate(modes):
            kind, at, bt, dt = fmt
            k = (16, 8, 32, 32)[kind]
            flags = 4*(idx % 2) if dt == S32 else (idx+j) % 4
            shift = (idx+j) % 16 if kind in (HALF, TENSOR) else 0
            a = [sample(rng, at) for _ in range(m*k)]
            b = [sample(rng, bt) for _ in range(n*k)]
            if len(modes) > 1 and dt == F32:  # keep a previous NaN from hiding later results
                if at == F16:
                    a = [x % 0x4000 for x in a]
                if bt == F16:
                    b = [x % 0x4000 for x in b]
                if at == E4:
                    a = [x % 0x7f for x in a]
                if bt == E4:
                    b = [x % 0x7f for x in b]
            ops.append((fmt, flags, shift, load or j > 0, a, b))
        timing, got, ref = run(binary, m, n, c, ops, not peak)
        equal((modes, idx), got, ref)
        if timing[0] != windows or (load and not timing[1]):
            raise AssertionError(('window/reuse', timing))
        if peak and timing[2:] != [40, 1063, 1082, 1024]:
            raise AssertionError(('peak', timing))
        return m*n
    matrix = list(formats())
    if len(set(matrix)) != 60:
        raise AssertionError('format coverage')
    total = 0
    for i, fmt in enumerate(matrix):
        total += test(64, 8, [fmt], 2*i, False)
        total += test(128, 16, [fmt], 2*i+1, True)
    for shift in range(16):
        total += test(64, 8, [matrix[shift % 2]], shift, True)
    total += test(128, 128, [matrix[0], BFMT, TFMT, matrix[6]]*2, 5, True)
    total += test(64, 32, [matrix[1], BFMT], 7, True, windows=2)
    for fmt in (BFMT, TFMT, matrix[6], matrix[-1]):
        total += test(128, 256, [fmt]*8, 0, True, peak=True)
    print(f'60 formats, overwrite/load, shifts 0..15, mixed streams, 4 peak jobs: {total} final words')


# The exact sum lies just below an odd-even FP32 midpoint.
def midpoint(k):
    return ([0x3f800000, 0x40400000, 0x92800000]+[0]*(k-3),
            [0x3f800000, 103 << 23, 0x3f800000]+[0]*(k-3))


def directed(binary):
    def probe(fmt, a, b, c, want, flags=0, shift=0, exact=None):
        k = (16, 8, 32, 32)[fmt[0]]
        row = (a+[0]*(k-len(a)))*64
        col = (b+[0]*(k-len(b)))*8
        _, got, ref = run(binary, 64, 8, [c or 0]*512,
                          [(fmt, flags, shift, c is not None, row, col)])
        equal((fmt, a, c), got, [want]*512)
        equal(('contract', fmt, a, c), ref, [want if exact is None else exact]*512)

    legacy, half = list(formats())[:2]
    # 1 + 2^-28 is exactly at the p28 tie. One more minimum product crosses it.
    for eps, want in [(0, 0), (1, 100 << 23)]:
        v = [0x3c00, 0x400, eps]
        probe(legacy, v, v, 0xbf800000, want)
    probe(half, [1], [0x3800], None, 0)
    probe(half, [3], [0x3800], None, 2)
    probe(half, [0x8001], [0x3800], None, 0x8000)
    probe(half, [0x7bff], [0x4000], None, 0x7c00)
    probe(half, [0x8000]*16, [0x3c00]*16, None, 0x8000)
    probe(half, [0x8000]*16, [0x3c00]*16, 0, 0)
    probe(half, [0x7c00], [0], None, 0x7e00)
    probe(half, [0x7c00], [0x3c00], 0xfc00, 0x7e00)
    probe(legacy, [], [], 3, 2, shift=1)
    probe(legacy, [], [], 0x80000001, 0x80000000, shift=15)
    for fmt, shift in [(BFMT, 16), (TFMT, 0)]:
        a, b = midpoint(16 if shift else 8)
        probe(fmt, [x >> shift for x in a], [x >> shift for x in b], 0, 0x3f800002, exact=0x3f800001)
        big, one, neg = [v >> shift for v in (0x58800000, 0x3f800000, 0xd8800000)]
        probe(fmt, [big, one, big], [big, one, neg], 0, 0, exact=0x3f800000)
        probe(fmt, [big, one], [big, one], 0xf1800000, 0, exact=0x3f800000)
        probe(fmt, [one], [one], 0xc0000000, 0, shift=1)
    signed = (INTEGER, S8, S8, S32)
    probe(signed, [128], [128], 0x7fffffff, 0x80003fff)
    probe(signed, [128], [128], 0x7fffffff, 0x7fffffff, flags=4)
    probe(signed, [128], [127], 0x80000000, 0x80000000, flags=4)
    print('23 directed tiles: p28/RNE, specials, zeros, input-D, cancellation, S32')


# Independent integer grid at 2^-300. Quantize individual product magnitudes to the
# bin floor before the signed sum. No CSA, normalized root, jam or host floats.
def grid(a, b, c, frac, window):
    def decode(x, f):
        e = (x >> f) & 255
        sig = (x & ((1 << f)-1)) | ((e != 0) << f)
        return (-sig if x >> (8+f) else sig), max(1, e)
    terms = []
    for x, y in zip(a, b):
        u, e = decode(x, frac)
        v, h = decode(y, frac)
        if u*v:
            terms.append((u*v, e+h))
    top = max((s for _, s in terms), default=0)//16
    drop = max(0, 300+16*top-(317 if frac == 7 else 318)) if window else 0
    raw, exp = decode(c, 23)
    result = raw << (exp+150)
    for p, s in terms:
        mag = abs(p) << (300+s-254-2*frac)
        mag = (mag >> drop) << drop
        result += -mag if p < 0 else mag
    if not result:
        return 0
    x = abs(result)
    shift = max(151, x.bit_length()-24)
    q, rem = divmod(x, 1 << shift)
    if rem*2 > 1 << shift or (rem*2 == 1 << shift and q % 2):
        q += 1
    return (int(result < 0) << 31) | min(0x7f800000, ((shift-151) << 23)+q)


def ulp(x, y):
    def rank(v):
        return -(v & 0x7fffffff) if v >> 31 else v
    return abs(rank(x)-rank(y))


def vanished(words, ref):
    return sum((x & 0x7fffffff) == 0 and (y & 0x7fffffff) != 0 for x, y in zip(words, ref))


def precision(binary, public):
    for name, fmt, f, k in [('bf16', BFMT, 7, 16), ('tf32', TFMT, 10, 8)]:
        if public and public(*midpoint(k), 0, a_format=name) != 0x3f800001:
            raise AssertionError('midpoint witness drift')
        rng = Random(20261221+k)
        m, n = 128, 32
        def value(e):
            return (rng.randrange(2) << (8+f)) | ((127+e) << f) | rng.getrandbits(f)
        def vector(case, side):
            if case.startswith('cancel'):
                # +2^100, cancelling term either here or in C, and signed residual.
                hi = 177 << f
                neg = hi | (side << (8+f))
                small = value(0) if side else value(rng.randint(-120, 96))
                return [hi, neg if case == 'cancel' else 0, small]+[0]*(k-3)
            low, high = {'local': (-8, 8), 'spread': (-48, 48), 'finite': (-126, 60),
                         'chain8': (-126, 60)}[case]
            return [value(rng.randint(low, high)) for _ in range(k)]
        def container(v):
            return [x << (23-f) for x in v]
        for case in ('local', 'spread', 'finite', 'chain8', 'cancel', 'cancel_c'):
            c = [0xf1800000 if case == 'cancel_c' else 0]*(m*n)
            steps = 8 if case == 'chain8' else 1
            ops, expected, exact, commercial = [], c.copy(), c.copy(), c.copy()
            for _ in range(steps):
                rows = [vector(case, 0) for _ in range(m)]
                cols = [vector(case, 1) for _ in range(n)]
                a = sum(rows, [])
                b = sum(cols, [])
                ops.append((fmt, 0, 0, True, a if f == 7 else container(a), b if f == 7 else container(b)))
                for i, (r, col) in enumerate(product(rows, cols)):
                    expected[i] = grid(r, col, expected[i], f, True)
                    exact[i] = grid(r, col, exact[i], f, False)
                    if public:
                        commercial[i] = public(container(r), container(col), commercial[i], a_format=name)
            timing, got, ref = run(binary, m, n, c, ops, True)
            equal((name, case, 'fmodel'), ref, exact)
            equal((name, case, 'B16'), got, expected)
            errors = [ulp(x, y) for x, y in zip(got, ref)]
            if case == 'local' and any(errors):
                raise AssertionError('local exactness')
            if case in ('spread', 'finite') and max(errors) > 1:
                raise AssertionError((case, max(errors)))
            if case.startswith('cancel') and not vanished(got, ref):
                raise AssertionError('missing cancellation witness')
            record = [name, case, steps, m*n, sum(bool(e) for e in errors), max(errors),
                      sum(e > 1 for e in errors), vanished(got, ref)]
            if public:
                other = [ulp(x, y) for x, y in zip(commercial, ref)]
                record += [sum(bool(e) for e in other), max(other), sum(e > 1 for e in other),
                           vanished(commercial, ref),
                           sum(x < y for x,y in zip(errors,other)), sum(x > y for x,y in zip(errors,other))]
                # Population gates only. A per-point dominance claim is falsified by the data.
                if any(record[x] > record[x+4] for x in (4, 5, 6, 7)):
                    raise AssertionError(('comparative regression', record))
            print(*record)
            yield record


def frozen(binary):
    from tcgen05_model.validation import _unscaled_vectors, _edge_vectors
    from tcgen05_model import mma_dot
    for label, _, op, word in [*_unscaled_vectors(), *_edge_vectors()]:
        name = label.split('-')[0]
        if name not in ('bf16','tf32'):
            continue
        fmt = BFMT if name == 'bf16' else TFMT
        def quantize(v):
            return [x >> 16 if fmt == BFMT else x & ~8191 for x in v]
        expected = mma_dot(op.a, op.b, op.c, a_format=name)
        if expected != word:
            raise AssertionError('upstream vector drift')
        _, got, ref = run(binary, 64, 8, [op.c]*512,
                          [(fmt, 0, 0, True, quantize(op.a)*64, quantize(op.b)*8)])
        equal(label, got, ref)
        yield [label, hex(word), hex(got[0]), hex(ref[0])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary', type=Path)
    parser.add_argument('--public', type=Path, help='pinned local sf-tensor/tcgen05 checkout')
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    directed(args.binary)
    basic(args.binary)
    if not args.public:
        list(precision(args.binary, None))
        return
    rev = subprocess.check_output(['git', '-C', args.public, 'rev-parse', 'HEAD'], text=True).strip()
    if rev != COMMIT:
        raise ValueError(rev)
    sys.path.insert(0, str(args.public.resolve()))
    from tcgen05_model import mma_dot
    def archive(name, header, rows):
        lines = [header]+[','.join(map(str, row)) for row in rows]
        text = '\n'.join(lines)+'\n'
        path = ARCHIVE/name
        if args.save:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        elif text != path.read_text():
            raise AssertionError(name)
    archive('precision.csv', 'type,case,steps,points,diff,max_ulp,gt1,vanish,public_diff,public_max_ulp,'
            'public_gt1,public_vanish,better,worse', precision(args.binary, mma_dot))
    archive('frozen.csv', 'case,b200,candidate,fmodel', frozen(args.binary))


if __name__ == '__main__':
    main()
