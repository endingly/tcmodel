"""Feed real, uncompressed B-group registers to a three-edge S2/S3/S4 candidate."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import argparse
import csv
import io
import random
import subprocess
import sys

from study_b_control import simulate, require
from study_unpack import FORMATS, build, read_graph

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/'model/cmodel/src/tensor_core/dp16'))
sys.path.insert(0, str(BASE.parents[1]/'model/fmodel/test/tensor_core/dp16'))
import align_reduce as ar
import test_tc_dot as ref

NAMES = {t: name for name, (t, m, _, _) in FORMATS.items() if m != 3}
SAMPLES = 12


def operands(rng, t, k, turn, side, lane):
    if t in (ref.U8, ref.S8):
        value = (255 if t == ref.U8 else 128)
        if turn == 1 and side:
            value = 127
        return [value]*k if turn < 2 else [rng.randrange(256) for _ in range(k)]
    _, _, eb, fb = FORMATS[NAMES[t]]
    sign = 1 << (eb+fb)
    one = ((1 << (eb-1))-1) << fb
    limit = {ref.F16: 0x7bff, ref.BF16: 0x7f7f, ref.TF32: 0x3fbff}.get(t)
    if limit is None:
        limit = ref.SMALL[t][0]
    if turn == 0:
        data = [limit]*k
    elif turn == 1:
        data = [one if side else sign]*k
    elif turn == 2:
        data = [limit, limit ^ (sign if side else 0), one]+[0]*(k-3)
    elif turn == 3:
        data = [1]*k
    elif turn == 4:
        data = [one if side else sign | one]*k
        if not side and lane % 2:
            data[0] = one
            if t == ref.E2M1:
                data[1] = sign | 5  # +1, -3, 14×-1 and 16×-1 give the same unscaled sum.
    elif turn == 5:
        data = [rng.randrange(2*sign) for _ in range(k)]
        if t in (ref.F16, ref.BF16, ref.TF32, ref.E5M2):
            data[0] = limit+1
            data[1] = (limit+1)|sign
        if t == ref.E4M3:
            data[0] = 127
    elif turn == 6:
        data = [rng.choice((0, 1, sign, limit, limit|sign, one)) for _ in range(k)]
    else:
        data = [rng.randint(0, limit)|(rng.getrandbits(1)*sign) for _ in range(k)]
    return [x << 13 for x in data] if t == ref.TF32 else data


def scales(rng, st, groups, turn):
    if not groups:
        return ()
    unit = 127 if st == ref.UE8 else 56
    if turn in (0, 1, 2, 3):
        return ((st, unit, unit),)*groups
    if turn == 4:
        return ((st, 0, unit),)*groups
    if turn == 5:
        return ((st, 255 if st == ref.UE8 else 127, unit),)*groups
    bound = 255 if st == ref.UE8 else 127
    return tuple((st, rng.randrange(bound), rng.randrange(bound)) for _ in range(groups))


def vectors(binary, unscaled_only=False):
    rng = random.Random(20261221)
    wave, frames, requests = defaultdict(int), [], []
    for fmt in ref.formats():
        kind, at, bt, dt, st, ng = fmt
        if unscaled_only and ng:
            continue
        k = ref.K[kind]
        mode = 3 if k == 64 else FORMATS[NAMES[at]][1]
        for turn in range(SAMPLES):
            t = len(frames)
            code = at | bt << 4 | mode << 8
            for bit in range(10):
                wave[f'rid{bit}'] |= ((code >> bit) & 1) << t
            for key in (1, 2, 3, 4):
                wave[f'r{key}'] |= int(bool(key & (1 << mode))) << t
            load = turn != 11
            wave['load'] |= int(load) << t
            flags = (4 if turn%2 else 0) if mode == 1 else (turn%4 if turn >= 7 else 0)
            if not load and mode != 1:
                flags &= ~1  # previous turn 10 has negate_a=0
            for side, ty, count in [('a', at, 4), ('b', bt, 2)]:
                name = NAMES[ty] if mode != 3 else 'fp4'
                for f in FORMATS:
                    wave[side+'_'+f] |= int(name == f) << t
                wave[side+'_neg'] |= int(bool(flags & (1 if side == 'a' else 2))) << t
                rows = [operands(rng, ty, k, turn, side == 'b', j) for j in range(count)]
                for j, raw in enumerate(rows):
                    if ty == ref.TF32:
                        words = [v & 65535 for v in raw]+[v >> 16 for v in raw]
                    else:
                        words = raw
                    for lane, word in enumerate(words):
                        width = 256//len(words)
                        for bit in range(width):
                            wave[f'{side}{j}raw{lane*width+bit}'] |= ((word >> bit) & 1) << t
                if side == 'a' and load:
                    a = rows
            cases = []
            # Scale A is held with its row. Each B column has its own factor
            # vector. This sideband has no memory port or access latency here.
            if load:
                scale_a = [scales(rng, st, ng, turn) for _ in range(4)]
            scale_b = [scales(rng, st, ng, turn) for _ in range(2)]
            for dot in range(8):
                sc = tuple((st, left[1], right[2]) for left, right in
                           zip(scale_a[dot//2], scale_b[dot%2]))
                c = -1 if turn < 7 else rng.choice(
                    (0, 0x80000000, 0x7fffffff) if mode == 1 else
                    (0, 1, 0xbc00, 0x8000) if dt == ref.F16 else (0, 1, 0xbf800000, 0x80000000))
                x, y = a[dot//2], rows[dot%2]
                requests.append(' '.join(map(str, (*fmt, flags, -1, c, *x, *y,
                                                   *(s[1] for s in sc), *(s[2] for s in sc)))))
                cases.append((x, y, sc, dt, c, flags))
            frames.append((code, turn, cases))
    results = subprocess.check_output([binary/'s4_reference', '--vectors'],
                                      input='\n'.join(requests)+'\n', text=True)
    oracle = [tuple(map(int, row.split())) for row in results.splitlines()]
    require(len(oracle) == 8*len(frames), 'reference count')
    return wave, frames, oracle


def tail(result, dt, c, flags, baseline):
    # Software observation only. S4 does not round, multiply scales or consume C.
    total = Fraction(0)
    nan = pos = neg = False
    minus_zero = True
    for block in result.blocks:
        require(len(block.rows) == 2, 'S4 is not carry-save')
        n = sum(block.rows) % (1 << block.width)
        if n >> (block.width-1):
            n -= 1 << block.width
        scale = Fraction(1)
        if block.scale:
            st, x, y = block.scale
            if (255 if st == ref.UE8 else 127) in (x, y):
                nan = True
            elif st == ref.UE8:
                scale = ref.power(x+y-254)
            else:
                scale = ref.value(ref.E4M3, x)*ref.value(ref.E4M3, y)
        f = block.flags
        nan |= f.nan
        pos |= f.pos_inf
        neg |= f.neg_inf
        minus_zero &= f.all_neg_zero if scale else f.all_negative
        total += n*ref.power(block.base)*scale
    if dt == ref.S32:
        initial = 0 if c < 0 else c-(1 << 32) if c >= 1 << 31 else c
        value = int(total)+initial
        if flags & 4:
            value = max(-(1 << 31), min(value, (1 << 31)-1))
        return value % (1 << 32)
    half = dt == ref.F16
    sign, inf = (0x8000, 0x7c00) if half else (0x80000000, 0x7f800000)
    if nan or (pos and neg):
        return 0x7e00 if half else 0x7fc00000
    if pos or neg:
        return inf | (sign if neg else 0)
    if baseline and total:
        unit = ref.power(abs(total.numerator).bit_length()-total.denominator.bit_length()-27)
        total = round(total/unit)*unit
    if c >= 0:
        minus_zero &= c == sign
        total += ref.value(dt, c)
    return sign if not total and minus_zero else ref.encode(total, dt)


def check_block(block, code, raw, index):
    # Decode finite operands independently using Python struct / Fraction.
    x, y, scales_in, _, _, flags = raw
    size = len(x)//max(1, len(scales_in))
    require(block.scale == (scales_in[index] if scales_in else ()), 'scale drift')
    terms = []
    for k in range(index*size, (index+1)*size):
        for ty, raw_bits in ((code & 15, x[k]), (code >> 4 & 15, y[k])):
            if ty in ref.SMALL:
                limit = ref.SMALL[ty][0]
                if (raw_bits & ((1 << limit.bit_length())-1)) > limit:
                    return
        try:
            v = ref.value(code & 15, x[k])*ref.value(code >> 4 & 15, y[k])
        except (ValueError, OverflowError):
            return
        terms.append(-v if flags in (1, 2) else v)
    exact = sum(terms)/ref.power(block.base)
    require(exact.denominator == 1 and -(1 << (block.width-1)) <= exact < (1 << (block.width-1)),
            'unrepresentable block')
    require(sum(block.rows) % (1 << block.width) == int(exact) % (1 << block.width), 'block sum')


def run(binary):
    graph = next(g for g in read_graph(binary/'shift_probe') if g['layout'] == 'group')
    wave, frames, oracle = vectors(binary)
    values = simulate(build(graph, False, 8), wave, (1 << (len(frames)+2))-1)
    pipes = [ar.Pipeline(graph['taps']) for _ in range(8)]
    controls = [ar.Pipeline(graph['taps'], split=False) for _ in range(8)]
    stats = defaultdict(lambda: [0, 0, 0])
    checked = baselines = 0
    for t in range(len(frames)+3):
        sample = t+2
        for dot, pipe in enumerate(pipes):
            issue = None
            if t < len(frames):
                code = sum(((values[f'oid{i}'] >> sample) & 1) << i for i in range(10))
                require(code == frames[t][0], 'format drift')
                payload = []
                for pos in range(dot*16, dot*16+16):
                    read = lambda s, n: sum(((values[f'{s}{i}'] >> sample) & 1) << i for i in range(n))
                    payload.append((read(f'x{pos}_q', 60), read(f'meta{pos}_', 24)))
                issue = ar.Issue(t*8+dot, code, tuple(payload), frames[t][2][dot][2])
                if t == 0 and dot == 0:
                    first = issue
            result = pipe.tick(issue)
            single = controls[dot].tick(issue)
            require(bool(single) == bool(result), 'counter split latency')
            require(bool(result) == (t >= 3), 'unexpected bubble')
            if result:
                tag = (t-3)*8+dot
                code, turn, cases = frames[t-3]
                raw = cases[dot]
                require(result.tag == tag and result.code == code, 'tag drift')
                for j, block in enumerate(result.blocks):
                    old = single.blocks[j]
                    require((sum(old.rows)-sum(block.rows)) % (1 << block.width) == 0
                            and block.flags == old.flags, 'negative compensation')
                    if turn == 4 and block.scale and block.scale[0] == ref.UE4:
                        require(oracle[tag][0] == (0 if (dot//2)%2 else 0x80000000), 'zero scale')
                    check_block(block, code, raw, j)
                    key = (code & 15, code >> 4 & 15, len(result.blocks), block.base, block.width)
                    stats[key][0] += 1
                exact, legacy = oracle[tag]
                for baseline, target in [(False, exact), (True, legacy)]:
                    if target == -1:
                        continue
                    got = tail(result, *raw[3:], baseline)
                    require(got == target, (tag, code, turn, hex(got), hex(target)))
                    baselines += baseline
                checked += 1
            if pipe.aligned:
                for block in pipe.aligned.blocks:
                    key = (pipe.aligned.code & 15, pipe.aligned.code >> 4 & 15,
                           len(pipe.aligned.blocks), block.base, block.width)
                    # Necessary bit span for an exact fixed-point window (magnitudes only).
                    nums = [fine << coarse for fine, coarse, _ in block.rows if fine]
                    if nums:
                        span = max(n.bit_length() for n in nums)-min((n & -n).bit_length()-1 for n in nums)
                        stats[key][1] += span > 85
                        stats[key][2] = max(stats[key][2], span)

    require(checked == 8*len(frames) and baselines == 96, 'lost output')
    for pipe in pipes:
        require(pipe.tick(first) is None and pipe.tick(first) is None, 'reset setup')
        require(pipe.tick(reset=True) is None, 'reset')
        for item in [None, first, None, None]:
            require(pipe.tick(item) is None, 'cancelled batch or bubble')
        require(pipe.tick().tag == first.tag and pipe.tick() is None, 'drain')
    print(len(frames), 'full batches,', checked, 'dots,', baselines, 'legacy comparisons')
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(('a', 'b', 'blocks_per_dot', 'base', 'width', 'blocks', 'span_gt85', 'max_span'))
    for (a, b, count, base, width), samples in sorted(stats.items()):
        w.writerow((NAMES[a], NAMES[b], count, base, width, *samples))
    return buf.getvalue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bin', type=Path)
    parser.add_argument('--save', action='store_true')
    opts = parser.parse_args()
    table = run(opts.bin)
    dest = BASE/'docs/experiments/s2_s4/reduction.csv'
    if opts.save:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(table)
    else:
        require(dest.read_text() == table, 'reduction results changed')
