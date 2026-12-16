"""稠密 FP16 点积输入、独立 tcgen05 对照、误差与抵消统计。"""
from collections import defaultdict
import random
import struct
import subprocess

SEED = 20261213


def rank(x):
    # 有限值按数值排序。合并正负零后相邻 FP32 的距离为一。
    assert (x & 0x7fffffff) < 0x7f800000
    return -(x & 0x7fffffff) if x >> 31 else x


def fp(x):
    return struct.unpack('>f', struct.pack('>I', x))[0]


def metrics(values):
    ulps = sorted(v[0] for v in values)
    absolute = sorted(v[1] for v in values)
    n = len(values)
    return dict(samples=n, bit_matches=sum(v[2] for v in values),
                within_one=sum(u <= 1 for u in ulps),
                p99_ulp=ulps[(99*n-1)//100], max_ulp=ulps[-1],
                p99_abs=absolute[(99*n-1)//100], max_abs=absolute[-1],
                false_zero=sum(v[3] for v in values))


def sample_inputs(repetitions):
    rng = random.Random(SEED)
    data = defaultdict(list)
    for k in range(1, 65):
        for _ in range(repetitions):
            def sample(low, high):
                return [rng.randrange(low, high) | (rng.getrandbits(1) << 15) for _ in range(k)]
            # 窄范围与全有限编码都按位型采样。C=0 隔离点积误差。
            data['bounded'].append((sample(12 << 10, 18 << 10), sample(12 << 10, 18 << 10), 0))
            data['finite'].append((sample(0, 0x7c00), sample(0, 0x7c00), 0))
            if k >= 3:
                # 相邻大项先严格抵消，观察预对齐时小项是否被抹去。
                x = rng.randrange(24 << 10, 31 << 10)
                y = rng.randrange(24 << 10, 31 << 10)
                tiny = rng.randrange(1, 16 << 10)
                data['pair_cancel'].append(([x, x ^ 0x8000, tiny] + [0]*(k-3),
                                            [y, y, 0x3c00] + [0]*(k-3), 0))
    # 同一批乘积，只交换第二与第三项，覆盖先加小项再相消的树序。
    data['split_cancel'] = [([a[0], a[2], a[1], *a[3:]], [b[0], b[2], b[1], *b[3:]], c)
                            for a, b, c in data['pair_cancel']]
    return data


NAMES = ('exact', 'fixed40', 'shared40',
         *(f'raw{w}_{r}' for w in (25, 27, 30) for r in ('rtz', 'rne')))
WIDTH_NAMES = ('exact', *(f'raw27_{w}' for w in range(32, 41)))
DEFERRED_NAMES = ('exact', 'raw27_36', 'fixed32', 'deferred36')
SOURCE = 'https://github.com/sf-tensor/tcgen05/blob/master/tcgen05_model/'
NAN, INF = 0x7fffffff, 0x7f800000


def decode(x, frac, bias):
    """返回有符号整数、未规格化指数。用 None 标记特殊值的指数。"""
    sign = -1 if x & ((2*bias + 2) << frac) else 1
    exponent = (x >> frac) & (2*bias + 1)
    mantissa = x & ((1 << frac) - 1)
    if exponent == 2*bias + 1:
        return (0 if mantissa else sign), None
    return sign * (mantissa + ((exponent != 0) << frac)), max(1, exponent) - bias


def shift(value, distance):
    return value << distance if distance >= 0 else value >> -distance


def tcgen(a, b, c):
    """按 sf-tensor/tcgen05 MODEL.md §2–4 独立实现。非 K16 的全长窗口仅用于外推。"""
    terms, infinities = [], set()
    for x, y in zip(a, b, strict=True):
        mx, ex = decode(x, 10, 15)
        my, ey = decode(y, 10, 15)
        if ex is None or ey is None:
            if not mx or not my:
                return NAN
            infinities.add(mx * my < 0)
        elif mx and my:
            terms.append((mx * my, ex + ey, 20))
    mc, ec = decode(c, 23, 127)
    if ec is None:
        if not mc:
            return NAN
        infinities.add(mc < 0)
    elif mc:
        terms.append((mc, ec, 23))
    if infinities:
        return NAN if len(infinities) == 2 else INF | (int(True in infinities) << 31)
    if not terms:
        return 0
    q = max(e for _, e, _ in terms) - 25
    units = sum((-1 if m < 0 else 1) * shift(abs(m), e - f - q) for m, e, f in terms)
    if not units:
        return 0
    sign = (units < 0) << 31
    top = abs(units).bit_length() - 1 + q
    if top < -126:
        return sign | shift(abs(units), q + 149)
    if top > 127:
        return sign | INF
    return sign | ((top+127) << 23) | (shift(abs(units), q+23-top) & 0x7fffff)


def frozen():
    # validation.py 的 FP16 K16 冻结结果，输入按其随机种子重建。
    rng = random.Random(103)
    for word in (0x7fffffff, 0x49776bba):
        a, b = ([rng.getrandbits(16) for _ in range(16)] for _ in range(2))
        c = rng.getrandbits(32)
        if c & INF == INF:
            c &= 0x807fffff
        yield a, b, c, word


def evaluate(driver, inputs, operation='windows'):
    names = {'widths': WIDTH_NAMES, 'deferred': DEFERRED_NAMES}.get(operation, NAMES)
    lines = [f'{operation} 8 {len(a)} {c:x} ' + ' '.join(f'{v:x}' for v in a+b)
             for a, b, c in inputs]
    p = subprocess.run([driver], input='\n'.join(lines)+'\n', text=True,
                       capture_output=True, check=True, timeout=300)
    result = [dict(zip(names, (int(v, 16) for v in row.split()), strict=True))
              for row in p.stdout.splitlines()]
    for out, values in zip(result, inputs, strict=True):
        out['tcgen'] = tcgen(*values)
    return result


def directed(driver):
    one, neg = 0x3c00, 0xbc00
    cases = list(frozen())
    for a, b, c, target in [
        ([0x7c00], [0], 0, NAN), ([0x7e00], [one], 0, NAN),
        ([0xfc00], [one], INF, NAN), ([one], [one], 0x7fc12345, NAN),
        ([0x7c00], [neg], 0, 0xff800000), ([0x8000]*16, [one]*16, 0x80000000, 0),
        ([0], [one], 1, 1), ([1], [1], 0, 0x27800000),
        ([one, neg, 0x800], [one, one, 0x800], 0, 0),
        ([one, 0x800], [one, 0x800], 0xbf800000, 0),
        ([one, neg]+[0]*6+[0x800], [one, one]+[0]*6+[0x800], 0, 0),
        # 1.5² 与 -1.5² 的实际首位都在 2^1，原始指数和为 0。
        ([0x3e00, 0xbe00, 0x800], [0x3e00, 0x3e00, 0xc00], 0, 0x33000000),
        ([one, 0xc00], [one, 0xc00], 0x33000000, 0x3f800000),
        ([0x7bff, 0xfbff, 1], [0x7bff, 0x7bff, one], 0, 0),
    ]:
        cases.append((a + [0]*(16-len(a)), b + [0]*(16-len(b)), c, target))
    rows = evaluate(driver, [case[:3] for case in cases])
    for case, row in zip(cases, rows):
        assert row['tcgen'] == case[3], (case, row)
    assert rows[-6]['raw25_rtz'] == 0 and rows[-6]['shared40'] == 0x32800000
    assert rows[-4]['raw25_rtz'] == 0x32800000
    assert rows[-2]['raw25_rtz'] == 0x3f800001
    return [dict(a=a, b=b, c=c, **row) for (a, b, c, _), row in zip(cases, rows)]


def chain(driver, inputs, full, operation='windows'):
    """每种策略各自以 FP32 输出回馈，误差统一相对整条点积只舍入一次的结果。"""
    state = [dict.fromkeys(full[0], c) for _, _, c in inputs]
    for start in range(0, len(inputs[0][0]), 16):
        batch, owners = [], []
        for i, ((a, b, _), prev) in enumerate(zip(inputs, state)):
            for word in sorted(set(prev.values())):
                batch.append((a[start:start+16], b[start:start+16], word))
                owners.append((i, [key for key in prev if prev[key] == word]))
        for result, (i, keys) in zip(evaluate(driver, batch, operation), owners):
            for key in keys:
                state[i][key] = result[key]
    for out, ref in zip(state, full):
        out['step_exact'] = out['exact']
        out['exact'] = ref['exact']
    return state


def compare(driver, repetitions, operation='windows'):
    data = sample_inputs(repetitions)
    finite = evaluate(driver, data['finite'], operation)
    data['cancel_c'] = [(a, b, row['exact'] ^ 0x80000000)
                        for (a, b, _), row in zip(data['finite'], finite)]
    rng = random.Random(SEED + 1)
    for _ in range(repetitions * 32):
        def vector(low, high):
            return [rng.randrange(low, high) | (rng.getrandbits(1) << 15) for _ in range(16)]
        for label, lo, hi in [('bounded16', 12 << 10, 18 << 10), ('finite16', 0, 0x7c00)]:
            data[label].append((vector(lo, hi), vector(lo, hi), 0))
        c = rng.randrange(INF) | (rng.getrandbits(1) << 31)
        data['random_c16'].append((vector(0, 0x7c00), vector(0, 0x7c00), c))
        x, y = rng.randrange(24 << 10, 31 << 10), rng.randrange(24 << 10, 31 << 10)
        tiny = rng.randrange(1, 16 << 10)
        data['cross16'].append(([x, tiny] + [0]*6 + [x ^ 0x8000] + [0]*7,
                                [y, 0x3c00] + [0]*6 + [y] + [0]*7, 0))
    totals, per_k, worst = [], [], []

    def summarize(label, inputs, rows):
        for key in rows[0]:
            if key == 'exact':
                continue
            info = dict(dataset=label, mode=key)
            groups, examples = defaultdict(list), []
            for (a, b, c), out in zip(inputs, rows):
                actual, exact, ref = out[key], out['exact'], out['tcgen']
                distance = abs(rank(actual) - rank(exact))
                groups[len(a)].append((distance, abs(fp(actual) - fp(exact)), actual == exact,
                                       rank(exact) != 0 and rank(actual) == 0,
                                       actual == ref, abs(rank(actual) - rank(ref))))
                if not examples or distance > examples[0]['ulp']:
                    examples = [dict(**info, a=a, b=b, c=c, exact=exact, tcgen=ref,
                                     actual=actual, ulp=distance)]

            def stats(values):
                gap = sorted(v[5] for v in values)
                return dict(**metrics(values), tcgen_matches=sum(v[4] for v in values),
                            tcgen_within_one=sum(u <= 1 for u in gap),
                            tcgen_p99_ulp=gap[(99*len(gap)-1)//100], tcgen_max_ulp=gap[-1])

            totals.append(dict(**info, **stats([v for g in groups.values() for v in g])))
            per_k.extend(dict(**info, k=k, **stats(g)) for k, g in groups.items())
            worst.extend(examples)

    for label, inputs in data.items():
        rows = finite if label == 'finite' else evaluate(driver, inputs, operation)
        summarize(label, inputs, rows)
        if label in ('bounded', 'finite', 'cancel_c'):
            for k in (32, 48, 64):
                subset, full = zip(*[(v, r) for v, r in zip(inputs, rows) if len(v[0]) == k])
                summarize(f'{label}_chain{k}', subset, chain(driver, subset, full, operation))
    return totals, per_k, worst
