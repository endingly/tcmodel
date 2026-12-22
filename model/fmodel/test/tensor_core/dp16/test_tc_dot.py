"""用有理数检查单条稠密指令。只交换原始编码，不调用 C++ 解码或舍入函数。"""

from fractions import Fraction
from functools import lru_cache
from itertools import product
from random import Random
import struct
import subprocess
import sys

# 测试协议对应 tc_idesc.hpp 的枚举顺序。
HALF, TENSOR, NARROW, INT, MX, MX4, NV4 = range(7)
F16, BF16, F32, TF32, E4M3, E5M2, E2M3, E3M2, E2M1, U8, S8, S32 = range(12)
NONE, UE4, UE8 = range(3)
LOW = range(E4M3, E2M1 + 1)
# 正有限值的最大编码、显式尾数位数和偏置。
SMALL = {E4M3: (126, 3, 7), E5M2: (123, 2, 15), E2M3: (31, 3, 1),
         E3M2: (31, 2, 3), E2M1: (7, 1, 1)}
K = (16, 8, 32, 32, 32, 64, 64)


@lru_cache(None)
def power(exp):
    return Fraction(2) ** exp


@lru_cache(None)
def value(t, raw):
    if t in SMALL:
        limit, bits, bias = SMALL[t]
        sign = 1 << limit.bit_length()
        exp, frac = divmod(raw % sign, 1 << bits)
        mantissa = Fraction(frac, 1 << bits) + int(exp != 0)
        return (-1 if raw & sign else 1) * mantissa * power(max(1, exp) - bias)
    if t in (S8, U8):
        return raw - 256 if t == S8 and raw >= 128 else raw
    if t == F16:
        return Fraction(struct.unpack(">e", raw.to_bytes(2, "big"))[0])
    if t == BF16:
        raw <<= 16
    return Fraction(struct.unpack(">f", raw.to_bytes(4, "big"))[0])


def encode(x, t):
    """在单调的正浮点位图上二分，比较到两邻点的距离，包括最大有限数的上邻点。"""
    inf = 0x7c00 if t == F16 else 0x7f800000
    sign = (0x8000 if t == F16 else 0x80000000) if x < 0 else 0
    x = abs(x)
    lo, hi = 0, inf
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if value(t, mid) <= x:
            lo = mid
        else:
            hi = mid
    upper = value(t, hi) if hi < inf else power(16 if t == F16 else 128)
    delta = x * 2 - value(t, lo) - upper
    return sign | (hi if delta > 0 or (not delta and lo % 2) else lo)


def expected(fmt, a, b, sa, sb, flags, shift, c):
    kind, at, bt, dt, st, groups = fmt
    if kind == INT:
        total = (0 if c < 0 else c - (1 << 32) if c >= 1 << 31 else c)
        total += sum(value(at, x) * value(bt, y) for x, y in zip(a, b))
        if flags & 4:
            total = max(-(1 << 31), min(total, (1 << 31) - 1))
        return total % (1 << 32), -1

    def scale(raw):
        return power(raw - 127) if st == UE8 else value(E4M3, raw)

    products = [value(at, x) * value(bt, y) for x, y in zip(a, b)]
    if groups:
        block = len(products) // groups
        dot = sum(sum(products[j*block:(j+1)*block]) * scale(sa[j]) * scale(sb[j])
                  for j in range(groups))
    else:
        dot = sum(products)
    if flags in (1, 2):
        dot = -dot
    addend = 0 if c < 0 else value(dt, c) * power(-max(0, shift))
    baseline = -1
    if at == bt == F16 and dt == F32 and shift <= 0:
        unit = power(abs(dot.numerator).bit_length() - dot.denominator.bit_length() - 27)
        baseline = encode(round(dot / unit) * unit + addend, F32)
    return encode(dot + addend, dt), baseline


def formats():
    yield TENSOR, TF32, TF32, F32, NONE, 0
    yield HALF, F16, F16, F16, NONE, 0
    for a, b in product((F16, BF16), repeat=2):
        yield HALF, a, b, F32, NONE, 0
    for a, b in product(LOW, repeat=2):
        for dst in (F16, F32):
            yield NARROW, a, b, dst, NONE, 0
        yield MX, a, b, F32, UE8, 1
    for a, b in product((S8, U8), repeat=2):
        yield INT, a, b, S32, NONE, 0
    yield MX4, E2M1, E2M1, F32, UE8, 2
    yield NV4, E2M1, E2M1, F32, UE8, 2
    for scale in (UE8, UE4):
        yield NV4, E2M1, E2M1, F32, scale, 4


def samples(rng, fmt):
    kind, at, bt, dt, st, groups = fmt

    def raw(t):
        if t in SMALL:
            limit = SMALL[t][0]
            return rng.randint(0, limit) | (rng.getrandbits(1) << limit.bit_length())
        if t in (S8, U8, S32):
            return rng.getrandbits(32 if t == S32 else 8)
        limit = {F16: 0x7c00, F32: 0x7f800000, TF32: 0x7f800000, BF16: 0x7f80}[t]
        bits = rng.randrange(limit) | (rng.getrandbits(1) << limit.bit_length())
        return bits & ~8191 if t == TF32 else bits

    for i in range(64):
        def scales():
            if st == UE8:
                return [rng.randrange(255) if i % 2 else rng.randint(120, 134) for _ in range(groups)]
            return [rng.randrange(127) for _ in range(groups)]

        flags = (i % 2) * 4 if kind == INT else i % 4
        shift = i % 16 if kind in (HALF, TENSOR) and i >= 32 else -1
        c = -1 if i % 3 == 0 else raw(dt)
        a, b = ([raw(t) for _ in range(K[kind])] for t in (at, bt))
        yield a, b, scales(), scales(), flags, shift, c


def main(executable):
    rng = Random(20261218)
    rows, answers = [], []
    configs = list(formats())
    for fmt in configs:
        for a, b, sa, sb, flags, shift, c in samples(rng, fmt):
            rows.append(" ".join(map(str, (*fmt, flags, shift, c, *a, *b, *sa, *sb))))
            answers.append(expected(fmt, a, b, sa, sb, flags, shift, c))
    result = subprocess.run([executable, "--vectors"], input="\n".join(rows) + "\n",
                            text=True, stdout=subprocess.PIPE, check=True)
    lines = result.stdout.splitlines()
    if len(lines) != len(answers):
        raise AssertionError((len(lines), len(answers)))
    for row, target, line in zip(rows, answers, lines):
        if tuple(map(int, line.split())) != target:
            raise AssertionError(f"expected {target}, got {line}, vector {row}")
    print(f"{len(configs)} formats, {len(rows)} finite vectors passed, seed 20261218")


if __name__ == "__main__":
    main(sys.argv[1])
