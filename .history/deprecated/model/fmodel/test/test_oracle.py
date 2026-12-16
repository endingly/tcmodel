"""用 Python Fraction 独立验证精确点积、结构归约和 FP32 舍入。"""

from fractions import Fraction
import random
import subprocess
import sys


NAN = 0x7FC00000


def decode(bits, width):
    """将位编码解码为精确有理数，特殊值以字符串表示。"""
    fraction_width, bias = (10, 15) if width == 16 else (23, 127)
    exponent_width = width - fraction_width - 1
    exponent = (bits >> fraction_width) & ((1 << exponent_width) - 1)
    fraction = bits & ((1 << fraction_width) - 1)
    negative = bool(bits >> (width - 1))
    if exponent == (1 << exponent_width) - 1:
        return "nan" if fraction else ("-inf" if negative else "inf")
    significand = fraction + ((1 << fraction_width) if exponent else 0)
    power = (exponent - bias if exponent else 1 - bias) - fraction_width
    value = Fraction(significand << power) if power >= 0 else Fraction(significand, 1 << -power)
    return -value if negative else value


def rounded_integer(numerator, denominator):
    """将非负有理数按最近偶数规则舍入为整数。"""
    quotient, remainder = divmod(numerator, denominator)
    twice = 2 * remainder
    return quotient + (twice > denominator or (twice == denominator and quotient % 2 == 1))


def round32(value, negative_zero=False):
    """通过独立的整数除法将有理数一次舍入为 FP32 编码。"""
    if isinstance(value, str):
        return {"nan": NAN, "inf": 0x7F800000, "-inf": 0xFF800000}[value]
    sign = 0x80000000 if value < 0 or (value == 0 and negative_zero) else 0
    if not value:
        return sign
    numerator, denominator = abs(value).as_integer_ratio()
    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        exponent -= numerator < (denominator << exponent)
    else:
        exponent -= (numerator << -exponent) < denominator
    if exponent < -126:
        return sign | rounded_integer(numerator << 149, denominator)
    shift = 23 - exponent
    significand = rounded_integer(numerator << max(shift, 0), denominator << max(-shift, 0))
    if significand == 1 << 24:
        significand >>= 1
        exponent += 1
    if exponent > 127:
        return sign | 0x7F800000
    return sign | ((exponent + 127) << 23) | (significand - (1 << 23))


def exact_sum(values, negative_zeros):
    """合并完整精确项，显式规定 NaN、无穷以及负零行为。"""
    if "nan" in values or ("inf" in values and "-inf" in values):
        return NAN
    if "inf" in values:
        return 0x7F800000
    if "-inf" in values:
        return 0xFF800000
    return round32(sum(values, Fraction()), all(v == 0 for v in values) and all(negative_zeros))


def product16(a, b):
    """返回两个 FP16 的精确乘积以及零值符号，不经过宿主浮点运算。"""
    left, right = decode(a, 16), decode(b, 16)
    sign = bool((a ^ b) & 0x8000)
    if left == "nan" or right == "nan":
        return "nan", False
    if isinstance(left, str) or isinstance(right, str):
        if left == 0 or right == 0:
            return "nan", False
        return "-inf" if sign else "inf", False
    return left * right, sign


def add32(a, b):
    """独立计算一次 FP32 加法，包括负零和特殊值。"""
    return exact_sum([decode(a, 32), decode(b, 32)], [bool(a >> 31), bool(b >> 31)])


def reference_dot(a, b, c):
    """用完整有理数和全局平衡树分别生成两条路径的期望结果。"""
    products = [product16(left, right) for left, right in zip(a, b)]
    exact = exact_sum([value for value, _ in products] + [decode(c, 32)],
                      [sign for _, sign in products] + [bool(c >> 31)])
    tree = [round32(value, sign) for value, sign in products]
    tree += [None] * ((1 << (len(tree) - 1).bit_length()) - len(tree))
    while len(tree) > 1:
        next_level = []
        for index in range(0, len(tree), 2):
            left, right = tree[index:index + 2]
            next_level.append(right if left is None else left if right is None else add32(left, right))
        tree = next_level
    return exact, add32(tree[0], c)


def policy_dot(a, b, c, mode, guard, window=27, rne=False):
    """用 2^-48 的整数格点模拟每个边界，最后独立用 Fraction 加入 C。"""
    terms = [product16(x, y) for x, y in zip(a, b)]
    if any(isinstance(v, str) for v, _ in terms) or isinstance(decode(c, 32), str):
        return reference_dot(a, b, c)[0]
    values = [int(v * (1 << 48)) for v, _ in terms]
    precision = 24 + guard

    def quantize(value, bits):
        unit = 1 << max(bits - precision, 0)
        magnitude = rounded_integer(abs(value), unit) * unit
        return -magnitude if value < 0 else magnitude

    def tree(items):
        while len(items) > 1:
            pairs = [sum(items[i:i+2]) for i in range(0, len(items), 2)]
            items = [quantize(v, abs(v).bit_length()) for v in pairs]
        return items[0]

    negative_zero = c == 0x80000000 and all(v == 0 and sign for v, sign in terms)
    if mode == 'deferred':
        total = sum(values)
        root = quantize(total, abs(total).bit_length())
        return round32(Fraction(root, 1 << 48) + decode(c, 32), negative_zero)

    partials = []
    for start in range(0, len(values), 8):
        group = values[start:start+8]
        if mode == 'fixed':
            total = sum(group)
            partials.append(quantize(total, abs(total).bit_length()))
        elif mode == 'raw':
            def exponent(h):
                return max(1, (h >> 10) & 31) - 15
            top = max((exponent(a[start+i]) + exponent(b[start+i])
                       for i, v in enumerate(group) if v), default=-28)
            unit = 1 << max(0, top + 48 - window)
            def align(v):
                units = rounded_integer(abs(v), unit) if rne else abs(v) // unit
                return (-units if v < 0 else units) * unit
            total = sum(map(align, group))
            partials.append(quantize(total, abs(total).bit_length()))
        elif mode == 'shared':
            largest = max(abs(v).bit_length() for v in group)
            total = sum(quantize(v, largest) for v in group)
            partials.append(quantize(total, abs(total).bit_length()))
        else:
            partials.append(tree(group))
    return round32(Fraction(tree(partials), 1 << 48) + decode(c, 32), negative_zero)


def fixed_bits(value, guard):
    """将固定格点上的有符号整数直接编码成扩展浮点格式。"""
    if value == 0:
        return 0
    exponent = abs(value).bit_length() - 1
    fraction = 23 + guard
    sig = rounded_integer(abs(value) << fraction, 1 << exponent)
    # 尾数舍入溢出时，整数加法将最高位的进位直接传给指数。
    return ((value < 0) << (fraction + 8)) + ((exponent - 48 + 126) << fraction) + sig


def main(driver):
    """批量驱动 C++ 模型，核验全部 K 长度和三种 DP 分组。"""
    rng = random.Random(0xF016)
    cases = [
        ([0x6C00, 0x3C00, 0xEC00, 0x3C00], [0x6C00, 0x3C00, 0x6C00, 0x3C00], 0),
        ([0x8000] * 5, [0x3C00] * 5, 0x80000000),
        ([1] * 64, [1] * 64, 1),
        ([0x7BFF] * 64, [0x7BFF] * 64, 0x7F7FFFFF),
        ([0xFBFF] * 64, [0x7BFF] * 64, 0xFF7FFFFF),
        ([0x7C00], [0], 0),
        ([0x7C00, 0xFC00], [0x3C00, 0x3C00], 0),
        ([0x7C01], [0x3C00], 0),
    ]
    c_values = [0, 0x80000000, 1, 0x3F800000, 0x7F7FFFFF, 0xFF7FFFFF]
    for length in range(1, 65):
        for index in range(7):
            a = [rng.getrandbits(16) for _ in range(length)]
            b = [rng.getrandbits(16) for _ in range(length)]
            c = c_values[index] if index < len(c_values) else rng.getrandbits(32)
            cases.append((a, b, c))
    lines, expected = [], []
    directed = [
        ([0x8000] * 17, [0x3c00] * 17, 0x80000000),
        ([0x7bff] * 8, [0xfbff] * 8, 0),
        ([0x7bff, 0xfbff, 1], [0x7bff, 0x7bff, 1], 0),
        ([0x7bff, 1, 0xfbff], [0x7bff, 1, 0x7bff], 0),
        ([0x3c00, 1, 1], [0x3c00, 0x3c00, 1], 0xbf800000),
        ([0x3c00, 0x3c00, 1], [0x3c00, 1, 0x3c00], 1),
    ]
    # 不同原始指数下的半单位、奇偶中点和正负抵消。零乘积不得决定窗口。
    for shift in range(59):
        for sign in (0, 0x8000):
            x = (1 + min(29, shift)) << 10
            y = (1 + max(0, shift-29)) << 10
            directed.append(([x, x ^ 0x8000, sign | 0x600, 0x7bff],
                             [y, y, 0x400, 0], 0))
    for k in range(1, 65):
        for _ in range(4):
            def finite():
                return rng.randrange(0x7c00) | (rng.getrandbits(1) << 15)
            directed.append(([finite() for _ in range(k)], [finite() for _ in range(k)],
                             rng.choice([0, 1, 0x80000000, 0x3f800000, rng.getrandbits(32)])))
    # 组间 1 + (1 或 3) × 2^(-24-g) 正好处于舍入中点，C 消去高位。
    for g in range(9):
        for sign in (0, 0x8000):
            for odd in (1, 3):
                directed.append(([0x3c00 | sign] + [0]*7 + [odd | sign],
                                 [0x3c00] + [0]*7 + [(15-g) << 10],
                                 0x3f800000 if sign else 0xbf800000))
    for a, b, c in cases + directed:
        operands = " ".join(f"{bits:x}" for bits in a + b)
        lines.append(f"policies 8 {len(a)} {c:x} {operands}")
        expected.append((reference_dot(a, b, c)[0], *(policy_dot(a, b, c, mode, g)
                        for mode in ("tree", "shared", "fixed") for g in (0, 8, 16))))
        lines.append(f"widths 8 {len(a)} {c:x} {operands}")
        expected.append((reference_dot(a, b, c)[0], *(policy_dot(a, b, c, 'raw', g)
                         for g in range(9))))
        lines.append(f"windows 8 {len(a)} {c:x} {operands}")
        expected.append((reference_dot(a, b, c)[0], policy_dot(a, b, c, 'fixed', 8),
                         policy_dot(a, b, c, 'shared', 8),
                         *(policy_dot(a, b, c, 'raw', 8, w, rne)
                           for w in (25, 27, 30) for rne in (False, True))))
    # 组间完整抵消、剩余最小非零值、跨组异号无穷以及所有乘积符号组合。
    cancellation = ([0x7bff, 1] + [0]*6 + [0xfbff], [0x7bff, 1] + [0]*6 + [0x7bff], 0)
    infinities = ([0x7c00] + [0]*7 + [0xfc00], [0x3c00]*9, 0)
    signs = [([0x3c00 | (((mask >> i) & 1) << 15) for i in range(8)],
              [0x3c00]*8, 0) for mask in range(256)]
    for a, b, c in cases + directed + signs + [cancellation, infinities]:
        operands = " ".join(f"{bits:x}" for bits in a + b)
        lines.append(f"deferred 8 {len(a)} {c:x} {operands}")
        expected.append((reference_dot(a, b, c)[0], policy_dot(a, b, c, 'raw', 4),
                         policy_dot(a, b, c, 'fixed', 0), policy_dot(a, b, c, 'deferred', 4)))
    wide_rng = random.Random(87)
    for width, guard in [(84, 0), (87, 4)]:
        limit = 1 << (width - 1)
        values = [-limit, limit-1, 0, 1, -1, 1 << 64, -(1 << 64)]
        values += [wide_rng.randrange(-limit, limit) for _ in range(256)]
        for top in range(24+guard, width-1):
            half = 1 << (top-24-guard)
            for sign in (-1, 1):
                values += [sign*((1 << top) + d*half) for d in (1, 3)]
                values += [sign*((1 << (top+1)) - half)]
        for value in values:
            bits = value % (1 << width)
            lines.append(f"normalize_fixed {width} {guard} {bits >> 64:x} {bits & ((1 << 64)-1):x}")
            expected.append((fixed_bits(value, guard),))
    for a, b, c in cases:
        result = reference_dot(a, b, c)
        for width in [4, 8, 16]:
            operands = " ".join(f"{bits:x}" for bits in a + b)
            lines.append(f"dot {width} {len(a)} {c:x} {operands}")
            expected.append(result)
    boundaries = [0, 1, 0x7FFFFF, 0x800000, 0x33800000, 0x3F800000, 0x3F800001,
                  0x4B800000, 0x4B800001, 0x7F7FFFFF, 0x7F800000, 0x7F800001,
                  0x7FC00000, 0x80000000, 0x80000001, 0xBF800000, 0xFF800000]
    additions = [(a, b) for a in boundaries for b in boundaries]
    additions += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(3000)]
    for a, b in additions:
        lines.append(f"add {a:x} {b:x}")
        expected.append((add32(a, b),))
    completed = subprocess.run([driver], input="\n".join(lines) + "\n", text=True,
                               capture_output=True, check=True)
    outputs = completed.stdout.splitlines()
    assert len(outputs) == len(expected), (len(outputs), len(expected), completed.stderr)
    for index, (line, wanted) in enumerate(zip(outputs, expected)):
        actual = tuple(int(value, 16) for value in line.split())
        assert actual == wanted, f"{lines[index]}: actual={actual}, expected={wanted}"
    print(f"独立 Fraction 对照通过：{len(cases) * 3} 次点积、{len(additions)} 次加法")


if __name__ == "__main__":
    main(sys.argv[1])
