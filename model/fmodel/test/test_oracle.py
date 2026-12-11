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
