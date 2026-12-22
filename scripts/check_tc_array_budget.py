"""独立复算八拍 M128 的阵列数据位。结构输入取自 dp_dual_row.cpp 和 dp16.cpp。"""


def dadda():
    heights = [min(i + 1, 21 - i) for i in range(21)]
    full = half = 0
    for limit in (9, 6, 4, 3, 2):
        new = [0] * 22
        for i, old in enumerate(heights):
            while old + new[i] > limit:
                if old + new[i] > limit + 1:
                    old -= 3
                    full += 1
                else:
                    old -= 2
                    half += 1
                assert old >= 0
                new[i] += 1
                new[i + 1] += 1
            new[i] += old
        assert new[-1] == 0
        heights = new[:-1]
    assert heights == [1] + [2] * 20
    return full, half, sum(heights)


def tree():
    # 编号 0 为常零。相同表达式共享编号，其余表达式保守地当作不同位。
    ids = {}

    def wire(*key):
        return ids.setdefault(key, len(ids) + 1)

    def compress(a, b, c):
        sums, carry = [], [0]
        for bits in zip(a, b, c):
            x, y, z = sorted(bits)
            sums.append(z if x == y else x if y == z else wire("xor", x, y, z))
            carry.append(y if x == y or y == z else wire("majority", x, y, z))
        return sums, carry[:85]

    # 最大移位 58，22 位乘积到 bit79，取反后 bit80..84 同源。
    rows = [[wire(i, min(j, 80)) for j in range(85)] for i in range(16)]
    rows.append([wire("count", j) for j in range(5)] + [0] * 80)
    order = {1: [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11], 2: [1, 3, 4, 5, 7, 6, 0, 2]}
    for depth, target in enumerate((12, 8, 6, 4, 3, 2)):
        if depth in order:
            rows = [rows[i] for i in order[depth]]
        end = len(rows) // 3 * 3
        reduced = []
        for i in range(0, end, 3):
            reduced.extend(compress(*rows[i:i + 3]))
        rows = reduced + rows[end:]
        assert len(rows) == target
        if target == 6:
            assert [len(set(row) - {0}) for row in rows] == [81, 81, 83, 81, 81, 81]
            s3 = len({bit for row in rows for bit in row} - {0})
    return s3


def main():
    pipes, dots, k = 4 * 8, 4 * 2, 16
    products = pipes * dots * k
    full, half, bits = dadda()
    assert (full, half, bits) == (80, 10, 41)
    print(f"{products} multipliers, {products * full} FA, {products * half} HA")
    # 每条流水的位数。第二列仅合并常量和同源位。
    widths = {
        "S0": (6 * k * 16,) * 2,
        "S1": tuple(dots * k * (n + 4 + 4 + 1) for n in (42, bits)),
        "S2": (dots * (k * (37 + 2 + 1) + 4),) * 2,
        "S3": tuple(dots * (n + 4) for n in (6 * 85, tree())),
        "S4": (dots * (85 + 4 + 7),) * 2,
        "S5": (dots * 36,) * 2,
        "C": (dots * 32,) * 2,
        "add[0]": (dots * 32,) * 2,
        "add[1]": (dots * 32,) * 2,
    }
    totals = [pipes * sum(col) for col in zip(*widths.values())]
    assert totals == [612864, 603136]
    print("stage   SM fields (bit)  shared (bit)")
    for stage, (a, b) in widths.items():
        print(f"{stage:8}{a * pipes:12}{b * pipes:14}")
    print("KiB", *(n / 8192 for n in totals))


if __name__ == "__main__":
    main()
