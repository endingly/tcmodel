"""按作业和搬运宽度配对方案 D 与 16/8 分时的归档，核对物理访问和确认。"""

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4] / "docs/experiments/tmem_bandwidth"
FIELDS = "n steps load traffic phase stall slots depth pressure side_delay".split()


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        for raw in csv.DictReader(stream):
            yield {k: int(v) for k, v in raw.items() if k not in ("GFLOPs", "peer_per_part")}


def key(row):
    return tuple(row[k] for k in FIELDS)


def compare(name, old, new):
    if new.keys() != old.keys():
        raise ValueError(f"缺少配对 {name}")
    for field in ("ack", "warp_ack", "both"):
        delta = [new[k][field] - base[field] for k, base in old.items() if base[field]]
        print(name, field, sum(d < 0 for d in delta), delta.count(0), sum(d > 0 for d in delta),
              min(delta), max(delta))


def check(path):
    baseline = {key(r): r for r in rows(ROOT / "tmem_prefetch.csv")
                if r["width"] == 64 and r["prefetch"] == 3}
    aligned, extra = {}, {32: {}, 64: {}}
    for r in rows(path):
        n, steps, size, offset = (r[k] for k in ("n", "steps", "fragment", "warp_offset"))
        k = key(r)
        fixed = r["traffic"] in (5, 6)
        if (r["width"] != 64 or r["prefetch"] != 3 or r["c_age"] != 5 or
                r["issues"] * 64 != 128 * n * steps or
                r["both"] != (max(r["ack"], r["warp_ack"]) if fixed else 0)):
            raise ValueError(f"发射或完成时刻异常 {k}")
        if r["banks"] == 32:
            if r["mma_access"] * 2 != 128 * n * (steps * 2 - (1 - r["load"])):
                raise ValueError(f"MMA 物理访问异常 {k}")
            if fixed:
                # 所有分区重复请求同一范围。首尾落在不同物理行的半字不能跨笔配对。
                ops = 4 * ((n * steps + size - 1) // size)
                expected = ops * 32 * ((size + offset + 1) // 2)
                if r["warp_access"] != expected or 2 * expected - r["partial"] != ops * size * 32:
                    raise ValueError(f"warp 物理访问异常 {k}")
        if size == 16 and offset == 0:
            if r["banks"] != 32 or k in aligned:
                raise ValueError(f"对齐作业重复或配置错误 {k}")
            aligned[k] = r
        else:
            group = extra[r["banks"]]
            k = (*k, size, offset)
            if k in group:
                raise ValueError(f"附加作业重复 {k}")
            group[k] = r
    print("group metric faster equal slower min_delta max_delta")
    compare("aligned", baseline, aligned)
    for name, wide in (("odd", True), ("small", False)):
        def select(banks):
            return {k: v for k, v in extra[banks].items() if (k[-2] == 16) == wide}
        compare(name, select(64), select(32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "tmem_pair64.csv")
    check(parser.parse_args().csv)
