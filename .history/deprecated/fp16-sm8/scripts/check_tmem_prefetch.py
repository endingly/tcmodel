"""核对 tmem_service --prefetch 的同负载对照、跨步边界和搬运量。"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


DEFAULT = Path(__file__).resolve().parents[4] / "docs/experiments/tmem_bandwidth/tmem_prefetch.csv"
FIELDS = "width mma warp n steps load traffic phase stall slots depth pressure side_delay".split()
MODES = ("off", "gap", "packed", "guarded")


def read_groups(path):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for line, raw in enumerate(csv.DictReader(stream), 2):
            r = {k: int(v) for k, v in raw.items() if k not in ("GFLOPs", "peer_per_part")}
            key = tuple(r[k] for k in FIELDS)
            mode = r["prefetch"]
            steps, n = r["steps"], r["n"]
            fixed = r["traffic"] in (5, 6)
            if not (
                mode in range(4)
                and mode not in groups[key]
                and r["sm_words"] == (128 + n) * 8 * steps
                and r["issues"] * r["width"] == 128 * n * steps
                and r["c_age"] == (5 if steps > 1 or r["load"] else 0)
                and 0 <= r["early_words"] <= 8 * r["early_lines"] <= 1024 * (steps - 1)
                and (not r["early_lines"] or mode and r["first_early"] >= r["release_a"] > 0)
                and (mode == 3 or not r["guard_at"])
                and (mode >= 2 or not r["packed_beats"])
                and (steps == 1 or r["next_fire"] >= r["first_ack"] + 9)
                and r["both"] == (max(r["warp_ack"], r["ack"]) if fixed else 0)
            ):
                raise ValueError(f"第 {line} 行数据或代次错误 {key}")
            groups[key][mode] = r
    if not groups or any(len(g) != 4 for g in groups.values()):
        raise ValueError("缺少完整的四方案配对")
    return list(groups.values())


def report(groups):
    print("width mode metric faster equal slower min_delta max_delta")
    for width in (32, 64):
        jobs = [g for g in groups if g[0]["width"] == width]
        for mode in range(1, 4):
            for metric in ("first_ack", "ack", "both"):
                delta = [g[mode][metric] - g[0][metric] for g in jobs if g[0][metric]]
                print(width, MODES[mode], metric, sum(x < 0 for x in delta), delta.count(0),
                      sum(x > 0 for x in delta), min(delta), max(delta))
    for g in groups:
        if any(g[m]["both"] > g[0]["both"] for m in range(1, 4)):
            print("共同完成退化", {k: g[0][k] for k in FIELDS}, [g[m]["both"] for m in range(4)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT)
    report(read_groups(parser.parse_args().csv))
