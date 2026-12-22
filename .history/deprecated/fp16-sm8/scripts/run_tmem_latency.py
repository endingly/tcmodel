"""复跑方案 D 延迟矩阵，检查基线、逐批约束和无竞争链的周期数。"""

import argparse
import csv
import io
import subprocess
import sys
from pathlib import Path


DATA = Path(__file__).resolve().parents[4] / "docs/experiments/tmem_bandwidth"
KEY = "n steps load traffic phase stall pressure side_delay".split()


def jobs():
    for r in range(2, 5):
        for w in range(2, 5):
            if r == w:
                yield "--latency", r, w
                yield "--latency-tight", r, w
            else:
                yield "--latency-test", r, w
            for limit in range(192, 64 * (max(r, w) + 1), 64):
                yield "--latency-test", r, w, limit


def generate(binary):
    for args in jobs():
        output = subprocess.check_output([binary, *map(str, args)], text=True)
        for row in csv.DictReader(io.StringIO(output)):
            # 对称配置中单独的零余量探针已包含在完整扫描内。
            if args[0] == "--latency" and row["profile"] == "1":
                continue
            yield row


def key(row):
    return tuple(row[k] for k in KEY)


def check(rows):
    with (DATA / "tmem_pair64.csv").open() as stream:
        base = {key(d): d for d in csv.DictReader(stream)
                if d["banks"] == "32" and d["warp_offset"] == "0" and d["fragment"] == "16"}
    groups = {}
    for raw in rows:
        d = {k: int(v) for k, v in raw.items() if k not in ("GFLOPs", "peer_per_part")}
        r, w, limit, profile = (d[k] for k in ("read_lat", "write_lat", "pending", "profile"))
        group = groups.setdefault((r, w, limit, profile), {})
        k = key(raw)
        if k in group or k not in base:
            raise ValueError(f"作业重复或缺少基线 {k}")
        group[k] = d
        if (r, w, profile) == (2, 2, 0) and any(raw[f] != v for f, v in base[k].items()):
            raise ValueError(f"两拍基线变化 {k}")
        lead = r - (profile == 1)
        fixed = d["traffic"] in (5, 6)
        if (d["lead"] != lead or d["slack"] != lead + 1 - r or d["c_age"] != r + 3
                or d["ticket_peak"] > d["tickets"] or d["c_rows"] > d["rows"]
                or d["d_credit"] > d["depth"] or d["d_rows"] > d["depth"]
                or d["issues"] != 2 * d["n"] * d["steps"]
                or d["both"] != (max(d["ack"], d["warp_ack"]) if fixed else 0)):
            raise ValueError(f"延迟、守恒或计时错误 {raw}")
        if d["n"] == 256 and d["load"] and not (d["pressure"] or d["traffic"] or d["stall"]):
            best = 32 + (146 + lead + w) * d["steps"]
            full_rate = profile in (0, 1, 7) or (profile == 5 and r == 2)
            enough = limit >= 64 * (max(r, w) + 1) and full_rate
            if enough and (d["ack"] != best or d["min_run"] != 128):
                raise ValueError(f"未达到空载满发 {raw}")
            if not enough and d["ack"] <= best:
                raise ValueError(f"空载满发边界不符 {raw}")
    if len(base) != 159 or len(rows) != 1147:
        raise ValueError(f"作业数异常 {len(base)}, {len(rows)}")
    for r in range(2, 5):
        for w in range(2, 5):
            cap = (max(r, w) + 1) * 64
            for profile in range(8):
                g = groups[r, w, cap, profile]
                if r == w and profile < 2:
                    if g.keys() != base.keys():
                        raise ValueError("完整扫描作业不匹配")
                    diff = [v["ack"] - int(base[k]["ack"]) for k, v in g.items()]
                    print(r, w, profile, "ack delta", min(diff), max(diff), file=sys.stderr)
                elif len(g) != (7 if not profile else 1):
                    raise ValueError("定向探针数异常")
            for limit in range(192, cap, 64):
                if len(groups[r, w, limit, 0]) != 7:
                    raise ValueError("信用反例数异常")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--run", type=Path, help="运行 tmem_service 并向标准输出写入 CSV")
    action.add_argument("--check", type=Path, default=DATA / "tmem_latency.csv")
    args = parser.parse_args()
    if args.run:
        results = list(generate(args.run))
        check(results)
        writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    else:
        with args.check.open() as source:
            check(list(csv.DictReader(source)))
