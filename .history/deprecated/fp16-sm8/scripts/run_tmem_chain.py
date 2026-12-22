"""复现三拍 TMEM 跨 K16 对照，核对全确认基准和列对依赖。"""

import argparse
import csv
import io
import subprocess
from pathlib import Path

DATA = Path(__file__).resolve().parents[4] / "docs/experiments/tmem_bandwidth"
MODES = {"drain": (1, 0), "b": (2, 0), "prefix": (3, 0), "2r1w": (3, 1), "1r1w": (3, 2)}
KEYS = "n steps load traffic phase stall pressure side_delay late_word".split()
SUMMARY = "tmem_chain.csv"
TRACE = "tmem_chain_trace.csv"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(binary):
    rows, trace = [], []
    for mode in MODES:
        output = subprocess.check_output([binary, "--chain", mode], text=True)
        rows.extend(csv.DictReader(io.StringIO(output)))
        if mode in ("drain", "b", "prefix"):
            log = subprocess.run([binary, "--chain-trace", mode], capture_output=True,
                                 check=True, text=True)
            trace.extend(dict(mode=mode, **r) for r in csv.DictReader(io.StringIO(log.stderr)))
    return rows, trace


def key(row):
    return tuple(int(row.get(k, 0)) for k in KEYS)


def check(rows, trace):
    base = {key(r): r for r in read(DATA / "tmem_latency.csv")
            if r["profile"] == "0" and r["read_lat"] == r["write_lat"] == "3"
            and r["pending"] == "256"}
    if len(base) != 159 or len(rows) != 176 * len(MODES):
        raise ValueError("负载数错误")
    groups = {}
    for mode, pair in MODES.items():
        group = {}
        groups[mode] = group
        for raw in rows:
            if (int(raw["chain"]), int(raw["ports"])) != pair:
                continue
            k = key(raw)
            if k in group:
                raise ValueError(f"重复作业 {mode} {k}")
            if mode == "drain" and k in base and any(raw[f] != v for f, v in base[k].items()):
                raise ValueError(f"全确认基线变化 {k}")
            r = {f: int(v) for f, v in raw.items() if f not in ("GFLOPs", "peer_per_part")}
            group[k] = r
            n, steps, load, traffic, phase, stall, pressure, delay, late = k
            if (r["issues"] != 2 * n * steps or r["sm_words"] != (128 + n) * steps * 8
                    or r["mma_access"] != 64 * n * (2 * steps + load - 1)
                    or r["d_credit"] > 13 or r["d_rows"] > 13 or r["b_peak"] > 12
                    or r["ticket_peak"] > 9 or r["c_rows"] > 3 or r["reorder"] >= 8
                    or bool(r["over2"]) != (r["d_rows"] > 2)
                    or bool(r["over4"]) != (r["d_rows"] > 4)):
                raise ValueError(f"资源或流量异常 {mode} {k}")
            if late and (not r["reorder"] or (steps == 1 and r["ack"] != 103)):
                raise ValueError("遗漏确认空洞")
            if traffic in (5, 6, 8, 9):
                packets = 16 if traffic in (8, 9) else (n * steps + 15) // 16
                if (r["both"] != max(r["ack"], r["warp_ack"])
                        or r["warp_access"] != packets * 1024):
                    raise ValueError(f"独立搬运未完成 {mode} {k}")
            if n == 256 and not (traffic or pressure or stall):
                gap = {1: 24, 2: 18, 3: 0}[pair[0]]
                if (r["ack"] != 56 + 128 * steps + (steps - 1) * gap
                        or r["min_run"] != (128 if gap else 128 * steps)):
                    raise ValueError(f"未达到空载边界 {mode} {k}")
        if len(group) != 176 or not base.keys() <= group.keys():
            raise ValueError(f"缺少基准任务 {mode}")
        if group.keys() != groups["drain"].keys():
            raise ValueError(f"各模式缺少配对 {mode}")
        ref = groups["drain" if not pair[1] else "prefix"]
        for f in ("ack", "both"):
            delta = [group[k][f] - ref[k][f] for k in base if ref[k][f]]
            print(mode, f, "faster/same/slower", sum(x < 0 for x in delta),
                  delta.count(0), sum(x > 0 for x in delta), "delta", min(delta), max(delta))

    if len(trace) != 3 * 4 * 256:
        raise ValueError("逐列对记录数错误")
    for mode, gap in zip(("drain", "b", "prefix"), (24, 18, 0)):
        for p in range(4):
            pairs = [r for r in trace if r["mode"] == mode and int(r["part"]) == p]
            if len(pairs) != 256:
                raise ValueError("分区记录不完整")
            for i, r in enumerate(pairs):
                step, col = divmod(i, 128)
                t = 42 + i + step * gap
                actual = [int(r[k]) for k in ("step", "pair", "book", "sample", "fire", "commit", "ack")]
                if actual != [step, col, t - 3, t - 1, t, t + 14, t + 15]:
                    raise ValueError(f"列对时间线错误 {mode} {p} {i}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="tmem_service 二进制路径")
    parser.add_argument("--directory", type=Path, default=DATA, help="读取或生成两份 CSV 的目录")
    args = parser.parse_args()
    if args.run:
        summary, timeline = run(args.run)
        check(summary, timeline)
        args.directory.mkdir(parents=True, exist_ok=True)
        write(args.directory / SUMMARY, summary)
        write(args.directory / TRACE, timeline)
    else:
        check(read(args.directory / SUMMARY), read(args.directory / TRACE))
