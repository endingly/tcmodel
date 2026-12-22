"""核对隔离构建下的分区独立预约、全区同步预约及消费反馈延迟。"""
import argparse
import csv
import os
from pathlib import Path
import subprocess

from check_fp16_sm import DATA, INPUT, OUTPUT

EVIDENCE = DATA.parents[1] / "tc_scheduler"
MODES = {"base": {}, "lock": {"TC_LOCK": "1"}, "lag": {"TC_LAG": "1"}}
COUNTERS = ["partial", "different", "skew", "ack_groups"]


def run(binary, reuse, directory):
    with DATA.open(encoding="utf-8") as source:
        jobs = [row for row in csv.DictReader(source) if (row["chain"], row["ports"]) == ("3", "1")]
    if len(jobs) != 176:
        raise ValueError("需要 176 组基线")
    directory.mkdir(parents=True, exist_ok=True)
    text = "".join(" ".join(row[k] for k in INPUT) + "\n" for row in jobs)
    results = [dict(case=i, **{k: row[k] for k in INPUT}) for i, row in enumerate(jobs, 1)]
    for mode, flags in MODES.items():
        log = directory / (mode + ".log")
        table = directory / (mode + ".csv")
        if not reuse:
            env = {k: v for k, v in os.environ.items() if k not in ("TC_LOCK", "TC_LAG")}
            with table.open("w") as out, log.open("w") as err:
                subprocess.run([binary, "--replay"], input=text, text=True, env=env | flags,
                               check=True, stdout=out, stderr=err)
        with table.open() as stream:
            rows = list(csv.DictReader(stream))
        probes = [r[1:] for r in csv.reader(log.read_text().splitlines()) if r and r[0] == "PROBE"]
        for ref, row, values, record in zip(jobs, rows, probes, results, strict=True):
            if (row["m"], row["n"], row["k"]) != ("128", ref["n"], str(16 * int(ref["steps"]))):
                raise ValueError(f"{mode} 形状不匹配 {row}")
            if mode == "base" and any(row[k] != ref[k] for k in OUTPUT):
                raise ValueError(f"基线不匹配 {row}")
            for k in ("ack", "next_fire", "both"):
                record[f"{mode}_{k}"] = row[k]
            for k, v in zip(COUNTERS, values, strict=True):
                record[f"{mode}_{k}"] = v
    path = directory / "comparison.csv"
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for mode in ("lock", "lag"):
        for k in ("ack", "next_fire", "both"):
            delta = [int(r[f"{mode}_{k}"]) - int(r[f"base_{k}"]) for r in results
                     if int(r[f"base_{k}"])]
            print(mode, k, "faster/same/slower", sum(d < 0 for d in delta), delta.count(0),
                  sum(d > 0 for d in delta), "max delta", max(delta))
    with (EVIDENCE / "comparison.csv").open() as f:
        if list(csv.DictReader(f)) != [{k: str(v) for k, v in r.items()} for r in results]:
            raise ValueError("复现结果与调度审计归档有差异")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="已应用 probe.patch 的独立 sm_study")
    parser.add_argument("--directory", type=Path, default=Path("out/tc-scheduler"))
    parser.add_argument("--reuse", action="store_true", help="仅分析已有日志")
    args = parser.parse_args()
    run(args.binary.resolve(), args.reuse, args.directory)
