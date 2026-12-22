"""通过公开 Fp16Sm 回放三拍 2R1W 原始实验，核对周期、压力和资源峰值。"""
import argparse
import csv
import subprocess
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "docs/experiments/tmem_bandwidth/tmem_chain.csv"
INPUT = "n steps load traffic phase stall pressure side_delay late_word".split()
OUTPUT = "first last ack first_last first_ack next_fire sm_words b_peak d_rows both".split()


def replay(binary, eight=False):
    with DATA.open(encoding="utf-8") as source:
        jobs = [r for r in csv.DictReader(source) if (r["chain"], r["ports"]) == ("3", "1")]
    if len(jobs) != 176:
        raise ValueError("归档作业数量错误")
    text = "".join(" ".join(row[k] for k in INPUT) + "\n" for row in jobs)
    result = subprocess.run([binary, "--replay"], input=text, text=True, stdout=subprocess.PIPE,
                            check=True)
    actual = list(csv.DictReader(result.stdout.splitlines()))
    if len(actual) != len(jobs):
        raise ValueError("回放行数错误")
    for index, (job, row) in enumerate(zip(jobs, actual, strict=True), 1):
        expected = dict(job, m="128", k=str(16 * int(job["steps"])))
        if not eight:
            for key in ("first", "last", "first_last", "next_fire"):
                if int(expected[key]):
                    expected[key] = str(int(expected[key]) - 2)
        for key in ["m", "n", "k", *OUTPUT]:
            if row[key] != expected[key]:
                raise ValueError(f"作业 {index} 的 {key} 预期 {expected[key]}，实际 {row[key]}")
    print(f"{len(jobs)} 个作业与基准一致，每个作业核对形状和 {len(OUTPUT)} 项指标")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="sm_study 可执行文件")
    parser.add_argument("--eight", action="store_true", help="对照八拍归档")
    args = parser.parse_args()
    replay(args.binary.resolve(), args.eight)
