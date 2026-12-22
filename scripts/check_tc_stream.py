"""复跑逐 K16 前端对照。默认核对逐指令归档，--output 将新结果另存。"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
import subprocess

ARCHIVE = Path(__file__).resolve().parents[1] / "docs/experiments/tc_scheduler/stream.csv"
DEPTHS = (-1, 0, 1, 2, 3, 4, 8)


def cases():
    for m in (64, 128):
        for n in range(8, 257, 8):
            yield m, n, 8, "continuous", 0
    for m, n in [(64, 64), (64, 256), (128, 32), (128, 64), (128, 128), (128, 256)]:
        per = n // 2
        for mode, delay in [("overwrite", 0), ("write", 0), ("late", per),
                            ("late", per + 32), ("burst", per * 4), ("burst", per * 4 + 64),
                            ("hold", per * 3), ("hold", per * 6)]:
            yield m, n, 8, mode, delay
    for delay in (*range(92, 102), 112, 128, 183, 184, 185):
        yield 128, 256, 2, "late", delay
    for steps in (2, 3, 4, 21):
        for mode in ("continuous", "write"):
            yield 128, 256, steps, mode, 0


def run(binary, depth):
    jobs = list(cases())
    source = "".join(" ".join(map(str, c)) + "\n" for c in jobs)
    result = subprocess.run([binary, str(depth)], input=source, text=True,
                            stdout=subprocess.PIPE, check=True)
    reader = csv.DictReader(StringIO(result.stdout))
    rows = []
    for m, n, steps, mode, delay in jobs:
        for i in range(steps):
            row = next(reader)
            expect = list(map(str, (depth, m, n, steps, mode, delay, i)))
            if list(row.values())[:7] != expect or int(row["peak"]) > max(1, depth):
                raise ValueError(f"作业序列或窗口容量错误 {row}")
            if (mode == "write") != bool(int(row["mma_lost"])):
                raise ValueError(f"未产生预期的写竞争 {row}")
            rows.append(row)
    if next(reader, None):
        raise ValueError("多余的实验行")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("-j", type=int, default=4)
    parser.add_argument("--eight", action="store_true", help="对照八拍归档")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=args.j) as pool:
        runs = dict(zip(DEPTHS, pool.map(lambda d: run(args.binary.resolve(), d), DEPTHS)))
    for old, single in zip(runs[0], runs[1], strict=True):
        if list(old.values())[1:] != list(single.values())[1:]:
            raise ValueError(f"深度 1 与旧串行入口不一致 {old} {single}")
    out = StringIO()
    writer = csv.DictWriter(out, runs[0][0].keys(), lineterminator="\n")
    writer.writeheader()
    for depth in DEPTHS:
        writer.writerows(runs[depth])
    if args.output:
        args.output.write_text(out.getvalue(), encoding="utf-8")
    else:
        with ARCHIVE.open(encoding="utf-8") as source:
            for old, row in zip(csv.DictReader(source), csv.DictReader(StringIO(out.getvalue())),
                                strict=True):
                if not args.eight:
                    for field in ("first", "last"):
                        old[field] = str(int(old[field]) - 2)
                if old != row:
                    raise ValueError(f"逐步记录与归档有差异 {old} {row}")
    print(f"{len(list(cases()))} 组 × {len(DEPTHS)} 种配置，共 {sum(map(len, runs.values()))} 个 K16 步")
    for d in DEPTHS[2:]:
        delta = [int(r["ack"]) - int(ref["ack"]) for r, ref in zip(runs[d], runs[-1], strict=True)
                 if r["mode"] == "continuous" and r["steps"] == "8" and r["step"] == "7"]
        print(f"深度 {d} 连续供给与整链同拍 {delta.count(0)}/64，最大差值 {max(delta)} 拍")


if __name__ == "__main__":
    main()
