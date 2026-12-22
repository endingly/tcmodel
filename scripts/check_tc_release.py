"""八拍、十拍立即回收和十拍延后回收的 SMEM 突发相位对照。"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

from check_tc_supply import ARCHIVE, build, run


def cases():
    for n in (128, 192, 256):
        phases = range(150, 171) if n == 256 else range(n // 2 + 25, n // 2 + 32)
        for beats in ((8, 128) if n == 256 else (8,)):
            for phase in phases:
                for op in ("idle", "write"):
                    yield 128, n, 8, beats, 1, phase, op, phase


def compare(eight, early, ten, jobs):
    inputs = list(cases())
    configs = [(eight, 3), (early, 1), (ten, 1)]
    tables = [{} for _ in configs]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        calls = [(i, pool.submit(run, binary, "window", group, age))
                 for i, (binary, age) in enumerate(configs)
                 for group in (inputs[j::jobs] for j in range(jobs)) if group]
        for i, task in calls:
            tables[i].update(task.result())
    for case in inputs:
        old, failed, current = (table[case] for table in tables)
        expected = old.copy()
        for k in ("first", "last_first", "last"):
            expected[k] = str(int(old[k]) - 2)
        if current != expected:
            raise ValueError(f"延后回收改变了供数或退休 {case} {expected} {current}")
        record = {k: old[k] for k in ("n", "beats", "sm_start", "op")}
        for name, row in zip(("eight", "early", "ten"), (old, failed, current)):
            for k in ("first", "backlog", "ack", "sm_end", "tm_end"):
                record[f"{name}_{k}"] = row[k]
        yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eight", type=Path, help="八拍 tc_stream_study")
    parser.add_argument("ten", type=Path, help="十拍 tc_stream_study")
    parser.add_argument("-j", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        early = build(Path(tmp), args.j, eight=False, early=True)
        rows = list(compare(args.eight.resolve(), early, args.ten.resolve(), args.j))
    if args.output:
        with args.output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with ARCHIVE.with_name("release.csv").open() as f:
            if rows != list(csv.DictReader(f)):
                raise ValueError("相位反例与归档不符")
    diff = [int(r["early_ack"]) - int(r["eight_ack"]) for r in rows]
    print(f"{len(rows)} 组。立即回收最慢增加 {max(diff)} 拍，延后回收全部通过")


if __name__ == "__main__":
    main()
