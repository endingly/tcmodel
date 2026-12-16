"""Simulate every measured DP16 netlist, checking the file digest before compilation."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path
sys.path.insert(1, str(Path(__file__).resolve().parents[4] / "rtl/experiment"))

from concurrent.futures import ThreadPoolExecutor

from study import check_inputs
from verify import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("liberty", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    lib, root = args.liberty.resolve(), args.out.resolve()
    check_inputs(lib)
    entries = {}
    with (root / "summary.csv").open() as f:
        for row in csv.DictReader(f):
            entry = row["sha256"], row["latency"]
            assert entries.setdefault(row["case"], entry) == entry

    def check(name):
        work = root / name
        digest, delay = entries[name]
        if hashlib.sha256((work / "dp16.v").read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} netlist changed")
        result = simulate(work, lib, "dp16", "check_dp16.cpp", (delay,))
        return name, digest, result

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(check, entries))
    with (root / "verification.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "sha256", "result"])
        writer.writerows(results)


if __name__ == "__main__":
    main()
