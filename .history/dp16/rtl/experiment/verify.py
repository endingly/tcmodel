"""Simulate the exact netlists used for STA, with cell functions from Liberty."""

import argparse
import csv
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from study import LANE, check_inputs


def simulate(work, lib, top, bench, args=()):
    work.mkdir(exist_ok=True)
    netlist = f"{top}.v" if top in ("dp8", "dp16") else ""
    # Flatten and split vector aliases for Verilator. Do not re-map the logic.
    script = work / "sim.ys"
    script.write_text(f'''read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch "{lib}"
read_verilog "{LANE}" {netlist}
hierarchy -check -top {top}
proc
flatten
opt_clean
splitnets
opt_clean
check -assert
write_verilog -noattr flat.v
''')
    with (work / "compile.log").open("w") as log:
        for cmd in (
            ["yosys", "-s", script],
            [
                "verilator",
                "--cc",
                "--exe",
                "--build",
                "-j",
                "4",
                "--top-module",
                top,
                "flat.v",
                Path(__file__).resolve().with_name(bench),
            ],
        ):
            subprocess.run(cmd, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = subprocess.check_output([f"obj_dir/V{top}", *args], cwd=work, text=True)
    (work / "verify.log").write_text(result)
    print(work.name, result.strip(), flush=True)
    return result.strip()


def check(work, lib, digest, bench):
    if bench not in ("check.cpp", "check_o.cpp"):
        raise ValueError(bench)
    if hashlib.sha256((work / "dp8.v").read_bytes()).hexdigest() != digest:
        raise ValueError(f"{work} differs from the measured design")
    return work.name, digest, simulate(work, lib, "dp8", bench)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("liberty", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--cases", nargs="+")
    args = p.parse_args()
    lib, root = args.liberty.resolve(), args.out.resolve()
    check_inputs(lib)
    with (root / "summary.csv").open() as f:
        hashes = {
            row["case"]: (row["sha256"], row.get("bench", "check.cpp")) for row in csv.DictReader(f)
        }
    simulate(root / "lane", lib, "lane", "check_lane.cpp")
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda n: check(root / n, lib, *hashes[n]), args.cases or hashes))
    with (root / "verification.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "sha256", "result"])
        w.writerows(rows)
