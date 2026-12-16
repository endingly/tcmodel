"""Sample worker issue counts at the normal retirement boundaries in a temporary driver."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_phase import DATA, workloads
from study_ab_issue import MODES as GROUPS, replay
from study_ab_reserved import MODES as FANOUT

OUT = DATA/"ab_issue"
OBSERVER = """
    for (unsigned i = 0; i < 8; ++i) {
      extra << ",worker_" << i;
      values << ',' << (y.worker_products[i]-x.worker_products[i])/16;
    }
"""


def build_probe(build, tmp):
    src = ROOT/"model/cmodel/examples"
    code = (src/"tcgen05_chain_head_study.cpp").read_text()
    marker = "    std::ostringstream extra, values;\n"
    if code.count(marker) != 1:
        raise RuntimeError("Review issue spread observation point")
    driver = tmp/"observer.cpp"
    driver.write_text(code.replace(marker, marker+OBSERVER))
    cache = dict(line.split("=", 1) for line in (build/"CMakeCache.txt").read_text().splitlines()
                 if "=" in line)
    systemc = Path(cache["SystemCLanguage_DIR:PATH"]).parents[2]
    exe = tmp/"observe"
    subprocess.run([cache["CMAKE_CXX_COMPILER:FILEPATH"], "-std=c++20", "-O3", "-DNDEBUG",
                    "-I", src, "-I", build/"include/cmodel/0", "-I", build/"include/fmodel/0",
                    "-isystem", systemc/"include", "-o", exe, driver,
                    build/"model/cmodel/libtcmodel_cmodel.a", build/"libtcmodel_fmodel.a",
                    systemc/"lib/libsystemc.a"], check=True)
    return exe


def run(exe, ref, mode):
    row = replay(exe, ref, mode)
    issued = [int(row[f"worker_{i}"]) for i in range(8)]
    assert sum(issued)*16 == int(row["products"])
    assert all(0 <= count <= 8*row["cycles"] for count in issued)
    result = {k: row[k] for k in ("group", "name", "mode", "m", "n", "spec", "cycles",
                                   "issue_gflops", "retire_gflops", "empty", "partial", "trace_sha256")}
    result.update({f"worker_{i}": count for i, count in enumerate(issued)})
    result.update({f"util_{i}_pct": round(100*count/(8*row["cycles"]), 5)
                   for i, count in enumerate(issued)})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    selected = {("control", "wide"), ("leaf", "single"), ("boundary", "b_same_13"),
                ("boundary", "b_fork_13"), ("boundary", "a_same_13"),
                ("boundary", "b_tree_13")}
    refs = [r for r in workloads() if (r["group"], r["name"]) in selected]
    assert len(refs) == len(selected)
    files = [ROOT/"scripts"/f for f in ("check_ab_issue_spread.py", "study_ab_issue.py",
              "study_ab_reserved.py", "study_ab_phase.py", "study_ab_b_direct.py", "common/experiment.py")]
    source = fingerprint(*files)
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(args.jobs) as pool:
        exe = build_probe(args.build, Path(folder))
        tasks = [pool.submit(run, exe, r, m) for r in refs for m in GROUPS+FANOUT]
        rows = [task.result() for task in tasks]
        assert source == fingerprint(*files)
        OUT.mkdir(exist_ok=True, parents=True)
        write_csv(OUT/"spread.csv", rows)
        meta = dict(rows=len(rows), source=source, executable=sha(exe), spread=sha(OUT/"spread.csv"))
        (OUT/"spread.json").write_text(json.dumps(meta, indent=2)+"\n")
        print(meta)


if __name__ == "__main__":
    main()
