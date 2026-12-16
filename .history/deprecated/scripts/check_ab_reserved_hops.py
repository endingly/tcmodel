"""Isolated timing sensitivity: remove one A and B flight register, keep L+2 credits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_issue import replay
from study_ab_phase import DATA, INPUTS, workloads

OUT = DATA/"ab_reserved"
CASES = {"control": {"long", "n8", "single8", "tail", "n136", "mixed", "stress", "fixed"},
         "tail24": {"m128n56", "m128n248"}, "leaf": {"single"},
         "boundary": {"b_same_13", "b_fork_13", "a_same_13", "b_tree_13"}}


def replace(path, tmp, changes):
    text = path.read_text()
    for old, new in changes:
        if text.count(old) != 1:
            raise RuntimeError("Review multicast timing probe at "+old)
        text = text.replace(old, new)
    (tmp/path.name).write_text(text)


def build_probe(build, tmp):
    src = ROOT/"model/cmodel/src"
    examples = ROOT/"model/cmodel/examples"
    shutil.copy(src/"cooperative_mma.cpp", tmp)
    shutil.copy(examples/"tcgen05_chain_head_study.cpp", tmp)
    # Take the normal reserved path throughout. No "short credit" override.
    replace(src/"reserved_fanout.hpp", tmp, [
        ("slots((leaves == 2 ? 4 : 5)", "slots((leaves == 2 ? 3 : 4)"),
        ("flight(leaves == 2 ? 2 : 3)", "flight(leaves == 2 ? 1 : 2)")])
    replace(examples/"ab_capacity.hpp", tmp, [
        ("416 - 48 * shortfall", "320 - 48 * shortfall"),
        ("latency = i ? 3 : 2;", "latency = i ? 2 : 1;")])
    cache = dict(line.split("=", 1) for line in (build/"CMakeCache.txt").read_text().splitlines()
                 if "=" in line)
    systemc = Path(cache["SystemCLanguage_DIR:PATH"]).parents[2]
    exe = tmp/"short_hops"
    subprocess.run([cache["CMAKE_CXX_COMPILER:FILEPATH"], "-std=c++20", "-O3", "-DNDEBUG",
                    "-I", src, "-I", examples, "-I", build/"include/cmodel/0",
                    "-I", build/"include/fmodel/0", "-isystem", systemc/"include",
                    "-o", exe, tmp/"cooperative_mma.cpp", tmp/"tcgen05_chain_head_study.cpp",
                    build/"model/cmodel/libtcmodel_cmodel.a", build/"libtcmodel_fmodel.a",
                    systemc/"lib/libsystemc.a"], check=True)
    return exe


def run(exe, r):
    row = replay(exe, r, "reserved")
    for i, side in enumerate(("a", "b")):
        assert int(row[side+"_root_cycles"]) == (1+i)*int(row[side+"_injected"])
        assert int(row[side+"_land_credit"]) <= 3+i
    row["mode"] = "short_hops"
    print(row["name"], row["base_cycles"], row["cycles"], flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    refs = [r for r in workloads() if r["name"] in CASES.get(r["group"], set())]
    assert len(refs) == sum(map(len, CASES.values()))
    refs.sort(key=lambda r: -int(r["cycles_all"]))
    files = [ROOT/"scripts"/f for f in ("check_ab_reserved_hops.py", "study_ab_issue.py",
              "study_ab_phase.py", "study_ab_b_direct.py", "common/experiment.py")]
    source = fingerprint(*files, *INPUTS)
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(args.jobs) as pool:
        exe = build_probe(args.build, Path(folder))
        rows = list(pool.map(lambda r: run(exe, r), refs))
        assert source == fingerprint(*files, *INPUTS)
        OUT.mkdir(exist_ok=True, parents=True)
        write_csv(OUT/"hops.csv", rows)
        meta = dict(rows=len(rows), source=source, executable=sha(exe), hops=sha(OUT/"hops.csv"))
        (OUT/"hops.json").write_text(json.dumps(meta, indent=2)+"\n")
        print(meta)


if __name__ == "__main__":
    main()
