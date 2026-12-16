"""Compare phase-generated A/B delivery against the original ring9 timelines."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_b_direct import DATA, measure

PREV = DATA/"ab_b_rows"
SHAPES = DATA/"ab_frontend/observations.csv"
INPUTS = (PREV/"sweep.csv", PREV/"probe.csv", SHAPES)
MODES = ("global", "partition", "columns", "masked")


def workloads():
    for path in INPUTS[:2]:
        with path.open() as f:
            for r in csv.DictReader(f):
                if r["mode"] == "ring9":
                    yield r
    with SHAPES.open() as f:
        for r in csv.DictReader(f):
            if int(r["n"]) % 32 == 24:
                yield dict(r, group="tail24", spec="none", depths="3,3,3,16,4,4")


def replay(exe, ref, mode):
    row = measure(exe, ref, mode)
    row["base_cycles"] = int(ref["cycles"])
    row["base_all"] = int(ref["cycles_all"])
    row["base_b_reads"] = int(ref["b_reads"])
    row["window_change_pct"] = round(100*row["delta_cycles"]/row["base_cycles"], 5)
    n = {k: int(x) for k, x in row.items() if str(x).isdecimal()}
    if (n["b_reads"]*4 != n["b_rows"]+4*n["phase_rereads"] or
            n["phase_four"] > n["b_reads"] or
            (mode in ("global", "columns") and n["phase_four"] != n["b_reads"]) or
            (mode == "masked" and n["phase_partial"] != n["phase_rereads"]) or
            (mode == "global" and n["phase_conflict"]) or
            n["row_cycles"] != n["b_ready"]-n["b_spent"]+n["tag_cycles"]):
        raise ValueError(("phase accounting", mode, ref["name"]))
    if ref["name"] == "long" and (row["cycles"] != 16384 or row["issue_gflops"] != 3072 or
                                  row["retire_gflops"] != 3072):
        raise ValueError(("peak lost", mode))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--out", type=Path, default=DATA/"ab_phase")
    ap.add_argument("--jobs", type=int, default=24)
    args = ap.parse_args()
    exe = args.build/"model/cmodel/tcgen05_chain_head_study"
    files = (Path(__file__).resolve(), ROOT/"scripts/common/experiment.py",
             ROOT/"scripts/study_ab_b_direct.py", *INPUTS)
    source, binary = fingerprint(*files), sha(exe)
    refs = list(workloads())
    assert len(refs) == 185 and len({(r["group"], r["name"]) for r in refs}) == len(refs)
    jobs = [(ref, mode) for ref in refs for mode in MODES]
    order = sorted(range(len(jobs)), key=lambda i: -int(jobs[i][0]["cycles_all"]))
    rows = [None]*len(jobs)
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = {pool.submit(replay, exe, *jobs[i]): i for i in order}
        for n, task in enumerate(as_completed(tasks), 1):
            try:
                rows[tasks[task]] = task.result()
            except Exception:
                print("failed", jobs[tasks[task]][0]["name"], jobs[tasks[task]][1], flush=True)
                for pending in tasks:
                    pending.cancel()
                raise
            r = rows[tasks[task]]
            if r["group"] == "control":
                print(r["name"], r["mode"], r["base_cycles"], r["cycles"], flush=True)
            if n % 20 == 0:
                print(n, "/", len(jobs), flush=True)
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"sweep.csv", rows)
    meta = dict(rows=len(rows), source=source, executable=binary,
                inputs={str(p.relative_to(ROOT)): sha(p) for p in INPUTS},
                sweep=sha(args.out/"sweep.csv"))
    (args.out/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
