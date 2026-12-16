"""Recheck independent ring9 and compare whole-worker and partition issue gates."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_phase import DATA, INPUTS, measure, workloads

MODES = ("ring9", "issue8", "issue16")


def replay(exe, ref, mode):
    r = measure(exe, ref, mode)
    if mode == "ring9" and (not r["same_trace"] or r["delta_all"]):
        raise ValueError(("baseline changed", ref["group"], ref["name"]))
    r["base_cycles"] = int(ref["cycles"])
    r["base_all"] = int(ref["cycles_all"])
    r["window_change_pct"] = round(100*r["delta_cycles"]/r["base_cycles"], 5)
    r["artificial_pause"] = int(int(r["pause"]) != 0 or r["spec"] != "none")
    if mode in ("issue8", "issue16", "reserved8"):
        issued = int(r["m"])*int(r["n"])*int(r["total"])
        if (int(r["solo_issues"])+int(r["paired_issues"]) != issued or
                int(r["held_local"])+int(r["held_peer"])+issued > 64*int(r["cycles_all"])):
            raise ValueError(("gate conservation", mode, ref["name"]))
    return r


def sweep(modes, run, dest, driver):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--out", type=Path, default=DATA/dest)
    ap.add_argument("--jobs", type=int, default=24)
    args = ap.parse_args()
    exe = args.build/"model/cmodel/tcgen05_chain_head_study"
    files = {Path(__file__).resolve(), Path(driver).resolve(), ROOT/"scripts/study_ab_phase.py",
             ROOT/"scripts/common/experiment.py", ROOT/"scripts/study_ab_b_direct.py", *INPUTS}
    source, binary = fingerprint(*files), sha(exe)
    refs = list(workloads())
    assert len(refs) == 185 and len({(r["group"], r["name"]) for r in refs}) == len(refs)
    jobs = [(ref, mode) for ref in refs for mode in modes]
    order = sorted(range(len(jobs)), key=lambda i: -int(jobs[i][0]["cycles_all"]))
    rows = [None]*len(jobs)
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = {pool.submit(run, exe, *jobs[i]): i for i in order}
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
    sweep(MODES, replay, "ab_issue", __file__)
