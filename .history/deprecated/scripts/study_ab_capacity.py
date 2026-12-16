"""Replay FP16 supply occupancy, credit and storage alternatives against direct_leaf."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv

DATA = ROOT / "docs/experiments"
PREV = DATA / "ab_shared_tree"
INPUT = "m n steps count residence peer head_tiles".split()
BASE = (3, 3, 3, 16, 4, 4)
CONFIGS = dict(base=BASE, q14=(3, 3, 3, 14, 4, 4), both2=(3, 3, 3, 16, 2, 2),
               blocks2=(2, 3, 3, 16, 4, 4), local2=(3, 2, 3, 16, 4, 4),
               panels2=(3, 3, 2, 16, 4, 4), q8=(3, 3, 3, 8, 4, 4),
               q12=(3, 3, 3, 12, 4, 4), a2=(3, 3, 3, 16, 2, 4),
               b2=(3, 3, 3, 16, 4, 2), a3=(3, 3, 3, 16, 3, 4),
               b3=(3, 3, 3, 16, 4, 3), lean=(3, 3, 3, 8, 2, 2))
EXTRA = {("heavy", "all_workers_16"), ("burst", "b_same_8_4"), ("load", "b_same_26")}


def cases():
    with (PREV / "sweep.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["mode"] == "mainline"]
    for m in (64, 128):
        refs.append(dict(zip(INPUT, map(str, (m, 8, 1, 8, "single", "none", 2))),
                         group="head", name=f"m{m}", spec="none", pause="0"))
    for r in refs:
        broad = r["group"] in ("head", "control") and r["name"] != "long"
        for name in CONFIGS:
            if broad or (r["group"], r["name"]) in EXTRA or name in ("base", "q14", "both2"):
                yield r, name


def run(exe, ref, name):
    spec = ",".join(map(str, CONFIGS[name]))
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace"
        cmd = [exe, *(ref[k] for k in INPUT), "mainline", ref["pause"], trace, ref["spec"], spec]
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=900)
        if p.returncode:
            raise RuntimeError((cmd, p.stdout, p.stderr))
        r, = csv.DictReader(io.StringIO(p.stdout))
        digest = sha(trace)
        issued, retired = [list(map(int, line.strip(",").split(",")))
                           for line in trace.read_text().splitlines()]
    v = {k: int(x) for k, x in r.items() if x.isdecimal()}
    lo, hi = v["begin"], v["end"]
    if (sum(issued[lo:hi])*16 != v["products"] or len(retired) != v["total"] or
            sum(lo <= t < hi for t in retired) != v["count"] or hi+v["drain"] != v["cycles_all"]):
        raise ValueError(("trace", cmd))
    if name == "base" and "trace_sha256" in ref:
        if digest != ref["trace_sha256"]:
            raise ValueError(("reference", cmd))
        for k, x in r.items():
            # The older single-sink command printed total waits under *_wait.
            if ref["suite"] == "single" and k in ("a_input_wait", "b_input_wait"):
                continue
            old = k.replace("_wait", "_input_wait") if ref["suite"] == "single" and k in (
                "a_wait", "b_wait") else k
            if ref.get(old) and ref[old] != x:
                raise ValueError((cmd, old, ref[old], x))
    return dict(group=ref["group"], name=ref["name"], config=name, depths=spec,
                pause=ref["pause"], spec=ref["spec"], cycles=hi-lo, trace_sha256=digest,
                issue_gflops=round(3*v["products"]/(hi-lo), 4),
                retire_gflops=round(48*v["m"]*v["n"]*v["count"]/(hi-lo), 4),
                whole_gflops=round(48*v["m"]*v["n"]*v["total"]/v["cycles_all"], 4), **r)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--out", type=Path, default=DATA/"ab_capacity")
    ap.add_argument("--jobs", type=int, default=20)
    opts = ap.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    files = (Path(__file__).resolve(), ROOT/"scripts/common/experiment.py", PREV/"sweep.csv")
    source, binary = fingerprint(*files), sha(exe)
    jobs = list(cases())
    rows = [None]*len(jobs)
    # Start the longest measurements first.
    order = sorted(range(len(jobs)), key=lambda i: -int(jobs[i][0].get("cycles_all", 1000)))
    with ThreadPoolExecutor(opts.jobs) as pool:
        tasks = {pool.submit(run, exe, *jobs[j]): j for j in order}
        for n, task in enumerate(as_completed(tasks), 1):
            rows[tasks[task]] = task.result()
            if n % 10 == 0:
                print(n, "/", len(jobs), flush=True)
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    refs = {}
    for r in rows:
        k = (r["group"], r["name"])
        if r["config"] == "base":
            if k in refs:
                raise ValueError(k)
            refs[k] = r
        base = refs[k]
        r["same_trace"] = int(base["trace_sha256"] == r["trace_sha256"])
        r["delta_cycles"] = r["cycles"] - base["cycles"]
    opts.out.mkdir(parents=True, exist_ok=True)
    write_csv(opts.out/"sweep.csv", rows)
    meta = dict(rows=len(rows), source=source, executable=binary, baseline=sha(PREV/"sweep.csv"),
                sweep=sha(opts.out/"sweep.csv"))
    (opts.out/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
