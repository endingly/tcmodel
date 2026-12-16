"""Check direct panel writes against the archived payload FIFO and a gated write port."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv

DATA = ROOT/"docs/experiments"
PREV = DATA/"ab_capacity"
INPUT = "m n steps count residence peer head_tiles".split()


def jobs():
    with (PREV/"sweep.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["config"] == "base"]
    seen = set()
    for ref in refs:
        key = tuple(ref[k] for k in INPUT + ["pause", "spec", "depths"])
        if key in seen:
            continue
        seen.add(key)
        yield ref, "direct"
        if int(ref["pause"]) & 1 or ref["name"] in ("wide", "all_workers_16"):
            yield ref, "gated"


def measure(exe, ref, mode, *, capture=None):
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp)/"trace"
        cmd = [exe, *(ref[k] for k in INPUT), "mainline", ref["pause"], trace,
               ref["spec"], ref["depths"], mode]
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=900)
        if p.returncode:
            raise RuntimeError((cmd, p.stdout, p.stderr))
        r, = csv.DictReader(io.StringIO(p.stdout))
        issued, retired = [list(map(int, line.strip(",").split(",")))
                           for line in trace.read_text().splitlines()]
        digest = sha(trace)
        if capture is not None:
            capture.extend(trace.read_bytes())
    v = {k: int(x) for k, x in r.items() if x.isdecimal()}
    lo, hi = v["begin"], v["end"]
    if (sum(issued[lo:hi])*16 != v["products"] or len(retired) != v["total"] or
            sum(lo <= t < hi for t in retired) != v["count"] or hi+v["drain"] != v["cycles_all"] or
            8*v["published"] != v["m"]*v["n"]*v["total"] or
            v["tag_cycles"]+v["b_ready"] > 8*v["panel_b_cycles"] or
            v["tag_cycles"] < v["published"]):
        raise ValueError(("timing or payload", cmd))
    same = digest == ref["trace_sha256"]
    row = dict(group=ref["group"], name=ref["name"], mode=mode, depths=ref["depths"],
               pause=ref["pause"], spec=ref["spec"], trace_sha256=digest, cycles=hi-lo,
               issue_gflops=round(3*v["products"]/(hi-lo), 4),
               retire_gflops=round(48*v["m"]*v["n"]*v["count"]/(hi-lo), 4),
               whole_gflops=round(48*v["m"]*v["n"]*v["total"]/v["cycles_all"], 4),
               same_trace=int(same), delta_cycles=hi-lo-int(ref["cycles"]),
               delta_all=v["cycles_all"]-int(ref["cycles_all"]), **r)
    return row


def replay(exe, ref, mode):
    row = measure(exe, ref, mode)
    if mode == "direct" or not int(ref["pause"]) & 1:
        for k, x in ref.items():
            if k != "config" and str(row[k]) != x:
                raise ValueError((ref["name"], mode, k, x, row[k]))
    return row


def budget():
    with (PREV/"storage.csv").open() as f:
        base, = [r for r in csv.DictReader(f) if r["config"] == "base"]
    for mode in ("payload", "direct", "gated"):
        payload = 8*4*256 if mode == "payload" else 0
        saved = 8*4*256-payload
        bits = int(base["supply_bits"])-saved
        yield dict(mode=mode, b_fifo_data_bits=payload, b_fifo_route_bits=8*4*6,
                   b_fifo_state_bits=8*5, b_panel_bits=8*3*8*256, saved_bits=saved,
                   core_payload_B=int(base["core_payload_B"])-saved//8,
                   supply_bits=bits, supply_KiB=round(bits/8192, 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--out", type=Path, default=DATA/"ab_b_direct")
    ap.add_argument("--jobs", type=int, default=20)
    args = ap.parse_args()
    exe = args.build/"model/cmodel/tcgen05_chain_head_study"
    files = (Path(__file__).resolve(), ROOT/"scripts/common/experiment.py",
             PREV/"sweep.csv", PREV/"storage.csv")
    source, binary = fingerprint(*files), sha(exe)
    batch = list(jobs())
    rows = [None]*len(batch)
    order = sorted(range(len(batch)), key=lambda i: -int(batch[i][0]["cycles_all"]))
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = {pool.submit(replay, exe, *batch[i]): i for i in order}
        for n, task in enumerate(as_completed(tasks), 1):
            rows[tasks[task]] = task.result()
            if n % 10 == 0:
                print(n, "/", len(batch), flush=True)
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"sweep.csv", rows)
    write_csv(args.out/"storage.csv", list(budget()))
    meta = dict(rows=len(rows), source=source, executable=binary, baseline=sha(PREV/"sweep.csv"),
                sweep=sha(args.out/"sweep.csv"), storage=sha(args.out/"storage.csv"))
    (args.out/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
