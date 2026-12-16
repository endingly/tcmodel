"""同父双叶共享存储。回放原双项广播树的逐拍摘要和全部驱动字段。"""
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
REFERENCES = {"single": DATA / "ab_broadcast/sweep.csv",
              "multi": DATA / "ab_multileaf/sweep.csv",
              "opposite": DATA / "ab_multileaf/complement.csv"}
STORAGE = DATA / "ab_broadcast/storage.csv"
INPUT = ("m", "n", "steps", "count", "residence", "peer", "head_tiles")


def cases():
    for suite, path in REFERENCES.items():
        with path.open() as f:
            for r in csv.DictReader(f):
                if r["mode"] != "base":
                    continue
                # These three old controls already appear with explicit masks in multi.
                if suite == "single" and r["stream"] in ("leaf", "peer_leaf", "both"):
                    continue
                yield suite, r


def run(exe, suite, ref):
    group = ref.get("group", "control")
    name = ref["stream"] if suite == "single" else ref["name"]
    key = suite, group, name
    pause = ref["pause"] if suite == "single" else ref["slow"]
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace"
        cmd = [exe, *(ref[k] for k in INPUT), "shared_leaf", pause, trace]
        if suite != "single":
            cmd.append(ref["spec"])
        result = subprocess.run(cmd, text=True, capture_output=True, timeout=900)
        if result.returncode:
            raise RuntimeError((key, result.stdout, result.stderr))
        r, = csv.DictReader(io.StringIO(result.stdout))
        digest = sha(trace)
        issued, retired = [list(map(int, line.strip(",").split(",")))
                           for line in trace.read_text().splitlines()]
    if suite == "single":
        for side in ("a", "b"):
            r[side+"_input_wait"] = r.pop(side+"_wait")
    v = {k: int(x) for k, x in r.items() if x.isdecimal()}
    lo, hi = v["begin"], v["end"]
    if (digest != ref["trace_sha256"] or sum(issued[lo:hi])*16 != v["products"] or
            sum(lo <= t < hi for t in retired) != v["count"] or len(retired) != v["total"] or
            hi-lo != int(ref["cycles"]) or hi+v["drain"] != v["cycles_all"]):
        raise ValueError(("issue or retirement mismatch", key))
    # Never substitute the physical payload count for a logical copy count.
    for k, value in r.items():
        if k != "physical_peak" and "_shared_" not in k and ref[k] != value:
            raise ValueError((key, k, ref[k], value))
    if set(ref).difference(r, {"stream", "mode", "pause", "group", "name", "pair", "offset",
                               "period", "length", "phase", "slow", "spec", "cycles",
                               "issue_gflops", "retire_gflops", "whole_gflops", "peer_read_Bpc",
                               "peer_write_Bpc", "trace_sha256", "independent_slots",
                               "limit_flits_per_cycle", "limit_gflops", "delta_cycles",
                               "same_trace", "delta_whole_pct"}):
        raise ValueError(("missing baseline field", key))
    if not v["physical_peak"] <= min(640, v["peak_broadcast"]) <= 768:
        raise ValueError(("physical peak", key))
    for side in ("a", "b"):
        p = {k: v[side+"_shared_"+k] for k in ("writes", "single", "same", "different",
                                              "read_write", "releases", "peak", "cycles")}
        if not (p["writes"] == p["releases"] and
                2*p["writes"] == v[side+"_leaf_copies"] == v[side+"_delivered"] and
                p["single"]+2*(p["same"]+p["different"]) == v[side+"_delivered"] and
                p["read_write"] <= min(p["writes"], p["single"]+p["same"]) and
                p["peak"] <= min(64, v[side+"_leaf_peak"]) and
                p["cycles"] <= v[side+"_leaf_cycles"] <= 2*p["cycles"] and
                p["cycles"] <= p["peak"]*v["cycles_all"]):
            raise ValueError(("shared accounting", key, side))
    return dict(suite=suite, group=group, name=name, mode="shared_leaf", pause=pause,
                spec=ref.get("spec", "none"), cycles=hi-lo, trace_sha256=digest,
                issue_gflops=round(3*v["products"]/(hi-lo), 4),
                retire_gflops=round(48*v["m"]*v["n"]*v["count"]/(hi-lo), 4),
                whole_gflops=round(48*v["m"]*v["n"]*v["total"]/v["cycles_all"], 4), **r)


def budget():
    with STORAGE.open() as f:
        old = next(r for r in csv.DictReader(f) if r["mode"] == "base")
    ends = (int(old["a_leaf"])+int(old["b_leaf"]))//2
    pairs = ends//2
    nonleaf = int(old["slots"]) - ends*2
    other = int(old["supply_bits"]) - int(old["slots"])*256 - int(old["control_bits"])
    for shared in (False, True):
        rows = 2*pairs if shared else 2*ends
        control = nonleaf//2*3 + (pairs*5 if shared else ends*3)
        slots = nonleaf + rows
        bits = other + slots*256 + control
        yield dict(mode="shared_leaf" if shared else "base", leaf_rows=rows,
                   leaf_control_bits=control-nonleaf//2*3, slots=slots,
                   payload_KiB=slots/32, control_bits=control,
                   supply_bits=bits, supply_KiB=round(bits/8192, 4),
                   leaf_mux2_bits=ends*256, leaf_index_xors=ends if shared else 0,
                   leaf_fanout=2 if shared else 1, leaf_max_writes=rows//2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=DATA / "ab_shared_leaf")
    parser.add_argument("--jobs", type=int, default=16)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    files = (Path(__file__).resolve(), ROOT / "scripts/common/experiment.py", STORAGE,
             *REFERENCES.values())
    source, binary = fingerprint(*files), sha(exe)
    jobs = list(cases())
    rows = [None]*len(jobs)
    with ThreadPoolExecutor(opts.jobs) as pool:
        tasks = {pool.submit(run, exe, *job): j for j, job in enumerate(jobs)}
        for n, task in enumerate(as_completed(tasks), 1):
            rows[tasks[task]] = task.result()
            if n % 10 == 0:
                print(n, "/", len(jobs), flush=True)
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    if len({(r["suite"], r["group"], r["name"]) for r in rows}) != len(rows):
        raise ValueError("duplicate keys")
    opts.out.mkdir(parents=True, exist_ok=True)
    write_csv(opts.out / "storage.csv", list(budget()))
    write_csv(opts.out / "sweep.csv", rows)
    meta = dict(rows=len(rows), source=source, executable=binary,
                references={k: sha(p) for k, p in REFERENCES.items()},
                sweep=sha(opts.out / "sweep.csv"), storage=sha(opts.out / "storage.csv"))
    (opts.out / "metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
