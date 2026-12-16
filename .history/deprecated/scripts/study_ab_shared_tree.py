"""回放共享叶的负载，比较直接读指针与四叶树分支共享。"""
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
PREV = DATA / "ab_shared_leaf"
INPUT = ("m", "n", "steps", "count", "residence", "peer", "head_tiles")
MODES = ("mainline", "shared_tree")


def replay(exe, ref, mode):
    key = (ref["suite"], ref["group"], ref["name"], mode)
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace"
        cmd = [exe, *(ref[k] for k in INPUT), mode, ref["pause"], trace]
        if ref["suite"] != "single":
            cmd.append(ref["spec"])
        result = subprocess.run(cmd, text=True, capture_output=True, timeout=900)
        if result.returncode:
            raise RuntimeError((key, result.stdout, result.stderr))
        r, = csv.DictReader(io.StringIO(result.stdout))
        digest = sha(trace)
        issued, retired = [list(map(int, line.strip(",").split(",")))
                           for line in trace.read_text().splitlines()]
    if ref["suite"] == "single":
        for s in "ab":
            r[s+"_input_wait"] = r.pop(s+"_wait")
    v = {k: int(x) for k, x in r.items() if x.isdecimal()}
    lo, hi = v["begin"], v["end"]
    if (digest != ref["trace_sha256"] or sum(issued[lo:hi])*16 != v["products"] or
            sum(lo <= t < hi for t in retired) != v["count"] or len(retired) != v["total"] or
            hi-lo != int(ref["cycles"]) or hi+v["drain"] != v["cycles_all"]):
        raise ValueError(("trace", key))
    # Compare every archived native field, including all leaf events. Only
    # the total physical peak can change when the branch queues are shared.
    derived = {"suite", "group", "name", "mode", "pause", "spec", "trace_sha256",
               "cycles", "issue_gflops", "retire_gflops", "whole_gflops"}
    if mode == "shared_tree":
        derived.add("physical_peak")
    for k, value in ref.items():
        if k not in derived and value != r.get(k, ""):
            raise ValueError((key, k, value, r.get(k)))
    if mode == "shared_tree":
        if not (v["physical_peak"] <= min(608, int(ref["physical_peak"])) and
                v["branch_writes"]*2 == v["b_branch_copies"] and
                v["branch_writes"] == v["branch_releases"] and
                v["branch_physical_peak"] <= 32 and
                v["branch_physical_cycles"] <= v["b_branch_cycles"] <= 2*v["branch_physical_cycles"]):
            raise ValueError(("branches", key))
    elif v["physical_peak"] > 640 or v["branch_writes"] != 0:
        raise ValueError(("leaf-only mode", key))
    for prefix, events in (("a_leaf", "a_shared"), ("b_leaf", "b_shared"), ("branch", "branch")):
        w = v[events+"_writes"]
        full, head, parity = (v[f"{prefix}_{k}_flips"] for k in ("full", "head", "parity"))
        # A simultaneous pop/push on a reader saves two parity flips. At
        # most two readers can pop on each read/write edge.
        rw = v[events+"_read_write"]
        if not (head == w*2 and full % 2 == parity % 2 == 0 and
                0 <= full <= parity <= 4*w and 2*rw <= 4*w-parity <= 4*rw):
            raise ValueError(("control", key, prefix))
        r[prefix+"_xor_flips"] = w + full + parity
        r[prefix+"_direct_flips"] = w + full + head
    return dict(suite=key[0], group=key[1], name=key[2], mode=mode, pause=ref["pause"],
                spec=ref["spec"], cycles=hi-lo, trace_sha256=digest,
                issue_gflops=round(3*v["products"]/(hi-lo), 4),
                retire_gflops=round(48*v["m"]*v["n"]*v["count"]/(hi-lo), 4),
                whole_gflops=round(48*v["m"]*v["n"]*v["total"]/v["cycles_all"], 4), **r)


def budget():
    with (PREV / "storage.csv").open() as f:
        base, leaf = csv.DictReader(f)
    other = int(base["supply_bits"])-256*int(base["slots"])-int(base["control_bits"])
    for mode in ("base", "shared_leaf", "direct_leaf", "shared_tree"):
        leaves = mode != "base"
        branches = mode == "shared_tree"
        pairs = 64*leaves + 16*branches
        slots = 768-2*pairs
        control = 3*(384-2*pairs)+5*pairs
        bits = other+slots*256+control
        if mode in ("shared_leaf", "direct_leaf") and bits != int(leaf["supply_bits"]):
            raise ValueError("budget boundary mismatch")
        direct = mode in ("direct_leaf", "shared_tree")
        yield dict(mode=mode, pairs=pairs, branch_rows=32 if branches else 64,
                   leaf_rows=128 if leaves else 256, slots=slots, payload_KiB=slots/32,
                   control_bits=control, supply_bits=bits, supply_KiB=round(bits/8192, 4),
                   shared_address_xors=0 if direct else 2*pairs,
                   shared_valid_xors=2*pairs if direct else 0,
                   leaf_branch_mux2_bits=(128+32)*256,
                   leaf_read_fanout=2 if leaves else 1, branch_read_fanout=2 if branches else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=DATA/"ab_shared_tree")
    parser.add_argument("--jobs", type=int, default=16)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    baseline = PREV/"sweep.csv"
    files = (Path(__file__).resolve(), ROOT/"scripts/common/experiment.py", baseline,
             PREV/"storage.csv")
    source, binary = fingerprint(*files), sha(exe)
    with baseline.open() as f:
        jobs = [(r, mode) for r in csv.DictReader(f) for mode in MODES]
    rows = [None]*len(jobs)
    with ThreadPoolExecutor(opts.jobs) as pool:
        tasks = {pool.submit(replay, exe, *job): j for j, job in enumerate(jobs)}
        for n, task in enumerate(as_completed(tasks), 1):
            rows[tasks[task]] = task.result()
            if n % 12 == 0:
                print(n, "/", len(jobs), flush=True)
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    if len({(r["suite"], r["group"], r["name"], r["mode"]) for r in rows}) != len(rows):
        raise ValueError("duplicate load")
    for left, right in zip(rows[::2], rows[1::2]):
        for k in left:
            if k not in ("mode", "physical_peak") and not k.startswith("branch_"):
                if left[k] != right[k]:
                    raise ValueError((left["name"], k))
    opts.out.mkdir(parents=True, exist_ok=True)
    write_csv(opts.out/"storage.csv", list(budget()))
    write_csv(opts.out/"sweep.csv", rows)
    meta = dict(rows=len(rows), source=source, executable=binary, baseline=sha(baseline),
                sweep=sha(opts.out/"sweep.csv"), storage=sha(opts.out/"storage.csv"))
    (opts.out/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
