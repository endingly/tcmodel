"""Measure B row lifetimes and replay circular and dynamic allocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_b_direct import DATA, measure

PREV = DATA/"ab_b_register"


def run(exe, ref, mode):
    r = measure(exe, ref, mode)
    r["base_cycles"] = int(ref["cycles"])
    r["base_all"] = int(ref["cycles_all"])
    r["window_change_pct"] = round(100*r["delta_cycles"]/r["base_cycles"], 5)
    r["mean_to_publish"] = round(int(r["unpublished_cycles"])/int(r["published"]), 5)
    n = {k: int(x) for k, x in r.items() if str(x).isdecimal()}
    if (n["row_cycles"] != n["b_ready"]-n["b_spent"]+n["tag_cycles"] or
            n["row_credit"] != max(n[f"credit_{i}"] for i in range(16)) or
            n["row_blocked"] != sum(n[f"blocked_{i}"] for i in range(16)) or
            n["row_credit"] > n["bank_depth"] or n["bank_depth"] != int(mode[4:])):
        raise ValueError(("row accounting", mode, ref["name"]))
    if mode == "ring12":
        for k, value in ref.items():
            if k != "mode" and str(r[k]) != value:
                raise ValueError((mode, ref["name"], k, value, r[k]))
    return r


def budget():
    with (PREV/"storage.csv").open() as f:
        base, = [r for r in csv.DictReader(f) if r["mode"] == "parallel"]
    for depth in [0, *range(4, 13)]:
        for kind in (("ring", "pool") if depth else ("parallel",)):
            data = (depth or 12)*16*256
            addr = max(0, depth-1).bit_length()
            counters = 16*depth.bit_length()
            pointers = 32*addr if kind == "ring" else 0
            mapping = 16*(depth+12*addr) if kind == "pool" else 0
            saved = 49152 - data - counters - pointers - mapping
            bits = int(base["supply_bits"]) - saved
            yield dict(mode=kind+str(depth) if depth else kind, b_panel_bits=data,
                       count_bits=counters, pointer_bits=pointers, map_bits=mapping,
                       saved_vs_parallel_B=saved//8, saved_vs_payload_B=saved//8+int(base["saved_B"]),
                       supply_bits=bits, supply_KiB=round(bits/8192, 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=DATA/"ab_b_rows")
    parser.add_argument("--jobs", type=int, default=22)
    args = parser.parse_args()
    exe = args.build/"model/cmodel/tcgen05_chain_head_study"
    files = (Path(__file__).resolve(), ROOT/"scripts/common/experiment.py",
             ROOT/"scripts/study_ab_b_direct.py", PREV/"sweep.csv", PREV/"storage.csv")
    source, binary = fingerprint(*files), sha(exe)
    with (PREV/"sweep.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["mode"] == "parallel"]

    def batch(jobs):
        rows = [None]*len(jobs)
        order = sorted(range(len(jobs)), key=lambda i: -int(jobs[i][0]["cycles_all"]))
        with ThreadPoolExecutor(args.jobs) as pool:
            tasks = {pool.submit(run, exe, *jobs[i]): i for i in order}
            for n, task in enumerate(as_completed(tasks), 1):
                rows[tasks[task]] = task.result()
                if n % 20 == 0:
                    print(n, "/", len(jobs), flush=True)
        return rows

    baseline = batch([(r, "ring12") for r in refs])
    peak = max(int(r["row_credit"]) for r in baseline)
    print("peak", peak, flush=True)
    # Full coverage at the observed peak. Below it only repeat cases
    # that can run out of space, plus full-width and tail controls.
    jobs = []
    for ref, b in zip(refs, baseline):
        depths = {peak}
        if int(b["row_credit"]) == peak:
            depths.add(peak-1)
        if ref["group"] == "control" and ref["name"] in ("wide", "tail", "stress"):
            depths.update(range(4, peak))
        for depth in sorted(depths):
            jobs.extend((ref, mode+str(depth)) for mode in ("ring", "pool"))
    rows = batch(jobs)
    for a, b in zip(rows[::2], rows[1::2]):
        if any(a[k] != b[k] for k in a if k != "mode"):
            raise ValueError(("allocator divergence", a["name"], a["mode"]))
        if int(a["bank_depth"]) == peak and not a["same_trace"]:
            raise ValueError(("peak replay", a["name"]))
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"sweep.csv", baseline+rows)
    write_csv(args.out/"storage.csv", list(budget()))
    meta = dict(rows=len(rows)+len(baseline), workloads=len(refs), peak=peak,
                source=source, executable=binary, baseline=sha(PREV/"sweep.csv"),
                sweep=sha(args.out/"sweep.csv"), storage=sha(args.out/"storage.csv"))
    (args.out/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
