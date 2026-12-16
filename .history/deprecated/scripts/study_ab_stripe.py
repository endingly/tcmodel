"""Measure stripe admission, direct local A and four-way B service."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import zlib

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_phase import DATA, INPUTS, measure, workloads

OUT = DATA/"ab_stripe"
DRIVERS = [ROOT/"scripts"/name for name in ("study_ab_stripe.py", "study_ab_phase.py",
                                           "study_ab_b_direct.py", "common/experiment.py")]
FULL = ("whole3", "first3", "bfirst3", "local3", "local2", "cast3", "cast2", "cast_fixed2")
PROBE = ("whole2", "pair3", "pair2", "first2", "announce3", "announce2", "bfirst2",
         "local_fixed2", "cast_fixed3")
CASES = {"control": {"wide", "long", "single8", "n8", "tail", "n136", "mixed", "stress", "fixed"},
         "tail24": {"m128n56", "m128n248"}, "leaf": {"single"},
         "boundary": {"b_same_13", "b_fork_13", "a_same_13", "b_tree_13"}}


def jobs():
    for ref in workloads():
        for mode in FULL:
            yield ref, mode
        if ref["name"] in CASES.get(ref["group"], set()):
            for mode in PROBE:
                yield ref, mode


def run(exe, ref, mode):
    raw = bytearray()
    depth = int(mode[-1])
    r = measure(exe, dict(ref, depths=str(depth)+",3,3,16,4,4"), mode[:-1], capture=raw)
    r["mode"] = mode
    r["base_cycles"] = int(ref["cycles"])
    r["base_all"] = int(ref["cycles_all"])
    r["window_change_pct"] = round(100*r["delta_cycles"]/r["base_cycles"], 5)
    r["artificial_pause"] = int(int(r["pause"]) != 0 or r["spec"] != "none")
    n = {k: int(x) for k, x in r.items() if str(x).isdecimal()}
    blocks = n["total"]*(n["m"]//32)*((n["n"]+31)//32)
    bypass = mode.startswith(("cast", "local"))
    if (n["blocks"] != blocks or n["direct_a_rows"] != bypass*blocks*32 or
            n["a_rows"]+n["direct_a_rows"] != blocks*32 or
            n["source_banks_write"]+n["direct_a_rows"] != blocks*32+n["total"]*n["m"]*n["n"]//32 or
            n["b_reads"] != n["b_rows"]//4+n["rereads"] or
            n["block_peak_bytes"] > depth*(1024 if bypass else 2048) or
            n["a_write_bank_peak"] > 1 or n["a_read_bank_peak"] > 2 or
            n["row_credit"] > 9 or n["source_peak"] > 8 or n["fill_peak"] > 4):
        raise ValueError(("port, lifetime or credit", ref["name"], mode))
    if mode == "whole3" and (not r["same_trace"] or r["delta_all"]):
        raise ValueError(("baseline mismatch", ref["name"]))
    if hashlib.sha256(raw).hexdigest() != r["trace_sha256"]:
        raise ValueError("trace digest")
    t = {k: r[k] for k in ("group", "name", "mode", "trace_sha256")}
    t["trace_zlib_base64"] = base64.b64encode(zlib.compress(raw, 9)).decode()
    return r, t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--jobs", type=int, default=26)
    args = ap.parse_args()
    exe = args.build/"model/cmodel/tcgen05_chain_head_study"
    source, binary = fingerprint(*DRIVERS, *INPUTS), sha(exe)
    tasks = list(jobs())
    assert len(tasks) == 185*len(FULL) + 16*len(PROBE)
    order = sorted(range(len(tasks)), key=lambda i: -int(tasks[i][0]["cycles_all"]))
    cache = ROOT/"out/ab_stripe/cache"/source/binary
    cache.mkdir(parents=True, exist_ok=True)

    def cached(i):
        path = cache/f"{i}.json"
        if path.exists():
            return json.loads(path.read_text())
        result = run(exe, *tasks[i])
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        return result

    results = [None]*len(tasks)
    errors = []
    with ThreadPoolExecutor(args.jobs) as pool:
        pending = {pool.submit(cached, i): i for i in order}
        for n, future in enumerate(as_completed(pending), 1):
            i = pending[future]
            ref, mode = tasks[i]
            try:
                results[i] = future.result()
            except Exception as exc:
                errors.append((ref["group"], ref["name"], mode, str(exc)))
                print("FAILED", errors[-1], flush=True)
                continue
            r = results[i][0]
            if r["group"] == "control":
                print(r["name"], r["mode"], r["cycles"], r["rereads"], flush=True)
            if n%25 == 0:
                print(n, "/", len(tasks), flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} errors")
    if source != fingerprint(*DRIVERS, *INPUTS) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    args.out.mkdir(parents=True, exist_ok=True)
    rows, traces = zip(*results)
    write_csv(args.out/"sweep.csv", rows)
    write_csv(args.out/"traces.csv", traces)
    meta = dict(rows=len(rows), source=source, executable=binary,
                inputs={str(p.relative_to(ROOT)): sha(p) for p in INPUTS},
                sweep=sha(args.out/"sweep.csv"), traces=sha(args.out/"traces.csv"))
    (args.out/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
