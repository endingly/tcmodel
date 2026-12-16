"""Compare the two registered B returns against the archived direct-write run."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_b_direct import DATA, measure

PREV = DATA/"ab_b_direct"
MODES = ("parallel", "serial")


def jobs():
    with (PREV/"sweep.csv").open() as f:
        for row in csv.DictReader(f):
            if row["mode"] == "direct":
                for mode in MODES:
                    yield row, mode


def replay(exe, ref, mode):
    r = measure(exe, ref, mode)
    n = {k: int(v) for k, v in r.items() if str(v).isdecimal()}
    hidden = n["unpublished_cycles"]
    if (n["captured"] != n["published"] or n["captured"] != n["register_cycles"] or
            hidden != n["tag_cycles"] + (mode == "serial")*n["register_cycles"] or
            hidden + n["b_ready"] > 8*n["panel_b_cycles"] or
            n["peak_tags"] > n["b_credit"] or
            (mode == "serial" and n["write_publish"])):
        raise ValueError(("pipeline accounting", ref["name"], mode))
    if mode == "parallel":
        # Only actual panel write edges move. Publication, local occupancy
        # as observed through ready bits, and all consumers must match.
        for key, value in ref.items():
            if key not in ("mode", "same_bank_rw", "paused_writes") and str(r[key]) != value:
                raise ValueError((ref["name"], key, value, r[key]))
    r["base_cycles"] = int(ref["cycles"])
    r["base_all"] = int(ref["cycles_all"])
    r["window_change_pct"] = round(100*r["delta_cycles"]/r["base_cycles"], 5)
    r["mean_to_publish"] = round(hidden/n["published"], 5)
    return r


def budget():
    with (PREV/"storage.csv").open() as f:
        base = {r["mode"]: r for r in csv.DictReader(f)}
    original = int(base["payload"]["supply_bits"])
    for mode in ("payload", "direct", *MODES):
        source = base["payload" if mode == "payload" else "direct"]
        rows = 8 if mode in MODES else 0
        bits = int(source["supply_bits"]) + rows*(256+6+1)
        yield dict(mode=mode, register_data_bits=rows*256, register_control_bits=rows*7,
                   b_fifo_data_bits=source["b_fifo_data_bits"], b_fifo_route_bits=192,
                   b_fifo_state_bits=40, core_payload_B=int(source["core_payload_B"])+rows*32,
                   supply_bits=bits, supply_KiB=round(bits/8192, 5), saved_B=(original-bits)//8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=DATA/"ab_b_register")
    parser.add_argument("--jobs", type=int, default=22)
    args = parser.parse_args()
    exe = args.build/"model/cmodel/tcgen05_chain_head_study"
    files = (Path(__file__).resolve(), ROOT/"scripts/common/experiment.py",
             ROOT/"scripts/study_ab_b_direct.py", PREV/"sweep.csv", PREV/"storage.csv")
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
