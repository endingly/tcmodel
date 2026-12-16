"""Probe different B pause lengths and phases outside the original 142 workloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_b_direct import DATA, measure
from study_ab_b_rows import PREV, run


def cases():
    with (PREV/"sweep.csv").open() as f:
        ref = next(r for r in csv.DictReader(f) if r["mode"] == "parallel" and
                   r["group"] == "position" and r["name"] == "open")
    for length in (13, 27, 39):
        for mask in (1, 0x0101010101010101, 0x5555555555555555):
            for phase in (0, 19, 41):
                yield dict(ref, group="probe", name=f"{length}_{mask:x}_{phase}",
                           count="8", pause="1", spec=f"0,{mask},61,{length},{phase}")


def check(exe, case):
    # Establish a new parallel reference for every modified input.
    ref = measure(exe, case, "parallel")
    ref.update(same_trace=1, delta_cycles=0, delta_all=0)
    ref = {k: str(v) for k, v in ref.items()}
    rows = [run(exe, ref, mode) for mode in ("ring12", "ring9", "ring8")]
    return [ref, *rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=DATA/"ab_b_rows")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    exe = args.build/"model/cmodel/tcgen05_chain_head_study"
    files = (Path(__file__).resolve(), ROOT/"scripts/common/experiment.py",
             ROOT/"scripts/study_ab_b_direct.py", ROOT/"scripts/study_ab_b_rows.py",
             PREV/"sweep.csv")
    source, binary = fingerprint(*files), sha(exe)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = [r for group in pool.map(lambda case: check(exe, case), cases()) for r in group]
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"probe.csv", rows)
    meta = dict(rows=len(rows), source=source, executable=binary, probe=sha(args.out/"probe.csv"))
    (args.out/"probe.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
