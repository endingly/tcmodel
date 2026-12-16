"""Attribute M128N256 retirement intervals and compare two overlap policies."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv


def cases():
    for ports in ("1r1w", "1rw"):
        for shift, block in ((0, 0), (77, 0), (0, 96)):
            for mode in ("base", "ahead"):
                yield mode, ports, 1, 16, shift, block
        for steps, shift, block in ((4, 0, 0), (16, 0, 0), (4, 77, 96)):
            for mode in ("base", "ahead", "segment", "both", "late"):
                yield mode, ports, steps, 16, shift, block


def interval(prev, cur):
    # Signed intervals allow an in-place successor to overlap its predecessor.
    parts = dict(admission=cur["accepted"] - prev["retire"],
                 startup=cur["first_issue"] - cur["accepted"],
                 span_loss=cur["last_issue"] - cur["first_issue"] + 1 - 4096,
                 issue_to_write=cur["last_write"] - cur["last_issue"] - 1,
                 to_visible=cur["visible"] - cur["last_write"],
                 to_backend=cur["backend_ack"] - cur["visible"],
                 to_controller=cur["all_acks"] - cur["backend_ack"],
                 to_retire=cur["retire"] - cur["all_acks"])
    gap = cur["retire"] - prev["retire"]
    if gap != 4096 + sum(parts.values()):
        raise ValueError(cur)
    return dict(gap=gap, issue_gap=cur["first_issue"] - prev["last_issue"] - 1, **parts)


def measure(binary, case):
    data = subprocess.check_output([binary, *map(str, case)], text=True, timeout=480)
    events = [{k: v if k in ("mode", "ports") else int(v) for k, v in row.items()}
              for row in csv.DictReader(data.splitlines())]
    keys = ("mode", "ports", "steps", "measure", "shift", "block")
    result = dict(zip(keys, case))
    cycles = events[0]["end"] - events[0]["begin"]
    result["cycles"] = cycles
    issue, retire = 0, 0
    for i in range(2):
        rows = [r for r in events if r["client"] == i]
        first = rows[0]
        measured = [r for r in rows if r["measured"]]
        if len(measured) != first["retired_count"] or len(measured) < case[3]:
            raise ValueError(case)
        for n, r in enumerate(rows):
            if (tuple(r[k] for k in keys) != case or r["sequence"] != n or
                    (r["begin"], r["end"]) != (events[0]["begin"], events[0]["end"]) or
                    r["measured"] != (r["begin"] <= r["retire"] < r["end"])):
                raise ValueError(r)
            if n:
                r.update(interval(rows[n-1], r))
            if r["span_missing"] < 8 * r["empty_beats"] + r["partial_beats"]:
                raise ValueError(r)
        slots = first["products"]
        if not (0 < slots <= 128 * cycles and first["peak_tmem_B"] == 131072
                and first["peak_ab_B"] <= first["partition_bytes"]):
            raise ValueError(first)
        rate = 3 * slots / cycles
        completed = 48 * 128 * 256 * len(measured) / cycles
        issue += rate
        retire += completed
        latency = sorted(r["retire"] - r["accepted"] for r in measured)
        values = dict(issue=round(rate, 4), retire=round(completed, 4),
                      p99=latency[(99 * len(latency) - 1) // 100],
                      mean_gap=sum(r["gap"] for r in measured) / len(measured),
                      staged=sum(r["staged_blocks"] > 0 for r in measured),
                      handed=sum(r["handoff"] for r in measured))
        for k in ("retired_count", "partition_bytes", "peak_tmem_B", "peak_ab_B", "capacity_wait", "arb_wait",
                  "chain_wait", "bank_wait", "response_wait"):
            values[k] = first[k]
        result.update({k + str(i): value for k, value in values.items()})
    result.update(total_issue=round(issue, 4), total_retire=round(retire, 4))
    return result, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda case: measure(args.binary, case), cases()))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "summary.csv", [s for s, _ in results])
    write_csv(args.out / "events.csv", [r for _, events in results for r in events])
    meta = dict(binary_sha256=sha(args.binary), cases=len(results), warm_retired=4,
                shape=[128, 256, 16], frequency_GHz=1.5,
                source_sha256=fingerprint(Path(__file__).resolve(), ROOT/"scripts/common/experiment.py"),
                files={f: sha(args.out/f) for f in ("summary.csv", "events.csv")})
    (args.out / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
