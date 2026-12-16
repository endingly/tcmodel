"""Validate the phase sweep and summarize cycle, service and storage costs."""
from collections import Counter
import csv
import json
from statistics import median

from study_ab_phase import DATA, MODES, PREV, workloads
from common.experiment import sha, write_csv

OUT = DATA/"ab_phase"


def storage():
    with (PREV/"storage.csv").open() as f:
        ref, = [r for r in csv.DictReader(f) if r["mode"] == "ring9"]
    with (DATA/"ab_feasibility/fields.csv").open() as f:
        fields = {r["item"]: int(r["total_bits"]) for r in csv.DictReader(f) if r["config"] == "base"}
    for mode, width in (("ring9", 0), ("global", 5), ("partition", 4*5),
                        ("columns", 4*4+2*5), ("masked", 4*4+2*5)):
        # Keep all request routes, pointers, existing rotation and pending masks.
        # Store a reverse stripe index, first lane and A producer parity per slot.
        routes = 3*(8*3+1+4) if width else 0
        age = 0 if width else fields["request_age"]
        saved = fields["request_age"]-age-routes-3*width
        bits = int(ref["supply_bits"])-saved
        yield dict(mode=mode, age_bits=age, route_bits=routes, phase_bits=3*width,
                   saved_bits=saved, supply_bits=bits, supply_KiB=round(bits/8192, 5))


def summarize(mode, group, rows):
    worst = max(rows, key=lambda r: float(r["window_change_pct"]))
    best = min(rows, key=lambda r: float(r["window_change_pct"]))
    windows = [int(r["delta_cycles"]) for r in rows]
    return dict(mode=mode, group=group, cases=len(rows), same=sum(int(r["same_trace"]) for r in rows),
                longer=sum(x > 0 for x in windows), equal=windows.count(0), shorter=sum(x < 0 for x in windows),
                longer_all=sum(int(r["delta_all"]) > 0 for r in rows),
                median_pct=round(median(float(r["window_change_pct"]) for r in rows), 5),
                worst_pct=worst["window_change_pct"], worst=worst["group"]+"/"+worst["name"],
                best_pct=best["window_change_pct"], best=best["group"]+"/"+best["name"],
                **{k: sum(int(r[k]) for r in rows) for k in
                   "phase_steps phase_held phase_conflict phase_rereads phase_four b_reads base_b_reads".split()})


def main():
    assert sha(OUT/"sweep.csv") == json.loads((OUT/"metadata.json").read_text())["sweep"]
    with (OUT/"sweep.csv").open() as f:
        rows = list(csv.DictReader(f))
    ref = {(r["group"], r["name"]): r for r in workloads()}
    assert Counter((r["group"], r["name"], r["mode"]) for r in rows) == Counter(
        (g, name, mode) for g, name in ref for mode in MODES)
    service = []
    for r in rows:
        b = ref[r["group"], r["name"]]
        if b["peer"] != "none":
            s = {k: r[k] for k in ("group", "name", "mode", "peer")}
            for label, x in (("base", b), ("test", r)):
                for direction in ("reads", "writes"):
                    s[label+"_"+direction+"_Bpc"] = round(
                        4*int(x["peer_sent_"+direction])/int(x["cycles"]), 5)
                for key in ("peer_longest_read", "peer_longest_write", "peer_max_gap"):
                    s[label+"_"+key] = x[key]
            service.append(s)
    groups = dict(original=lambda r: r["group"] not in ("probe", "tail24"),
                  probe=lambda r: r["group"] == "probe", tail24=lambda r: r["group"] == "tail24",
                  all=lambda r: True)
    write_csv(OUT/"summary.csv", [summarize(mode, name, [r for r in rows if r["mode"] == mode and test(r)])
                                  for mode in MODES for name, test in groups.items()])
    write_csv(OUT/"storage.csv", list(storage()))
    write_csv(OUT/"service.csv", service)


if __name__ == "__main__":
    main()
