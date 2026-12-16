"""Cross-check B1/B2 replays, intervention costs, service and port requirements."""
from collections import Counter
import csv
import json
from statistics import median

from common.experiment import sha, write_csv
from study_ab_phase import DATA, workloads
from study_ab_issue import MODES as GROUPS
from study_ab_reserved import MODES as FANOUT

OUT = DATA/"ab_issue"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def storage():
    base, = [x for x in read(DATA/"ab_shared_tree/storage.csv") if x["mode"] == "direct_leaf"]
    supply = {r["mode"]: int(r["supply_bits"]) for r in read(DATA/"ab_phase/storage.csv")}
    for mode in GROUPS+FANOUT+("short_hops",):
        slots = int(base["slots"])
        control = int(base["control_bits"])
        before = supply["global" if mode == "reserved_global" else "ring9"]
        # The common double-entry root inlet is included on every path.
        # Existing root, branch, leaf and final input link all read double entries.
        mux = 256*(48+48+32+128+128)
        da = db = 0
        flight = 0
        if mode not in GROUPS:
            da, db = (3, 4) if mode in ("credit_minus1", "short_hops") else (4, 5)
            flight = 32*2+16*3-48*int(mode == "short_hops")
            slots = 48*2+flight+32*da+16*db
            # Inlet state, pipeline valid vector, tail and per-reader head plus count.
            control = 48*3+flight
            for n, readers, depth in ((32, 2, da), (16, 4, db)):
                ptr = (depth-1).bit_length()
                control += n*(ptr + readers*(ptr+depth.bit_length()))
            mux = 256*(48+64*(da+db-2))
        bits = before-256*int(base["slots"])-int(base["control_bits"])+256*slots+control
        yield dict(mode=mode, slots=slots, payload_KiB=slots/32, flight_rows=flight,
                   landing_a=da, landing_b=db, control_bits=control, supply_bits=bits,
                   supply_KiB=round(bits/8192, 5), read_mux2_bits=mux,
                   saved_vs_ring9_bits=supply["ring9"]-bits)


def summary(mode, group, rows):
    worst = max(rows, key=lambda r: float(r["window_change_pct"]))
    best = min(rows, key=lambda r: float(r["window_change_pct"]))
    delta = [int(r["delta_cycles"]) for r in rows]
    counters = ("held_local held_peer paired_issues solo_issues b_reads a_wait b_wait "
             "a_land_read2 b_land_read2 b_land_read3 b_land_read4 a_land_rw b_land_rw").split()
    return dict(mode=mode, group=group, cases=len(rows), same=sum(int(r["same_trace"]) for r in rows),
                shorter=sum(x < 0 for x in delta), equal=delta.count(0), longer=sum(x > 0 for x in delta),
                longer_all=sum(int(r["delta_all"]) > 0 for r in rows),
                median_pct=round(median(float(r["window_change_pct"]) for r in rows), 5),
                worst_pct=worst["window_change_pct"], worst=worst["group"]+"/"+worst["name"],
                best_pct=best["window_change_pct"], best=best["group"]+"/"+best["name"],
                **{k: sum(int(r.get(k) or 0) for r in rows) for k in counters})


def main():
    ref = {(r["group"], r["name"]): r for r in workloads()}
    combined = {}
    for name, modes in (("ab_issue", GROUPS), ("ab_reserved", FANOUT)):
        path = DATA/name
        meta = json.loads((path/"metadata.json").read_text())
        assert sha(path/"sweep.csv") == meta["sweep"]
        rows = read(path/"sweep.csv")
        assert Counter((r["group"], r["name"], r["mode"]) for r in rows) == Counter(
            (group, case, mode) for group, case in ref for mode in modes)
        for r in rows:
            combined[r["group"],r["name"],r["mode"]] = r
    probe = DATA/"ab_reserved"
    assert sha(probe/"hops.csv") == json.loads((probe/"hops.json").read_text())["hops"]
    hops = read(probe/"hops.csv")
    assert len(hops) == 15
    for r in hops:
        combined[r["group"],r["name"],r["mode"]] = r
    service = []
    for (group, case, mode), r in combined.items():
        baseline = ref[group, case]
        for key in ("m", "n", "steps", "count", "residence", "peer", "head_tiles",
                    "pause", "spec", "depths"):
            assert r[key] == baseline[key]
        assert int(r["delta_cycles"]) == int(r["cycles"])-int(baseline["cycles"])
        assert int(r["delta_all"]) == int(r["cycles_all"])-int(baseline["cycles_all"])
        if mode == "ring9":
            assert int(r["same_trace"]) and not int(r["delta_all"])
        if mode not in GROUPS:
            for side, latency, roots, copies in (("a", 2, 32, 2), ("b", 3, 16, 4)):
                def value(key):
                    return int(r[side+"_"+key])
                latency -= int(mode == "short_hops")
                depth = latency+2-int(mode == "credit_minus1")
                assert value("land_credit") <= depth and value("land_peak") <= roots*depth
                assert value("injected")*latency == value("root_cycles")
                assert value("land_releases") == value("injected")
                reads = [value("land_read"+str(i)) for i in range(1,copies+1)]
                assert value("land_rw") <= min(sum(reads), value("injected"))
                assert sum((i+1)*x for i,x in enumerate(reads)) <= value("delivered") <= copies*sum(reads)
        if r["peer"] == "none":
            continue
        s = dict(group=group, name=case, mode=mode, peer=r["peer"])
        for direction in ("reads", "writes"):
            s[direction+"_Bpc"] = round(4*int(r["peer_sent_"+direction])/int(r["cycles"]), 5)
        for key in ("peer_longest_read", "peer_longest_write", "peer_max_gap"):
            s[key] = r[key]
        service.append(s)
    assert sha(OUT/"spread.csv") == json.loads((OUT/"spread.json").read_text())["spread"]
    spread = read(OUT/"spread.csv")
    assert len(spread) == len({(r["group"], r["name"], r["mode"]) for r in spread}) == 42
    for r in spread:
        x = combined[r["group"],r["name"],r["mode"]]
        assert r["trace_sha256"] == x["trace_sha256"] and r["cycles"] == x["cycles"]
    groups = dict(original=lambda r: r["group"] not in ("probe", "tail24"),
                  probe=lambda r: r["group"] == "probe", tail24=lambda r: r["group"] == "tail24",
                  natural=lambda r: r["artificial_pause"] == "0",
                  paused=lambda r: r["artificial_pause"] == "1", all=lambda r: True)
    write_csv(OUT/"summary.csv", [summary(mode, name, [r for r in combined.values()
                                                      if r["mode"] == mode and test(r)])
                                  for mode in GROUPS+FANOUT for name, test in groups.items()])
    write_csv(OUT/"storage.csv", list(storage()))
    write_csv(OUT/"service.csv", service)


if __name__ == "__main__":
    main()
