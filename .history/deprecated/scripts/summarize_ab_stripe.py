"""Verify the C-stage trace archive, summarize slot lifetimes, stalls and storage."""
import base64
from collections import Counter, defaultdict
import csv
import hashlib
import json
from statistics import median
import zlib

from common.experiment import sha, write_csv
from study_ab_stripe import DATA, FULL, OUT, PROBE, jobs


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def storage():
    fields = {r["item"]: int(r["total_bits"]) for r in read(DATA/"ab_feasibility/fields.csv")
              if r["config"] == "base"}
    tree = {r["mode"]: r for r in read(DATA/"ab_issue/storage.csv")}
    register = next(int(r["register_data_bits"]) for r in read(DATA/"ab_b_register/storage.csv")
                    if r["mode"] == "parallel")
    panel = next(int(r["b_panel_bits"]) for r in read(DATA/"ab_b_rows/storage.csv")
                 if r["mode"] == "ring9")
    for mode in FULL+PROBE:
        direct = mode.startswith(("local", "cast"))
        cast = mode.startswith("cast")
        stages = int(mode[-1])
        block = stages*(1024 if direct else 2048)*8
        fanout = tree["reserved" if "_fixed" in mode else "ring9"]
        base = int(fanout["supply_bits"])
        # Retain all original block/control widths, even with fewer physical slots.
        # The ordered fill prefix is available from the existing committed fill count.
        physical = base-fields["block"]+block
        payload = 8*4*256 if direct else 0
        routing = sum(fields[k] for k in ("request_route","request_fifo","response_route",
                                          "response_fifo"))//2 if direct else 0
        age = fields["request_age"]*(direct+cast)//2
        bits = physical-payload-routing-age
        data = (block+fields["partition_a"]+panel+register+fields["smem_return"]
                +int(fanout["slots"])*256+8192-payload)
        yield dict(mode=mode, block_bits=block, keep_channels_bits=physical,
                   specialized_payload_bits=data, specialized_control_bits=bits-data,
                   keep_channels_KiB=round(physical/8192,5), omitted_a_payload=payload,
                   omitted_a_control=routing, omitted_age=age, specialized_bits=bits,
                   specialized_KiB=round(bits/8192,5), saved_bits=int(tree["ring9"]["supply_bits"])-bits)


def verify(ref, r, trace, depth=9):
    assert all(r[k] == trace[k] for k in ("group","name","mode","trace_sha256"))
    raw = zlib.decompress(base64.b64decode(trace["trace_zlib_base64"],validate=True))
    assert hashlib.sha256(raw).hexdigest() == r["trace_sha256"]
    issues, retired = [list(map(int, line.strip(",").split(","))) for line in raw.decode().splitlines()]
    n = {k: int(v) for k,v in r.items() if v.isdecimal()}
    assert max(issues) <= 64 and sum(issues) == n["total"]*n["m"]*n["n"]
    assert len(retired) == n["total"] and all(x<y for x,y in zip(retired,retired[1:]))
    assert retired[3]+1 == n["begin"] and retired[3+n["count"]]+1 == n["end"]
    assert n["cycles"]+n["begin"] == n["end"] and n["end"]+n["drain"] == n["cycles_all"]
    assert sum(issues[n["begin"]:n["end"]])*16 == n["products"]
    assert n["row_cycles"] == n["b_ready"]-n["b_spent"]+n["tag_cycles"]
    assert n["row_credit"] == max(n[f"credit_{i}"] for i in range(16)) <= depth == n["bank_depth"]
    assert n["row_blocked"] == sum(n[f"blocked_{i}"] for i in range(16))
    assert n["direct_writes"] == n["published"] == n["b_rows"] == 4*(n["b_reads"]-n["rereads"])
    assert n["a_rows"]+n["direct_a_rows"] == n["a_local_writes"] == 32*n["blocks"]
    assert n["source_banks_read"] == n["a_rows"]+n["b_reads"]
    assert n["source_banks_write"] == n["a_rows"]+n["b_rows"]//4
    assert n["dispatch_sum"] <= n["grant_sum"] <= n["block_cycles"]
    assert n["first_ready_sum"] <= n["grant_sum"] and n["loaded_sum"] <= n["block_cycles"]
    assert n["lease_min"]*n["blocks"] <= n["block_cycles"] <= n["lease_max"]*n["blocks"]
    if r["mode"].startswith("cast"):
        assert not (n["comparisons"] or n["age_updates"] or n["rereads"])
        assert n["four"] == n["b_reads"] and n["source_peak"] <= 2
    if r["mode"].startswith(("cast","local")):
        assert not (n["a_rows"] or n["a_request_credit"] or n["a_credit"])
    for k in ("m","n","steps","count","head_tiles","peer","residence","spec","pause"):
        assert ref[k] == r[k]
    assert r["depths"] == r["mode"][-1]+",3,3,16,4,4"
    assert int(r["delta_cycles"]) == n["cycles"]-int(ref["cycles"])
    assert int(r["delta_all"]) == n["cycles_all"]-int(ref["cycles_all"])
    assert n["same_trace"] == (ref["trace_sha256"] == r["trace_sha256"])


def summary(mode, group, rows):
    worst = max(rows, key=lambda r: float(r["window_change_pct"]))
    best = min(rows, key=lambda r: float(r["window_change_pct"]))
    delta = [int(r["delta_cycles"]) for r in rows]
    totals = ("blocks block_cycles lease_over32 early_dispatch early_grant source_wait a_reserve_wait "
              "cast_held bank_wait b_reads rereads four row_blocked comparisons age_updates").split()
    peaks = ("lease_max row_credit source_peak fill_peak a_alloc_peak a_read_peak a_read_bank_peak "
             "a_write_peak a_write_bank_peak block_peak_bytes").split()
    return dict(mode=mode, group=group, cases=len(rows), same=sum(int(r["same_trace"]) for r in rows),
                shorter=sum(x<0 for x in delta), equal=delta.count(0), longer=sum(x>0 for x in delta),
                longer_all=sum(int(r["delta_all"])>0 for r in rows),
                median_pct=round(median(float(r["window_change_pct"]) for r in rows),5),
                worst_pct=worst["window_change_pct"], worst=worst["group"]+"/"+worst["name"],
                best_pct=best["window_change_pct"], best=best["group"]+"/"+best["name"],
                **{k:sum(int(r[k]) for r in rows) for k in totals},
                **{k:max(int(r[k]) for r in rows) for k in peaks})


def leases(index):
    meta = json.loads((OUT/"leases.json").read_text())
    assert sha(OUT/"leases.csv") == meta["leases"]
    samples = defaultdict(list)
    for r in read(OUT/"leases.csv"):
        samples[r["name"],r["mode"]].append({k:int(v) for k,v in r.items() if v.isdecimal()})
    assert sum(map(len,samples.values())) == meta["rows"] and len(samples) == len(meta["cases"])
    for trial in meta["cases"]:
        key = (trial["name"], trial["mode"])
        r = index["control", *key]
        rows = samples[key]
        assert r["trace_sha256"] == trial["trace_sha256"]
        assert len(rows) == trial["blocks"] == int(r["blocks"])
        assert sum(x["lease"] for x in rows) == int(r["block_cycles"])
        for x in rows:
            assert x["release"] == max(x["a_last"],x["b_last"]) == x["start"]+x["lease"]
        inner = [x for x in rows if x["inner"]]
        assert inner
        def mean(k):
            return round(sum(x[k]-x["start"] for x in inner)/len(inner),4)
        yield dict(name=key[0],mode=key[1],blocks=len(inner),dispatch=mean("dispatch"),
                   first_ready=mean("ready"),loaded=mean("loaded"),grant=mean("first"),
                   a_last=mean("a_last"),b_last=mean("b_last"),lease=mean("release"),
                   minimum=min(x["lease"] for x in inner),maximum=max(x["lease"] for x in inner),
                   a_later=sum(x["a_last"]>x["b_last"] for x in inner),
                   b_later=sum(x["a_last"]<x["b_last"] for x in inner),
                   quad=sum(x["b_ingress_quad"] for x in inner),
                   histogram=" ".join(f"{k}={n}" for k,n in sorted(Counter(x["lease"] for x in inner).items())))


def row_comparisons(index, meta):
    spec = json.loads((OUT/"rows.json").read_text())
    assert spec["results"] == sha(OUT/"rows.csv")
    assert spec["sweep"] == meta["sweep"] and spec["baseline"] == meta["executable"]
    targets = {(key, d) for key,r in index.items() if int(r["row_blocked"]) for d in (10,11)}
    assert len(targets) == spec["rows"]
    samples = defaultdict(list)
    for r in read(OUT/"rows.csv"):
        key = (r["group"],r["name"],r["mode"])
        d = int(r["bank_depth"])
        targets.remove((key,d))
        ref = index[key]
        assert r["base_trace"] == ref["trace_sha256"]
        assert r["base_cycles"] == ref["cycles"] and r["base_row_blocked"] == ref["row_blocked"]
        verify(ref,r,r,d)
        if d == 11:
            assert not int(r["row_blocked"])
        samples[r["mode"],d].append(r)
    assert not targets
    for (mode,d),rows in sorted(samples.items()):
        yield dict(mode=mode,depth=d,cases=len(rows),extra_KiB=(d-9)/2,
                   base_blocked=sum(int(r["base_row_blocked"]) for r in rows),
                   blocked=sum(int(r["row_blocked"]) for r in rows),
                   peak=max(int(r["row_credit"]) for r in rows),
                   same=sum(int(r["same_trace"]) for r in rows),
                   shorter=sum(int(r["delta_cycles"])<0 for r in rows),
                   longer=sum(int(r["delta_cycles"])>0 for r in rows),
                   different_all=sum(int(r["delta_all"])!=0 for r in rows),
                   changed_service=sum(any(r[k]!=index[r["group"],r["name"],mode][k]
                                           for k in ("peer_sent_reads","peer_sent_writes",
                                                     "peer_max_gap","peer_longest_read",
                                                     "peer_longest_write")) for r in rows))


def paired(index):
    for a,b in (("whole2","first2"),("first2","announce2"),("announce2","bfirst2"),
                ("bfirst2","local2"),("local3","local2"),("local2","cast2"),
                ("cast3","cast2"),("cast2","cast_fixed2"),("cast_fixed3","cast_fixed2")):
        common = [(k[:2],x,index[*k[:2],b]) for k,x in index.items()
                  if k[2]==a and (*k[:2],b) in index]
        for label,flag in (("all",None),("natural","0"),("paused","1")):
            pairs = [(k,x,y) for k,x,y in common if flag is None or x["artificial_pause"]==flag]
            delta = [int(y["cycles"])-int(x["cycles"]) for k,x,y in pairs]
            change = [100*d/int(x["cycles"]) for d,(k,x,y) in zip(delta,pairs)]
            i = change.index(max(change))
            yield dict(before=a,after=b,group=label,cases=len(pairs),shorter=sum(d<0 for d in delta),
                       equal=delta.count(0),longer=sum(d>0 for d in delta),
                       worst="/".join(pairs[i][0]),worst_pct=round(change[i],5),
                       before_reads=sum(int(x["b_reads"]) for k,x,y in pairs),
                       after_reads=sum(int(y["b_reads"]) for k,x,y in pairs))


def main():
    meta = json.loads((OUT/"metadata.json").read_text())
    for key in ("sweep","traces"):
        assert sha(OUT/(key+".csv")) == meta[key]
    sweep,traces = read(OUT/"sweep.csv"), read(OUT/"traces.csv")
    index, service = {}, []
    for (ref,mode), r, trace in zip(jobs(),sweep,traces,strict=True):
        key = ref["group"],ref["name"],mode
        assert key == (r["group"],r["name"],r["mode"]) and key not in index
        verify(ref,r,trace)
        index[key] = r
        if r["peer"] != "none":
            s = dict(group=r["group"], name=r["name"], mode=mode, peer=r["peer"])
            for d in ("reads","writes"):
                s[d+"_Bpc"] = round(4*int(r["peer_sent_"+d])/int(r["cycles"]),5)
            for k in ("peer_longest_read","peer_longest_write","peer_max_gap"):
                s[k] = r[k]
            service.append(s)
    assert len(index) == meta["rows"]
    groups = dict(original=lambda r: r["group"] not in ("probe","tail24"),
                  probe=lambda r:r["group"]=="probe",tail24=lambda r:r["group"]=="tail24",
                  natural=lambda r:r["artificial_pause"]=="0",
                  paused=lambda r:r["artificial_pause"]=="1",all=lambda r:True)
    write_csv(OUT/"summary.csv",[summary(mode,name,[r for r in sweep if r["mode"]==mode and test(r)])
                                  for mode in FULL for name,test in groups.items()])
    write_csv(OUT/"control.csv",[summary(mode,"selected", [r for r in sweep if r["mode"]==mode])
                                  for mode in PROBE])
    write_csv(OUT/"storage.csv",list(storage()))
    write_csv(OUT/"service.csv",service)
    write_csv(OUT/"lease_summary.csv",list(leases(index)))
    write_csv(OUT/"pairs.csv",list(paired(index)))
    write_csv(OUT/"row_summary.csv",list(row_comparisons(index,meta)))


if __name__ == "__main__":
    main()
