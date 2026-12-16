"""Validate D-stage per-cycle traces, compute paired effects and account for the added port."""
import base64
from collections import defaultdict
import csv
import hashlib
import json
from statistics import median
import zlib

from common.experiment import sha, write_csv
from study_ab_tmem_a import DATA, FULL, OUT, tasks


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify_timeline(r, t):
    raw=zlib.decompress(base64.b64decode(t["trace_zlib_base64"],validate=True))
    assert t["trace_sha256"]==r["trace_sha256"]==hashlib.sha256(raw).hexdigest()
    issue,retired=[list(map(int,line.strip(",").split(","))) for line in raw.decode().splitlines()]
    n={k:int(v) for k,v in r.items() if str(v).isdecimal()}
    assert len(retired)==n["total"] and all(x<y for x,y in zip(retired,retired[1:]))
    assert retired[3]+1==n["begin"] and retired[n["count"]+3]+1==n["end"]
    assert n["cycles"]==n["end"]-n["begin"] and n["cycles_all"]==n["end"]+n["drain"]
    assert sum(issue[n["begin"]:n["end"]])*16==n["products"] and min(issue)>=0 and max(issue)<=64
    assert sum(issue)==n["m"]*n["n"]*n["total"] and retired[-1]<n["cycles_all"]
    assert n["peak_slots"]<=2 and n["peak_tmem"]<=262144 and n["peak_smem"]<=262144
    assert n["b_rows"]==n["published"]==n["direct_writes"]==4*(n["b_reads"]-n["rereads"])
    return n


def verify_trace(r, t):
    n=verify_timeline(r,t)
    if r["mode"]=="cast":
        assert n["same_trace"]
        return
    pattern,path=r["mode"].split("/")
    ts=sum(pattern[i%len(pattern)] in "tc" for i in range(n["total"]))
    cp=sum(pattern[i%len(pattern)]=="c" for i in range(n["total"]))
    strips=(n["n"]+31)//32
    assert n["ta_resident"]+cp==ts and n["ta_copied"]==cp
    assert n["ta_reads"]==n["ta_returns"]==ts*n["m"]*strips*8
    assert n["ta_writes"]==n["ta_acks"]==cp*n["m"]*8
    assert n["ta_smem_all"]==(n["total"]-ts)*n["m"]*strips*8+n["total"]*n["m"]*n["n"]//4+n["ta_writes"]
    assert n["ta_a_before_b"]+n["ta_b_before_a"]+n["ta_simultaneous"]==n["ta_reads"]//256
    assert n["ta_peak_rows"]<=n.get("rows",4) and n["ta_peak_copy_reserved"]<=n.get("depth",16)
    assert n["ta_peak_delivered"]<=4 and n["row_credit"]<=9 and n["a_write_bank_peak"]<=1
    assert n["source_peak"]<=8 and n["fill_peak"]<=8 and n["a_read_bank_peak"]<=2
    if path.startswith("cast"):
        assert not n["rereads"] and n["source_peak"]<=2
    if path=="bfirst":
        assert not n["ta_local_wait"] and not n["direct_a_rows"]
    else:
        assert not n["ta_shared_wait"] and not n["a_rows"]


def pair(before,after,group,rows):
    changes=[int(b["cycles"])-int(a["cycles"]) for a,b in rows]
    percentages=[100*d/int(a["cycles"]) for d,(a,b) in zip(changes,rows)]
    i=percentages.index(max(percentages))
    worst=rows[i][0]
    return dict(before=before,after=after,group=group,cases=len(rows),
                shorter=sum(d<0 for d in changes),equal=changes.count(0),longer=sum(d>0 for d in changes),
                median_pct=round(median(percentages),5),worst_pct=round(max(percentages),5),
                worst=worst["group"]+"/"+worst["name"],best_pct=round(min(percentages),5),
                longer_all=sum(int(b["cycles_all"])>int(a["cycles_all"]) for a,b in rows))


def pairs(index):
    comparisons=[("SS",m) for m in FULL]+[
        ("r/cast","t/cast"),("t/bfirst","t/local"),("t/local","t/cast"),
        ("t/cast","t/cast_fixed"),("t/cast","c/cast"),("r/cast","st/cast"),
        ("r/bfirst","t/bfirst"),("r/local","t/local"),("r/cast_fixed","t/cast_fixed")]
    for a,b in comparisons:
        common=[(x[a],x[b]) for x in index.values() if a in x and b in x]
        for label,fun in (("all",lambda r:True),("natural",lambda r:r["artificial_pause"]=="0"),
                          ("paused",lambda r:r["artificial_pause"]=="1"),
                          ("tail24",lambda r:r["group"]=="tail24"),
                          ("peer",lambda r:r["peer"] in ("fixed","load"))):
            rows=[(x,y) for x,y in common if fun(x)]
            if rows:
                yield pair(a,b,label,rows)


def storage():
    tree={r["mode"]:r for r in read(DATA/"ab_stripe/storage.csv")}
    for depth,lines in ((16,4),(16,2),(16,8),(8,4)):
        # Local address is 5 lane + 9 column bits. Read route is log2(lines) + 3 pair bits.
        # Write route is slot + 10-bit element index. Owner uses a live command reference.
        d=(depth-1).bit_length()
        l=(lines-1).bit_length()
        r,w=3+l,11
        link_payload=4*depth*3*32
        link_control=4*depth*(4*14+2*(r+w)+2)+16*(3*d+1)
        # Candidate and flight share a compact ordered table. Each entry keeps
        # a data word and three state bits (unused, waiting, or flight progress).
        pending_payload=4*depth*2*32
        pending_control=4*depth*(2*(14+1+3)+r+w)
        row_payload=4*lines*256
        row_control=4*lines*(8+1+3)+4*(2*l+1+d+1)
        # Two source blocks, two command descriptors, four partition RR states,
        # copy flag in SMEM request/pending/return, and 16 parked chains.
        misc=2*(4*8+4)+2*(2+4+1+1+11+11)+4*(32*2+4)+3*128+16*6
        payload=link_payload+pending_payload+row_payload
        control=link_control+pending_control+row_control+misc
        for key in ("bfirst2","local2","cast2","cast_fixed2"):
            base=tree[key]
            bits=int(base["specialized_bits"])+payload+control
            yield dict(feed=key,depth=depth,lines=lines,link_data=link_payload,link_control=link_control,
                       pending_data=pending_payload,pending_control=pending_control,row_data=row_payload,
                       row_control=row_control,misc_control=misc,extra_data=payload,extra_control=control,
                       extra_KiB=round((payload+control)/8192,5),specialized_bits=bits,
                       specialized_KiB=round(bits/8192,5),
                       keep_channels_KiB=round((int(base["keep_channels_bits"])+payload+control)/8192,5))


def checks(index,study,baseline):
    meta=json.loads((OUT/(study+".json")).read_text())
    path=OUT/(study+".csv")
    data=read(path)
    assert len(data)==meta["rows"] and sha(path)==meta[study]
    seen=set()
    for r in data:
        verify_trace(r,r)
        ref=index["control",r["name"]][r["mode"]]
        key=r["name"],r["mode"],r["variant"]
        assert key not in seen
        seen.add(key)
        if r["variant"]==baseline:
            for k in set(r)&set(ref):
                assert r[k]==ref[k],(key,k,r[k],ref[k])
        yield dict(name=r["name"],mode=r["mode"],variant=r["variant"],base=ref["cycles"],
                   cycles=r["cycles"],delta=int(r["cycles"])-int(ref["cycles"]),
                   delta_all=int(r["cycles_all"])-int(ref["cycles_all"]),
                   **{k:v for k,v in r.items() if k.startswith(("ta_","peer_"))})


def main():
    meta=json.loads((OUT/"metadata.json").read_text())
    for key in ("sweep","traces"):
        assert sha(OUT/(key+".csv"))==meta[key]
    index=defaultdict(dict)
    service=[]
    sweep=read(OUT/"sweep.csv")
    assert len(sweep)==meta["rows"]
    for (ref,mode),r,t in zip(tasks(),sweep,read(OUT/"traces.csv"),strict=True):
        key=ref["group"],ref["name"]
        assert mode not in index[key] and all(t[k]==r[k] for k in ("group","name","mode"))
        assert (*key,mode)==(r["group"],r["name"],r["mode"])
        verify_trace(r,t)
        for k in ("m","n","steps","peer","count","depths","residence","spec","pause","head_tiles"):
            assert r[k]==ref[k]
        assert int(r["delta_cycles"])==int(r["cycles"])-int(ref["cycles"])
        assert int(r["delta_all"])==int(r["cycles_all"])-int(ref["cycles_all"])
        assert int(r["same_trace"])==(r["trace_sha256"]==ref["trace_sha256"])
        index[key]["SS"]=ref
        index[key][mode]=r
        if r["peer"]!="none":
            out={k:r[k] for k in ("group","name","mode","peer","cycles","peer_longest_read",
                                   "peer_longest_write","peer_max_gap","ta_max_gap","ta_lost","ta_wait")}
            for k in ("reads","writes"):
                out[k+"_Bpc"]=round(4*int(r["peer_sent_"+k])/int(r["cycles"]),5)
                out["base_"+k+"_Bpc"]=round(4*int(ref["peer_sent_"+k])/int(ref["cycles"]),5)
            service.append(out)
    write_csv(OUT/"summary.csv",list(pairs(index)))
    write_csv(OUT/"storage.csv",list(storage()))
    write_csv(OUT/"service.csv",service)
    counts=[]
    for mode in FULL:
        rows=[x[mode] for x in index.values()]
        totals="ta_reads ta_writes ta_lost ta_wait ta_shared_wait ta_local_wait ta_a_before_b ta_b_before_a ta_simultaneous ta_copy_wait ta_reserve_wait ta_response_wait ta_ready_wait ta_window_wait ta_request_wait ta_producer_wait ta_reordered ta_cd_wait rereads row_blocked".split()
        peaks="ta_max_gap ta_max_latency ta_maximum_skew ta_peak_rows ta_peak_delivered fill_peak a_write_peak source_peak peak_tmem peak_smem".split()
        counts.append(dict(mode=mode,**{k:sum(int(r[k]) for r in rows) for k in totals},
                           **{k:max(int(r[k]) for r in rows) for k in peaks}))
    write_csv(OUT/"counts.csv",counts)
    order=json.loads((OUT/"order.json").read_text())
    assert sha(OUT/"order.csv")==order["order"] and order["executable"]==meta["executable"]
    trials=read(OUT/"order.csv")
    assert len(trials)==order["rows"]==40 and any(int(r["ta_a_before_b"]) for r in trials)
    for r in trials:
        verify_trace(r,r)
    for probe,baseline in (("copy","ordered"),("limits","control")):
        write_csv(OUT/(probe+"_summary.csv"),list(checks(index,probe,baseline)))


if __name__=="__main__":
    main()
