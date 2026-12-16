"""Audit E traffic, recompute three timing scopes and price transport separately."""
from collections import defaultdict
import json
from statistics import median

from common.experiment import ROOT, sha, write_csv
from study_ab_transport import OUT, FULL, tasks
from summarize_ab_tmem_a import read, verify_trace, verify_timeline, pair


def verify(r, trace, ref, mode, base):
    for k in "group name mode trace_sha256".split():
        assert trace[k] == r[k]
    assert r["mode"] == mode
    for k in "group name m n steps count residence peer head_tiles pause depths spec".split():
        assert r[k] == ref[k]
    n = {k:int(v) for k,v in r.items() if v.isdecimal()}
    m,cols,total,steps = (n[k] for k in ("m","n","total","steps"))
    assert total % steps == 0 and n["retired"] == n["count"]
    assert n["peak_stages"] <= 2 and n["row_credit"] <= 9 and n["a_write_bank_peak"] <= 1
    for field,work,time in (("issue",3*n["products"],n["cycles"]),
                            ("retire",48*m*cols*n["count"],n["cycles"]),
                            ("whole",48*m*cols*total,n["cycles_all"])):
        assert float(r[field+"_gflops"]) == round(work/time,4)
    for field,delta in (("cycles","delta_cycles"),("cycles_all","delta_all")):
        assert int(r[delta]) == n[field]-int(base[field])
    assert n["same_trace"] == (r["trace_sha256"] == base["trace_sha256"])
    if r["peer"] in ("fixed","load"):
        assert min(n["peer_reads"],n["peer_writes"]) > 0
    if mode == "cast":
        assert not r["io_ab"] and r["trace_sha256"] == base["trace_sha256"]
        verify_trace(r,trace)
        return
    config,path = mode.split(":")
    width,latency,cap = map(int,config[1:].split(","))
    # D checks both common timelines and source-specific accounting. Pure SS
    # has no A port. Its trace must match its own digest, not the resident run.
    if "/" in path:
        verify_trace(dict(r,mode=path),trace)
    else:
        verify_timeline(r,trace)
    is_full = config.startswith("f")
    resident = n.get("ta_resident",0)
    copied = n.get("ta_copied",0)
    assert not (is_full and resident)
    ab = 8*(m*(total-resident)+cols*total)
    cd = m*cols*(total//steps) if is_full else 0
    assert n["io_ab"] == n["io_ab_ack"] == n["io_smem_writes"] == ab
    assert n["io_c"] == n["io_c_ack"] == n["io_dma_writes"] == cd
    assert n["io_d"] == n["io_d_ack"] == n["io_dma_reads"] == cd
    smem = 8*m*((cols+31)//32)*(total-resident-copied) + 8*m*copied + m*cols*total//4
    assert n["io_smem_reads"] == smem and smem+ab <= 32*n["cycles_all"]
    assert 0 < n["io_peak"] <= cap and n["io_peak_gather"] <= 8*is_full
    ticks = 128//width
    packets = (ab+2*cd)//32
    assert n["io_busy"] == packets*ticks
    # A freed entry becomes visible one cycle after completion.
    rounds,tail = divmod(packets-1,cap)
    last = rounds*max(cap*ticks,latency+ticks+1)+tail*ticks
    assert n["cycles_all"] >= last+ticks+latency
    window = sum(n["io_"+k+"_window"] for k in ("ab","c","d"))
    assert n["io_busy_window"]*width == 4*window
    assert n["io_busy_window"] <= n["cycles"]+ticks-1
    assert n["smem"]+n["io_smem_writes_window"] <= 32*n["cycles"]
    return dict(group=r["group"],name=r["name"],mode=mode,steps=steps,
                issue=r["issue_gflops"],retire=r["retire_gflops"],whole=r["whole_gflops"],
                global_bytes=4*(ab+2*cd),window_bytes=4*window,
                bandwidth_floor=packets*ticks,credit_floor=last+ticks+latency,
                smem_floor=(smem+ab+31)//32,dp_floor=(m*cols*total+63)//64,
                cycles_all=n["cycles_all"],cycles=n["cycles"],
                busy_pct=round(100*n["io_busy"]/n["cycles_all"],4),
                smem_pct=round(100*(smem+ab)/(32*n["cycles_all"]),4),
                dma_gap=n["io_dma_gap"],dma_lost=n["io_dma_lost"],
                peer_read_Bpc=round(4*n["peer_reads"]/n["cycles"],4),
                peer_write_Bpc=round(4*n["peer_writes"]/n["cycles"],4),
                peer_max_read=n["peer_longest_read"],peer_max_write=n["peer_longest_write"])


def storage():
    # Compact counters assume that a command slot is released only after all
    # its responses. Include full address and value even on write responses.
    for full in (False,True):
        for cap in (1,16,64):
            out = {}
            def add(key,count,data,control):
                out[key+"_payload"] = count*data
                out[key+"_control"] = count*control
            add("smem_links",2*128,32,16+1+12)
            add("smem_pending",128,32,16+1+12+3)
            add("smem_ptr",3,0,7+8)
            add("descriptor",2,0,2*12+full*4*16)
            add("flight",cap,1024*full,1+2+10+13)
            add("service",1,0,(cap-1).bit_length()+cap.bit_length()+3)
            if full:
                add("gather",8,1024,32+1+10)
                add("gather_ptr",1,0,3+4)
                add("cd_links",4*16,3*32,4*(14+1+15))
                add("cd_pending",4*16,2*32,2*(14+1+15+3))
                add("cd_ptr",4*4,0,4+5)
                # Conservative full arbiter state even if some already exists.
                add("arbiter",4,0,32*2*4+4*3)
            data = sum(v for k,v in out.items() if k.endswith("payload"))
            control = sum(v for k,v in out.items() if k.endswith("control"))
            yield dict(scope="full" if full else "operands",credits=cap,**out,
                       payload=data,control=control,extra_KiB=round((data+control)/8192,5))


def chains(groups):
    for key in [("control","long"),("control","short"),
                *(("long_chain","chain"+str(steps)) for steps in (4,8,16))]:
        resident,ingress,full = (groups[key][m] for m in FULL)
        steps,count = int(full["steps"]),int(full["count"])
        chains = count//steps
        assert all(r["m"]=="128" and r["n"]=="256" and r["peer"]=="none"
                   and not int(r["head_tiles"]) and not int(r["artificial_pause"])
                   for r in (resident,ingress,full))
        # Check the exact window traffic before amortising its cost over chains.
        assert int(full["io_ab_window"]) == int(ingress["io_ab_window"]) == 3072*count
        assert int(full["io_c_window"]) == int(full["io_d_window"]) == 32768*chains
        assert int(full["io_dma_reads_window"]) == int(full["io_dma_writes_window"]) == 32768*chains
        yield dict(name=key[1],steps=steps,count=count,chains=chains,
                   resident_cycles=resident["cycles"],ab_cycles=ingress["cycles"],
                   full_cycles=full["cycles"],extra_per_chain=(int(full["cycles"])-int(ingress["cycles"]))/chains,
                   full_total=full["total"],full_all=full["cycles_all"],
                   full_issue=full["issue_gflops"],full_retire=full["retire_gflops"],
                   full_whole=full["whole_gflops"])


def main():
    meta = json.loads((OUT/"metadata.json").read_text())
    for filename,digest in meta["inputs"].items():
        assert sha(ROOT/filename) == digest
    for key in ("sweep","traces"):
        assert sha(OUT/(key+".csv")) == meta[key]
    rows = read(OUT/"sweep.csv")
    traces = read(OUT/"traces.csv")
    assert len(rows) == len(traces) == meta["rows"] == 810
    groups = defaultdict(dict)
    service = []
    for (ref,mode),r,t in zip(tasks(),rows,traces,strict=True):
        key = r["group"],r["name"]
        assert mode not in groups[key]
        groups[key][mode] = r
        base = groups[key]["cast"] if key[0] == "long_chain" else ref
        item = verify(r,t,ref,mode,base)
        if item:
            service.append(item)
    assert len(groups) == 188
    summary = []
    for before,after in ((FULL[0],FULL[1]),(FULL[0],FULL[2]),(FULL[1],FULL[2])):
        for label,pred in (("all",lambda r:True),
                           ("original",lambda r:r["group"] not in ("probe","tail24")),
                           ("probe",lambda r:r["group"]=="probe"),
                           ("natural",lambda r:r["artificial_pause"]=="0"),
                           ("pressure",lambda r:r["artificial_pause"]=="1"),
                           ("tail24",lambda r:r["group"]=="tail24"),
                           ("peer",lambda r:r["peer"] in ("load","fixed"))):
            matches = [(g[before],g[after]) for (group,_),g in groups.items()
                       if group!="long_chain" and pred(g[before])]
            entry = pair(before,after,label,matches)
            entry["median_whole_pct"] = round(100*median(float(y["whole_gflops"])/
                                                         float(x["whole_gflops"])-1 for x,y in matches),5)
            summary.append(entry)
    write_csv(OUT/"chains.csv",list(chains(groups)))
    write_csv(OUT/"service.csv",service)
    write_csv(OUT/"summary.csv",summary)
    write_csv(OUT/"storage.csv",list(storage()))
    print("verified",len(rows),"timelines,",len(service),"timed transfers")


if __name__ == "__main__":
    main()
