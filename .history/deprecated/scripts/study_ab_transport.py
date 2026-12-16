"""Replay resident, A/B ingress and full Global traffic on matched commands."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import zlib

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_stripe import DATA, DRIVERS as BASE_DRIVERS, INPUTS as BASE_INPUTS, measure, workloads

OUT = DATA/"ab_transport"
BASE = DATA/"ab_stripe/sweep.csv"
INPUTS = (*BASE_INPUTS, BASE)
DRIVERS = (*BASE_DRIVERS, Path(__file__).resolve())
FULL = ("cast", "a128,64,64:cast", "f128,64,64:cast")
EXTRA = tuple(kind+param+":"+path for kind in "af"
              for param,path in [("32,64,64","cast"), ("64,64,64","cast"),
                                 ("128,0,64","cast"), ("128,64,16","cast"),
                                 ("128,64,64","c/cast"), ("128,64,64","sc/cast_fixed"),
                                 ("128,64,64","cast_fixed")]) + ("a128,64,64:t/cast",)
SELECT = {("control",n) for n in ("long","wide","single8","n8","tail","n136","mixed","load",
                                    "stress","fixed","short","early")} | {
    ("tail24","m128n248"), ("boundary","b_fork_13"), ("probe","27_1_0"), ("head","m128")}


def tasks():
    with BASE.open() as f:
        ss = {(r["group"],r["name"]):r for r in csv.DictReader(f) if r["mode"]=="cast2"}
    cases = list(workloads())
    assert len(ss)==len(cases)==185
    for r in cases:
        key = r["group"],r["name"]
        base = ss[key]
        assert all(r[k]==base[k] for k in "m n steps count head_tiles spec pause peer residence".split())
        for mode in (FULL+EXTRA if key in SELECT else FULL):
            yield base,mode
        if key in {("control","n8"),("control","tail"),("control","single8")}:
            for kind in "af":
                yield base,kind+"32,80,1:c/cast"
        if key==("control","wide"):
            for steps in (4,8,16):
                # Warm-up stays at 4 retired commands, also for windows inside a chain.
                spec=dict(base,name=f"chain{steps}",group="long_chain",steps=str(steps),count="32")
                for mode in FULL:
                    yield spec,mode


def run(exe,ref,mode):
    raw = bytearray()
    r = measure(exe,ref,mode,capture=raw)
    r["base_cycles"]=ref["cycles"]
    r["base_all"]=ref["cycles_all"]
    r["artificial_pause"]=ref["artificial_pause"]
    if ref["group"]=="long_chain":
        for k in ("base_cycles","base_all","delta_cycles","delta_all","same_trace"):
            r[k]=""
    elif mode=="cast":
        assert r["same_trace"] and not r["delta_all"]
    elif "/" in mode:
        assert int(r["ta_returns"])==int(r["ta_reads"])
        assert int(r["ta_acks"])==int(r["ta_writes"])
    trace = {k:r[k] for k in ("group","name","mode","trace_sha256")}
    trace["trace_zlib_base64"]=base64.b64encode(zlib.compress(raw,9)).decode()
    return r,trace


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build",type=Path,default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--jobs",type=int,default=26)
    args=ap.parse_args()
    exe=args.build/"model/cmodel/tcgen05_chain_head_study"
    source,binary=fingerprint(*DRIVERS,*INPUTS),sha(exe)
    cache=ROOT/"out/ab_transport/cache"/source/binary
    cache.mkdir(parents=True,exist_ok=True)
    jobs=list(tasks())
    assert len(jobs)==185*len(FULL)+len(SELECT)*len(EXTRA)+15

    def cached(i):
        path=cache/f"{i}.json"
        if path.exists():
            return json.loads(path.read_text())
        result=run(exe,*jobs[i])
        tmp=path.with_suffix(".part")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        return result

    results=[None]*len(jobs)
    order=sorted(range(len(jobs)),key=lambda i:-int(jobs[i][0]["cycles_all"]))
    errors=[]
    with ThreadPoolExecutor(args.jobs) as pool:
        pending={pool.submit(cached,i):i for i in order}
        for n,f in enumerate(as_completed(pending),1):
            i=pending[f]
            ref,mode=jobs[i]
            try:
                results[i]=f.result()
            except Exception as exc:
                errors.append((ref["group"],ref["name"],mode,str(exc)))
                print("FAILED",errors[-1],flush=True)
                continue
            if ref["group"]=="control":
                r=results[i][0]
                print(ref["name"],mode,r["cycles"],r["peak_tmem"],flush=True)
            if n%25==0:
                print(n,"/",len(jobs),flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} failed")
    assert fingerprint(*DRIVERS,*INPUTS)==source and binary==sha(exe)
    OUT.mkdir(exist_ok=True,parents=True)
    rows,traces=zip(*results)
    base={r["name"]:r for r in rows if r["group"]=="long_chain" and r["mode"]=="cast"}
    for r in rows:
        if r["group"]=="long_chain":
            b=base[r["name"]]
            r.update(base_cycles=b["cycles"], base_all=b["cycles_all"],
                     delta_cycles=r["cycles"]-b["cycles"],delta_all=int(r["cycles_all"])-int(b["cycles_all"]),
                     same_trace=int(r["trace_sha256"]==b["trace_sha256"]))
    write_csv(OUT/"sweep.csv",rows)
    write_csv(OUT/"traces.csv",traces)
    meta=dict(rows=len(rows),source=source,executable=binary,
              inputs={str(p.relative_to(ROOT)):sha(p) for p in INPUTS},
              sweep=sha(OUT/"sweep.csv"),traces=sha(OUT/"traces.csv"))
    (OUT/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta)


if __name__=="__main__":
    main()
