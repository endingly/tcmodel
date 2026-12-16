"""Replay SS and TS under the same peer traffic, shape and pause patterns."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import zlib

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_stripe import DATA, DRIVERS as BASE_DRIVERS, INPUTS as BASE_INPUTS, measure, workloads

OUT = DATA/"ab_tmem_a"
BASE = DATA/"ab_stripe/sweep.csv"
INPUTS = (*BASE_INPUTS, BASE)
DRIVERS = (*BASE_DRIVERS, Path(__file__).resolve())
FULL = ("r/cast", "t/bfirst", "t/local", "t/cast", "t/cast_fixed", "st/cast", "c/cast")
EXTRA = ("r/bfirst", "r/local", "r/cast_fixed", "st/bfirst", "c/bfirst", "c/cast_fixed",
         "cs/cast", "ts/cast", "cast")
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
        if key in SELECT and r["steps"]=="4":
            yield base,"tsct/cast"
            yield base,"tsct/bfirst"


def run(exe,ref,mode):
    raw = bytearray()
    r = measure(exe,ref,mode,capture=raw)
    r["base_cycles"]=ref["cycles"]
    r["base_all"]=ref["cycles_all"]
    r["artificial_pause"]=ref["artificial_pause"]
    if mode=="cast":
        assert r["same_trace"] and not r["delta_all"]
    else:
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
    cache=ROOT/"out/ab_tmem_a/cache"/source/binary
    cache.mkdir(parents=True,exist_ok=True)
    jobs=list(tasks())
    assert len(jobs)==185*len(FULL)+len(SELECT)*len(EXTRA)+10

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
    write_csv(OUT/"sweep.csv",rows)
    write_csv(OUT/"traces.csv",traces)
    meta=dict(rows=len(rows),source=source,executable=binary,
              inputs={str(p.relative_to(ROOT)):sha(p) for p in INPUTS},
              sweep=sha(OUT/"sweep.csv"),traces=sha(OUT/"traces.csv"))
    (OUT/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta)


if __name__=="__main__":
    main()
