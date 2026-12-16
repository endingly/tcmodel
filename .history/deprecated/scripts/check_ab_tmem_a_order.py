"""Find natural order inversions when SS and TS alternate across blocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_tmem_a import DRIVERS, INPUTS, OUT, run, tasks


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build",type=Path,default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--jobs",type=int,default=3)
    opts=ap.parse_args()
    files=(*DRIVERS,*INPUTS,Path(__file__).resolve())
    source=fingerprint(*files)
    exe=opts.build/"model/cmodel/tcgen05_chain_head_study"
    binary=sha(exe)
    ref=next(r for r,m in tasks() if r["group"]=="control" and r["name"]=="wide")
    def trial(job):
        m,n,depth,mode=job
        name=f"m{m}n{n}_slots{depth}"
        test=dict(ref,group="order",name=name,m=str(m),n=str(n),steps="2",count="4",
                  depths=f"{depth},3,3,16,4,4")
        r,t=run(exe,test,mode)
        for k in ("base_cycles","base_all","delta_cycles","delta_all","same_trace"):
            del r[k]
        print(name,mode,r["ta_a_before_b"],r["ta_b_before_a"],r["ta_simultaneous"],flush=True)
        return dict(r,**t)

    jobs=[(m,n,depth,path) for m,n in ((64,256),(64,248),(128,128),(128,136))
          for depth in (2,3) for path in ("st/bfirst","st/local","st/cast","st/cast_fixed","ts/cast")]
    with ThreadPoolExecutor(opts.jobs) as pool:
        results=list(pool.map(trial,jobs))
    assert any(int(r["ta_a_before_b"]) for r in results)
    assert source==fingerprint(*files) and sha(exe)==binary
    OUT.mkdir(exist_ok=True,parents=True)
    write_csv(OUT/"order.csv",results)
    meta=dict(rows=len(results),source=source,executable=binary,order=sha(OUT/"order.csv"))
    (OUT/"order.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
