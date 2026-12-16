"""Isolate TMEM contention and A credit limits in temporary builds."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zlib

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_tmem_a import DRIVERS, INPUTS, OUT, tasks

CASES = ("n8","tail","short","wide","load","stress","fixed","n136")
VARIANTS = {"control":(4,16,0), "rows2":(2,16,0), "rows8":(8,16,0),
            "links8":(4,8,0), "ideal":(4,16,1)}


def probe(build, folder):
    src,examples=ROOT/"model/cmodel/src",ROOT/"model/cmodel/examples"
    def patch(path,changes):
        s=path.read_text()
        for a,b,n in changes:
            assert s.count(a)==n,(path,a,s.count(a))
            s=s.replace(a,b)
        (folder/path.name).write_text("#include <cstdlib>\n"+s)

    patch(src/"tmem_a_reader.hpp",[
        ("std::array<Line, 4>", "std::array<Line, 8>",1),
        ("part.size == part.lines.size()", 'part.size == static_cast<unsigned>(*std::getenv("ROWS")-48)',1),
        ("row + 4 - part.head","row + 8 - part.head",1),("% 4","% 8",5)])
    patch(src/"cooperative_mma.cpp",[
        ("&& reader.copy(*this)) && s)",'&& reader.copy(*this)) && s && stats.cycles-s->start>static_cast<unsigned>(std::atoi(std::getenv("B_DELAY"))))',1),
        (" : 0, cfg.ideal,", ' : 0, *std::getenv("IDEAL")==49,',1)])
    depth='std::atoi(std::getenv("ENTRIES"))'
    patch(src/"tensor_memory.cpp",[
        ("name, 16, 16", f"name, {depth}, {depth}",1),
        ("(16, p.c.pending)",f"({depth}, p.c.pending)",1)])
    patch(examples/"tcgen05_chain_head_study.cpp",[("a.peak_rows <= 4","a.peak_rows <= 8",1)])
    cache=dict(line.split("=",1) for line in (build/"CMakeCache.txt").read_text().splitlines()
               if "=" in line)
    sc=Path(cache["SystemCLanguage_DIR:PATH"]).parents[2]
    exe=folder/"limits"
    subprocess.run([cache["CMAKE_CXX_COMPILER:FILEPATH"],"-std=c++20","-O3","-DNDEBUG",
                    "-I",src,"-I",examples,"-I",build/"include/cmodel/0","-I",build/"include/fmodel/0",
                    "-isystem",sc/"include","-o",exe,folder/"cooperative_mma.cpp",folder/"tensor_memory.cpp",
                    folder/"tcgen05_chain_head_study.cpp",build/"model/cmodel/libtcmodel_cmodel.a",
                    build/"libtcmodel_fmodel.a",sc/"lib/libsystemc.a"],check=True)
    return exe


def run(exe,ref,mode,name):
    rows,depth,ideal=VARIANTS.get(name,(4,16,0))
    with tempfile.TemporaryDirectory() as tmp:
        trace=Path(tmp)/"trace"
        cmd=[exe,*(ref[k] for k in "m n steps count residence peer head_tiles".split()),
             "mainline",ref["pause"],trace,ref["spec"],ref["depths"],mode]
        delay=int(name[1:]) if name.startswith("b") else 0
        env=dict(os.environ,B_DELAY=str(delay),ROWS=str(rows),ENTRIES=str(depth),IDEAL=str(ideal))
        p=subprocess.run(cmd,env=env,check=True,stdout=subprocess.PIPE,text=True,timeout=900)
        raw=trace.read_bytes()
        digest=sha(trace)
    r,=csv.DictReader(io.StringIO(p.stdout))
    assert int(r["ta_peak_rows"])<=rows and int(r["ta_peak_copy_reserved"])<=depth
    if ideal:
        assert int(r["ta_lost"])==0
    return dict(name=ref["name"],mode=mode,variant=name,rows=rows,depth=depth,ideal=ideal,
                cycles=int(r["end"])-int(r["begin"]),
                trace_sha256=digest,trace_zlib_base64=base64.b64encode(zlib.compress(raw,9)).decode(),**r)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build",type=Path,default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--jobs",type=int,default=6)
    opts=ap.parse_args()
    files=(*DRIVERS,*INPUTS,Path(__file__).resolve())
    source=fingerprint(*files)
    jobs=[]
    for r,m in tasks():
        if r["group"]!="control" or r["name"] not in CASES:
            continue
        if m=="t/cast":
            vs=VARIANTS
        elif m in ("t/bfirst","r/cast"):
            vs=("control","ideal")
        elif m in ("t/cast_fixed","c/cast"):
            vs=("control","links8")
        else:
            continue
        jobs.extend((r,m,v) for v in vs)
    assert len(jobs)==len(CASES)*13
    for r,m in tasks():
        if r["group"]=="control" and r["name"]=="n8" and m in ("t/bfirst","t/cast"):
            jobs.extend((r,m,"b"+str(d)) for d in (6,7,8,9,10,11,12,13,14,20,32))
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(opts.jobs) as pool:
        exe=probe(opts.build,Path(tmp))
        results=[None]*len(jobs)
        order=sorted(range(len(jobs)),key=lambda i:-int(jobs[i][0]["cycles_all"]))
        pending={pool.submit(run,exe,*jobs[i]):i for i in order}
        for n,f in enumerate(as_completed(pending),1):
            r=results[pending[f]]=f.result()
            print(n,r["name"],r["mode"],r["variant"],r["cycles"],flush=True)
        assert fingerprint(*files)==source
        OUT.mkdir(exist_ok=True,parents=True)
        write_csv(OUT/"limits.csv",results)
        meta=dict(rows=len(results),source=source,executable=sha(exe),limits=sha(OUT/"limits.csv"))
        (OUT/"limits.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
