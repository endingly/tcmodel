"""Test round-robin and four-line SMEM producers at identical per-partition credits."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zlib

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_tmem_a import DRIVERS, INPUTS, OUT, tasks

CASES = {"n8","single8","wide","long","load","stress","fixed","n136","tail","mixed","short","early"}
VARIANTS = ("ordered","rotate","quad")
# The copy tag counts admission order. Address and return routing decode the same
# permutation. Each complete quad covers 32 distinct SMEM banks.
MAP = """
  static std::size_t source(const auto& p,std::size_t word){
    if(strategy==0) return word;
    const auto span=p.t.shape.m/4, g=word/8%4, row=word/32;
    return 8*(g*span+(row+g)%span)+word%8;
  }
"""
BEAT = """
      auto count=strategy==2 ? 32u : 8u;
      if(h.bus.reads.free()<count){
        ++h.stats.tmem_a.copy_wait;
        return false;
      }
      for(unsigned i=0;i<count;i+=8){
        auto g=destination(p,p.copy_sent+i).partition();
        if(h.tmem.partitions[g].ports[3].writes.free()<partitions[g].reserved+8){
          ++h.stats.tmem_a.copy_wait;
          return false;
        }
      }
      std::bitset<32> banks;
      std::bitset<4> groups;
      for(unsigned i=0;i<count;++i){
        auto w=p.copy_sent++;
        auto addr=p.base+source(p,w)*4;
        check(!banks[(addr/4)%32],"copy bank conflict");
        banks.set((addr/4)%32);
        if(i%8==0){
          auto g=destination(p,w).partition();
          check(!groups[g],"copy partition conflict");
          groups.set(g);
          auto& peak=h.stats.tmem_a.peak_copy_reserved;
          partitions[g].reserved+=8;
          peak=std::max<std::uint64_t>(peak,partitions[g].reserved);
        }
        check(h.bus.reads.send({copy_bit|(p.t.sequence*1024+w),addr,0}),"copy issue lost");
      }
"""


def build_probe(build,tmp):
    src=ROOT/"model/cmodel/src"
    text=(src/"tmem_a_reader.hpp").read_text()
    start=text.index("      auto  g        = destination(p, p.copy_sent)")
    end=text.index("      return true;",start)
    text=text[:start]+BEAT+text[end:]
    marker="  static TmemAddress destination"
    assert text.count(marker)==text.count("p.base + 4 * word")==text.count("return p.a_layout.address(p.operand, word / 8")==1
    text=text.replace(marker,'  const int strategy=std::atoi(std::getenv("COPY_ORDER"));\n'+MAP+marker)
    text=text.replace("static std::size_t source","std::size_t source").replace("static TmemAddress destination","TmemAddress destination")
    text=text.replace("return p.a_layout.address(p.operand, word / 8","word=source(p,word); return p.a_layout.address(p.operand, word / 8")
    text=text.replace("p.base + 4 * word","p.base + 4 * source(p,word)")
    (tmp/"tmem_a_reader.hpp").write_text("#include <cstdlib>\n"+text.replace("const int strategy","int strategy"))
    shutil.copy(src/"cooperative_mma.cpp",tmp)
    cache=dict(line.split("=",1) for line in (build/"CMakeCache.txt").read_text().splitlines()
               if "=" in line)
    sc=Path(cache["SystemCLanguage_DIR:PATH"]).parents[2]
    exe=tmp/"copy"
    model=build/"model/cmodel"
    subprocess.run([cache["CMAKE_CXX_COMPILER:FILEPATH"],"-std=c++20","-O3","-DNDEBUG",
                    "-I",src,"-I",build/"include/cmodel/0","-I",build/"include/fmodel/0",
                    "-isystem",sc/"include","-o",exe,tmp/"cooperative_mma.cpp",
                    model/"CMakeFiles/tcgen05_chain_head_study.dir/examples/tcgen05_chain_head_study.cpp.o",
                    model/"libtcmodel_cmodel.a",build/"libtcmodel_fmodel.a",sc/"lib/libsystemc.a"],check=True)
    return exe


def run(exe,ref,mode,variant):
    import os
    with tempfile.TemporaryDirectory() as tmp:
        trace=Path(tmp)/"trace"
        cmd=[exe,*(ref[k] for k in "m n steps count residence peer head_tiles".split()),
             "mainline",ref["pause"],trace,ref["spec"],ref["depths"],mode]
        p=subprocess.run(cmd,env=dict(os.environ,COPY_ORDER=str(VARIANTS.index(variant))),
                         check=True,stdout=subprocess.PIPE,text=True,timeout=900)
        raw=trace.read_bytes()
        digest=sha(trace)
    r,=csv.DictReader(p.stdout.splitlines())
    return dict(name=ref["name"],mode=mode,variant=variant,
                cycles=int(r["end"])-int(r["begin"]),
                trace_sha256=digest,trace_zlib_base64=base64.b64encode(zlib.compress(raw,9)).decode(),**r)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build",type=Path,default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--jobs",type=int,default=5)
    opts=ap.parse_args()
    files=(*DRIVERS,*INPUTS,Path(__file__).resolve())
    source=fingerprint(*files)
    jobs=[(r,m,v) for r,m in tasks() if r["group"]=="control" and r["name"] in CASES
          and (m=="c/cast" or m=="tsct/cast" or (m=="c/cast_fixed" and r["name"] in ("wide","stress")))
          for v in VARIANTS]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(opts.jobs) as pool:
        exe=build_probe(opts.build,Path(tmp))
        results=[None]*len(jobs)
        order=sorted(range(len(jobs)),key=lambda i:-int(jobs[i][0]["cycles_all"]))
        pending={pool.submit(run,exe,*jobs[i]):i for i in order}
        for n,f in enumerate(as_completed(pending),1):
            r=results[pending[f]]=f.result()
            print(n,r["name"],r["mode"],r["variant"],r["cycles"],flush=True)
        assert fingerprint(*files)==source
        OUT.mkdir(exist_ok=True,parents=True)
        write_csv(OUT/"copy.csv",results)
        meta=dict(rows=len(results),source=source,executable=sha(exe),copy=sha(OUT/"copy.csv"))
        (OUT/"copy.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()
