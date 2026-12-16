"""Recheck all C-stage ring9 stalls using ring10 and ring11 in a temporary build."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zlib

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_stripe import DRIVERS, INPUTS, OUT, jobs, measure


def build_probe(build, tmp):
    src = ROOT/"model/cmodel/src"
    examples = ROOT/"model/cmodel/examples"
    coop = (src/"cooperative_mma.cpp").read_text()
    config = (examples/"ab_capacity.hpp").read_text()
    a = "ab.b_bank_rows != 9 ||\n       ab.b_dynamic || ab.local.map"
    b = '  const bool fixed = mode.ends_with("_fixed");'
    c = "cfg.ab.b_bank_rows   = 9;\n      cfg.ab.feed"
    assert coop.count(a) == config.count(b) == config.count(c) == 1
    (tmp/"cooperative_mma.cpp").write_text(coop.replace(a,
        "(ab.b_bank_rows < 9 || ab.b_bank_rows > 11) || ab.b_dynamic || ab.local.map"))
    (tmp/"ab_capacity.hpp").write_text(config.replace(b, """
  unsigned rows = 9;
  if (mode.starts_with("10_") || mode.starts_with("11_")) {
    rows = mode[1]=='0' ? 10 : 11;
    mode.remove_prefix(3);
  }
"""+b).replace(c, "cfg.ab.b_bank_rows = rows;\n      cfg.ab.feed"))
    shutil.copy(examples/"tcgen05_chain_head_study.cpp", tmp)
    cache = dict(line.split("=", 1) for line in (build/"CMakeCache.txt").read_text().splitlines()
                 if "=" in line)
    systemc = Path(cache["SystemCLanguage_DIR:PATH"]).parents[2]
    exe = tmp/"row_probe"
    subprocess.run([cache["CMAKE_CXX_COMPILER:FILEPATH"], "-std=c++20", "-O3", "-DNDEBUG",
                    "-I", src, "-I", examples, "-I", build/"include/cmodel/0",
                    "-I", build/"include/fmodel/0", "-isystem", systemc/"include",
                    "-o", exe, tmp/"cooperative_mma.cpp", tmp/"tcgen05_chain_head_study.cpp",
                    build/"model/cmodel/libtcmodel_cmodel.a", build/"libtcmodel_fmodel.a",
                    systemc/"lib/libsystemc.a"], check=True)
    return exe


def run(exe, path, r, depth):
    target = path/(r["trace_sha256"]+"_"+r["group"]+"_"+r["name"]+"_"+r["mode"]+f"_{depth}.json")
    if target.exists():
        return json.loads(target.read_text())
    trace = bytearray()
    x = measure(exe,r,str(depth)+"_"+r["mode"][:-1],capture=trace)
    assert int(x["bank_depth"]) == depth and int(x["row_credit"]) <= depth
    assert depth != 11 or not int(x["row_blocked"])
    assert int(x["published"]) == int(x["b_rows"])
    x["mode"] = r["mode"]
    x["base_cycles"] = r["cycles"]
    x["base_row_blocked"] = r["row_blocked"]
    x["base_trace"] = r["trace_sha256"]
    x["trace_zlib_base64"] = base64.b64encode(zlib.compress(trace,9)).decode()
    target.write_text(json.dumps(x))
    print(r["group"],r["name"],r["mode"],depth,x["row_credit"],x["delta_cycles"],flush=True)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--prefill",action="store_true",help="only populate the cache while sweep runs")
    args = ap.parse_args()
    files = [*DRIVERS,*INPUTS,Path(__file__).resolve()]
    source = fingerprint(*files)
    binary = sha(args.build/"model/cmodel/tcgen05_chain_head_study")
    if args.prefill:
        path = ROOT/"out/ab_stripe/cache"/fingerprint(*DRIVERS,*INPUTS)/binary
        refs = [json.loads(p.read_text())[0] for p in sorted(path.glob("*.json"))]
    else:
        meta = json.loads((OUT/"metadata.json").read_text())
        assert meta["sweep"] == sha(OUT/"sweep.csv")
        with (OUT/"sweep.csv").open() as f:
            refs = list(csv.DictReader(f))
        assert len(refs) == len(list(jobs()))
    refs = [r for r in refs if int(r["row_blocked"])]
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(args.jobs) as pool:
        exe = build_probe(args.build, Path(folder))
        cache = ROOT/"out/ab_stripe/row_cache"/source/binary
        cache.mkdir(parents=True,exist_ok=True)
        tasks = [pool.submit(run,exe,cache,r,n) for r in refs for n in (10,11)]
        rows = [task.result() for task in tasks]
        assert fingerprint(*files) == source
        if not args.prefill:
            write_csv(OUT/"rows.csv", rows)
            meta = dict(source=source, baseline=binary, rows=len(rows), sweep=sha(OUT/"sweep.csv"),
                        results=sha(OUT/"rows.csv"))
            (OUT/"rows.json").write_text(json.dumps(meta,indent=2)+"\n")
        print(len(rows),"comparisons")


if __name__ == "__main__":
    main()
