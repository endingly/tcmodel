"""Observe existing grants in an isolated Release build. Do not drive arbitration."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv

DATA = ROOT/"docs/experiments"
BASE = DATA/"ab_b_rows/sweep.csv"
CONTROL = "long short tail n136 load early pause mixed stress".split()
KEYS = "m n steps count residence peer head_tiles".split()
# Read the final grant vector after arbitration, before the source is released.
OBSERVER = r'''
    static std::ofstream events(std::getenv("FRONT_LOG"));
    for (unsigned j=0; j<16; ++j) if (next[j]) {
      auto [id, serial, tag] = *next[j];
      const auto& t = *stages.at(id/256);
      events << stats.cycles << ' ' << serial << ' ' << id/256 << ' '
             << t.stripes.logical.at(id%256/8) << ' ' << id%8 << ' '
             << bank(id) << ' ' << j/2 << ' ' << writes.to_ulong() << ' ' << t.tile << '\n';
    }
'''


def build_probe(build, tmp):
    src = ROOT/"model/cmodel/src"
    shutil.copy(src/"cooperative_mma.cpp", tmp)
    code = (src/"operand_fabric.hpp").read_text()
    marker = "    if (c.grant_register) {\n      delayed = next;"
    if code.count(marker) != 1:
        raise RuntimeError("Review the bank_tree grant observation point")
    (tmp/"operand_fabric.hpp").write_text("#include <fstream>\n"+code.replace(marker, OBSERVER+marker))
    cache = dict(line.split("=", 1) for line in (build/"CMakeCache.txt").read_text().splitlines()
                 if "=" in line)
    systemc = Path(cache["SystemCLanguage_DIR:PATH"]).parents[2]
    model = build/"model/cmodel"
    driver = "CMakeFiles/tcgen05_chain_head_study.dir/examples/tcgen05_chain_head_study.cpp.o"
    exe = tmp/"observe"
    subprocess.run([cache["CMAKE_CXX_COMPILER:FILEPATH"], "-std=c++20", "-O3", "-DNDEBUG",
                    "-I", src, "-I", build/"include/cmodel/0", "-I", build/"include/fmodel/0",
                    "-isystem", systemc/"include", "-o", exe, tmp/"cooperative_mma.cpp",
                    model/driver, model/"libtcmodel_cmodel.a", build/"libtcmodel_fmodel.a",
                    systemc/"lib/libsystemc.a"], check=True)
    return exe


def observe(log, r):
    n = int(r["n"])
    strips = (n+31)//32
    blocks, times = defaultdict(list), defaultdict(set)
    ports, concurrent, fanout = {}, set(), Counter()
    for line in log.read_text().splitlines():
        t, serial, slot, stripe, row, bank, worker, writes, tile = map(int, line.split())
        source = (serial, stripe, row)
        if (bank != (stripe+row+4*slot) % 8 or
                ports.setdefault((t, bank), source) != source):
            raise ValueError("bank conflict or mapping")
        if writes & (1 << bank):
            concurrent.add((t, bank))
        if stripe >= 4:
            if worker % 2 != (tile//strips+stripe-4) % 2:
                raise ValueError("wrong B consumer")
            fanout[t, source] += 1
        blocks[serial].append((t, stripe, row, worker//2, tile))
        times[t].add(serial)
    matched = 0
    for block in blocks.values():
        start, _, _, _, tile = block[0]
        cols = min(4, (n-tile%strips*32)//8)
        expected = Counter((l, k, d) for l in range(4+cols) for k in range(8)
                           for d in ([l] if l < 4 else range(4)))
        if Counter((l, k, d) for t, l, k, d, _ in block) != expected:
            raise ValueError("missing or duplicated target")
        matched += all(t == start+k+8*(l >= 6) for t, l, k, d, _ in block)
    if (len(fanout) != int(r["b_reads"]) or sum(fanout.values()) != int(r["b_rows"]) or
            len(blocks)*32 != int(r["a_rows"])):
        raise ValueError("row conservation")
    return dict(blocks=len(blocks), matched=matched, mixed_cycles=sum(len(v)>1 for v in times.values()),
                bank_wait=r["bank_wait"], a_sink_wait=r["a_sink_wait"], b_sink_wait=r["b_sink_wait"],
                physical_reads=len(ports), same_bank_rw=len(concurrent),
                b_reads=len(fanout), b_four=sum(v == 4 for v in fanout.values()))


def run(exe, ref):
    with tempfile.TemporaryDirectory() as folder:
        log, trace = Path(folder)/"grants", Path(folder)/"trace"
        cmd = [exe, *(ref[k] for k in KEYS), "mainline", ref["pause"], trace, "none",
               "3,3,3,16,4,4", "ring9"]
        p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, check=True,
                           env=dict(os.environ, FRONT_LOG=str(log)))
        raw, = csv.DictReader(p.stdout.splitlines())
        digest = sha(trace)
        if "trace_sha256" in ref and (digest != ref["trace_sha256"] or
                                     any(ref[k] != v for k, v in raw.items())):
            raise ValueError(("baseline mismatch", ref["name"]))
        return dict(name=ref["name"], **{k: raw[k] for k in KEYS}, pause=ref["pause"],
                    cycles=int(raw["end"])-int(raw["begin"]), cycles_all=raw["cycles_all"],
                    **observe(log, raw), grants_sha256=sha(log), trace_sha256=digest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", type=Path, default=DATA/"ab_frontend")
    args = ap.parse_args()
    with BASE.open() as f:
        refs = [r for r in csv.DictReader(f) if r["mode"] == "ring9" and
                r["group"] == "control" and r["name"] in CONTROL]
    if len(refs) != len(CONTROL):
        raise ValueError("missing controls")
    cases = [dict(name=f"m{m}n{n}", m=str(m), n=str(n), steps="1", count="4", residence="auto",
                  peer="none", head_tiles="0", pause="0") for m in (64, 128) for n in range(8, 257, 8)]
    files = (Path(__file__).resolve(), ROOT/"scripts/common/experiment.py", BASE)
    source = fingerprint(*files)
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(args.jobs) as pool:
        exe = build_probe(args.build, Path(folder))
        rows = list(pool.map(lambda ref: run(exe, ref), refs+cases))
        binary = sha(exe)
    if source != fingerprint(*files):
        raise RuntimeError("source changed during sweep")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"observations.csv", rows)
    meta = dict(source=source, probe=binary, baseline=sha(BASE), rows=len(rows),
                observations=sha(args.out/"observations.csv"))
    (args.out/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
