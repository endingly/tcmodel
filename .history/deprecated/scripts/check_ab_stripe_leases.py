"""Observe actual per-block grant and release times in an isolated cmodel build."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_stripe import DRIVERS, INPUTS, OUT, jobs
from study_ab_b_direct import INPUT

SAMPLES = {
    "wide": ("whole3", "whole2", "pair3", "first2", "announce2", "bfirst2", "local2", "cast2",
             "cast_fixed2", "cast3"),
    "tail": ("whole3", "pair3", "first2", "local2", "cast2"),
    "stress": ("local2", "cast2", "cast_fixed2"),
}


def build_probe(build, tmp):
    src = ROOT/"model/cmodel/src"
    fabric = (src/"operand_fabric.hpp").read_text()
    coop = (src/"cooperative_mma.cpp").read_text()
    response = "      if (cfg.ab.bypass_a() && word >= t.data.size()) {"
    grant = '        check(t.readable(id % 256 / 8), "premature stripe read");'
    release = "            const auto duration = stats.cycles - t->start;"
    assert coop.count(response) == fabric.count(grant) == fabric.count(release) == 1
    coop = '#include <fstream>\nstatic std::ofstream timeline("events");\n'+coop
    coop = coop.replace(response, r"""      if (word%8 == 7)
        timeline << 'F' << ' ' << t.serial << ' ' << stats.cycles << ' '
                 << t.stripes.logical.at(word/64) << ' ' << word%64/8 << '\n';
"""+response)
    fabric = fabric.replace(grant, r"""        timeline << 'G' << ' ' << serial << ' ' << stats.cycles << ' '
                 << t.stripes.logical.at(id%256/8) << ' ' << id%8 << ' ' << i << '\n';
"""+grant)
    fabric = fabric.replace(release, r"""            timeline << 'R' << ' ' << t->serial << ' ' << stats.cycles << ' '
                     << t->start << ' ' << t->dispatched << ' ' << t->ready << ' ' << t->filled
                     << ' ' << t->grant << ' ' << t->tile << '\n';
"""+release)
    (tmp/"operand_fabric.hpp").write_text(fabric)
    (tmp/"cooperative_mma.cpp").write_text(coop)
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


def observe(exe, ref, mode):
    with tempfile.TemporaryDirectory() as folder:
        trace = Path(folder)/"trace"
        cmd = [exe, *(ref[k] for k in INPUT), "mainline", ref["pause"], trace,
               ref["spec"], mode[-1]+",3,3,16,4,4", mode[:-1]]
        p = subprocess.run(cmd, cwd=folder, check=True, text=True, stdout=subprocess.PIPE, timeout=900)
        r, = csv.DictReader(p.stdout.splitlines())
        digest = sha(trace)
        events = (Path(folder)/"events").read_text().splitlines()
    bypass = mode.startswith(("cast", "local"))
    rows, pending, returns, transfers = [], {}, Counter(), set()
    for line in events:
        kind, *args = line.split()
        serial, t, *info = map(int,args)
        f, g = pending.setdefault(serial, ({}, defaultdict(dict)))
        if kind == "F":
            stripe, row = info
            assert (stripe,row) not in f
            f[stripe,row] = t
            returns[t] += 1
        elif kind == "G":
            stripe, row, worker = info
            assert not (bypass and stripe < 4)
            assert worker not in g[stripe,row] and (t,worker,stripe<4) not in transfers
            assert all(f[stripe,k] < t for k in range(8))
            g[stripe,row][worker] = t
            transfers.add((t,worker,stripe<4))
        else:
            assert kind == "R"
            start, dispatch, ready, loaded, first, tile = info
            stripes = 4 + min(4, int(ref["n"])//8-tile%((int(ref["n"])+31)//32)*4)
            assert len(f) == stripes*8 and max(f.values()) == loaded
            assert min(max(f[s,k] for k in range(8)) for s in range(stripes))+1 == ready
            a, b = [], []
            for (s,k), fill in f.items():
                if bypass and s < 4:
                    a.append(fill)
                    continue
                targets = g[s,k]
                assert len(targets) == (4 if s>=4 else 1)
                if s>=4:
                    assert len({i//2 for i in targets}) == 4
                    assert len({i%2 for i in targets}) == 1
                (b if s>=4 else a).extend(targets.values())
            assert first == min(t for group in g.values() for t in group.values())
            assert max(a+b) == t and dispatch <= first and t >= loaded
            b_bursts = Counter((at,s) for (s,k),at in f.items() if s>=4)
            rows.append(dict(name=ref["name"], mode=mode, serial=serial, tile=tile, start=start,
                             dispatch=dispatch, ready=ready, loaded=loaded, first=first,
                             a_first=min(a), a_last=max(a), b_first=min(b), b_last=max(b),
                             release=t, lease=t-start, b_ingress_peak=max(b_bursts.values()),
                             b_ingress_quad=sum(n==4 for n in b_bursts.values()),
                             inner=int(start>=int(r["begin"]) and t<int(r["end"]))))
            del pending[serial]
    assert not pending and len(rows) == int(r["blocks"]) and max(returns.values()) <= 4
    assert sum(x["lease"] for x in rows) == int(r["block_cycles"])
    rows.sort(key=lambda x: x["serial"])
    assert [r["serial"] for r in rows] == list(range(len(rows)))
    return rows, dict(name=ref["name"], mode=mode, trace_sha256=digest, blocks=len(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    files = [*DRIVERS, *INPUTS, Path(__file__).resolve()]
    source = fingerprint(*files)
    selected = [(ref,mode) for ref,mode in jobs() if ref["group"]=="control"
                and mode in SAMPLES.get(ref["name"], ())]
    assert len(selected)==sum(map(len,SAMPLES.values()))
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(args.jobs) as pool:
        exe = build_probe(args.build, Path(folder))
        tasks = [pool.submit(observe, exe, r, m) for r,m in selected]
        rows, cases = [], []
        for task in tasks:
            sample, info = task.result()
            rows.extend(sample)
            cases.append(info)
            print(info, flush=True)
        assert source == fingerprint(*files)
        OUT.mkdir(exist_ok=True, parents=True)
        write_csv(OUT/"leases.csv", rows)
        meta = dict(rows=len(rows), source=source, executable=sha(exe),
                    leases=sha(OUT/"leases.csv"), cases=cases)
        (OUT/"leases.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    main()
