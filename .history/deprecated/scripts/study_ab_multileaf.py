"""八流水 DP 入口周期停收、末级分叉和 TMEM 服务的配对实验。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv

MODES = ("base", "folded", "compact")
# Two independently timed sets of global A/B masks. Bits 0..7 belong to worker 0.
PAIRS = {
    "a_same": ((1, 0), (2, 0)),
    "a_tree": ((1, 0), (4, 0)),
    "b_same": ((0, 1), (0, 4)),
    "b_fork": ((0, 1), (0, 16)),
    "b_tree": ((0, 1), (0, 2)),
    "worker": ((0, 1), (0, 1 << 8)),
    "partition": ((0, 1), (0, 1 << 16)),
    "cross": ((1, 0), (0, 1)),
    "all_workers": ((0, 0x0101010101010101), (0, 0x0404040404040404)),
    "all_b": ((0, 0x5555555555555555), (0, 0xAAAAAAAAAAAAAAAA)),
    "four": ((0, 5), (0, 80)),
}


def cases():
    def case(group, name, pair=None, offset=0, period=53, length=11, phase=0,
             shape=(64, 64, 1, 12), peer="none", slow=0):
        ports = PAIRS[pair] if pair else ((0, 1),) if name == "single" else ()
        spec = [(a, b, period, length, (phase + j*offset) % period)
                for j, (a, b) in enumerate(ports)]
        return dict(group=group, name=name, pair=pair or name, offset=offset,
                    period=period, length=length, phase=phase, slow=slow, spec=spec,
                    shape=shape, peer=peer)
    wide = (128, 256, 4, 8)
    for ref in ("leaf", "peer_leaf", "both"):
        yield case(ref, "single", shape=(128, 256, 1, 8) if ref == "leaf" else wide,
                   peer="none" if ref == "leaf" else "fixed", slow=int(ref == "both"))
    for peer in ("fixed", "load"):
        for pair in ("b_same", "b_fork", "all_workers"):
            for offset in (0, 26):
                yield case(peer, f"{pair}_{offset}", pair, offset, shape=wide, peer=peer, slow=1)
    yield case("position", "open")
    yield case("position", "single")
    for pair in PAIRS:
        for offset in (0, 26):
            yield case("position", f"{pair}_{offset}", pair, offset)
    for pair in ("a_same", "b_same", "b_fork"):
        for period in (8, 32, 128):
            for offset in (0, period//2):
                yield case("burst", f"{pair}_{period}_{offset}", pair, offset, period, period//4)
    for pair in ("a_same", "b_same", "b_fork"):
        for offset in (0, 3, 11, 26):
            for phase in (0, 47):
                yield case("phase", f"{pair}_{offset}_{phase}", pair, offset, phase=phase,
                           shape=(64, 40, 2, 12), peer="fixed", slow=1)
    for pair in ("b_same", "all_workers"):
        for offset in (0, 16):
            yield case("heavy", f"{pair}_{offset}", pair, offset, 32, 16,
                       shape=(128, 136, 2, 4), peer="fixed")


def run(exe, job, mode):
    m, n, steps, count = job["shape"]
    spec = ";".join(",".join(map(str, p)) for p in job["spec"]) or "none"
    args = (m, n, steps, count, "auto", job["peer"], 2 if steps > 1 else 0, mode, job["slow"])
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace"
        result = subprocess.run([exe, *map(str, args), trace, spec], text=True,
                                capture_output=True, timeout=900)
        if result.returncode:
            raise RuntimeError((job, mode, result.stdout, result.stderr))
        r, = csv.DictReader(io.StringIO(result.stdout))
        digest = sha(trace)
        issue, retire = [list(map(int, line.strip(",").split(",")))
                         for line in trace.read_text().splitlines()]
    v = {k: int(x) for k, x in r.items() if x.isdecimal()}
    lo, hi = v["begin"], v["end"]
    dt = hi-lo
    if (len(retire) != v["total"] or sum(lo <= t < hi for t in retire) != count or
            sum(issue[lo:hi])*16 != v["products"] or hi + v["drain"] != v["cycles_all"]):
        raise ValueError(("window", job, mode))
    for i, side in enumerate(("a", "b")):
        paused = sum(p[i].bit_count() * sum((c-p[4]) % p[2] < p[3] for c in range(lo, hi))
                     for p in job["spec"])
        if (paused != v[side+"_paused"] or v[side+"_paused_valid"] > paused or
                v[side+"_pair_split"] > v[side+"_pair_wait"] or
                v[side+"_pair_wait"] > 32*dt or v[side+"_sent"] > 64*dt):
            raise ValueError(("pause", job, mode, side, paused, r))
    rate = {"none": 0, "fixed": 16, "load": 32}[job["peer"]]
    for key in ("reads", "writes"):
        if not (v["peer_sent_"+key] <= rate*dt and v["peer_total_"+key] <= rate*hi and
                v["peer_"+key] <= v["peer_total_"+key]):
            raise ValueError(("peer", job, mode))
    return dict(group=job["group"], name=job["name"], mode=mode, pair=job["pair"],
                offset=job["offset"], period=job["period"], length=job["length"],
                phase=job["phase"], slow=job["slow"], spec=spec, cycles=dt,
                issue_gflops=round(3*v["products"]/dt, 4),
                retire_gflops=round(48*m*n*count/dt, 4),
                whole_gflops=round(48*m*n*v["total"]/v["cycles_all"], 4),
                peer_read_Bpc=round(4*v["peer_reads"]/dt, 5),
                peer_write_Bpc=round(4*v["peer_writes"]/dt, 5),
                trace_sha256=digest, **r)


def compare(rows, old):
    index = {(r["group"], r["name"], r["mode"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate workload")
    with old.open() as f:
        refs = {(r["stream"], r["mode"]): r for r in csv.DictReader(f)}
    for r in rows:
        base = index[r["group"], r["name"], "base"]
        r["delta_cycles"] = r["cycles"] - base["cycles"]
        r["delta_whole_pct"] = round(100*(int(r["total"])*int(base["cycles_all"]) /
                                          (int(base["total"])*int(r["cycles_all"]))-1), 5)
        if r["group"] in ("leaf", "peer_leaf", "both"):
            prev = refs[r["group"], r["mode"]]
            for k in ("trace_sha256", "cycles_all", "products", "peer_reads", "peer_writes",
                      "peak_broadcast", "a_delivered", "b_delivered", "begin", "end", "total"):
                if r[k] != prev[k]:
                    raise ValueError(("old leaf", k, r[k], prev[k]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/ab_multileaf")
    parser.add_argument("--jobs", type=int, default=14)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    old = ROOT / "docs/experiments/ab_broadcast/sweep.csv"
    files = (Path(__file__).resolve(), ROOT / "scripts/common/experiment.py", old)
    source, binary = fingerprint(*files), sha(exe)
    jobs = [(job, mode) for job in cases() for mode in MODES]
    rows = [None]*len(jobs)
    with ThreadPoolExecutor(opts.jobs) as pool:
        tasks = {pool.submit(run, exe, *job): j for j, job in enumerate(jobs)}
        for n, task in enumerate(as_completed(tasks), 1):
            rows[tasks[task]] = task.result()
            if n % 12 == 0:
                print(n, "/", len(jobs), flush=True)
    compare(rows, old)
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    opts.out.mkdir(parents=True, exist_ok=True)
    path = opts.out / "sweep.csv"
    write_csv(path, rows)
    meta = dict(rows=len(rows), source=source, executable=binary, baseline=sha(old), sweep=sha(path))
    (opts.out / "metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
