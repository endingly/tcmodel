"""八流水广播缓冲、同拍回填与叶端合并实验。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_local import STREAMS


MODES = ("base", "elastic", "fixed", "folded", "compact", "retimed")
NEGATIVE = ("root_one", "edge_one", "shallow")
FOLDED = ("folded", "compact", "retimed")
CASES = {**STREAMS, "single8": STREAMS["n8"],
         "leaf": (128, 256, 1, 8, "none", 0, 2),
         "peer_leaf": (128, 256, 4, 8, "fixed", 2, 2),
         "both": (128, 256, 4, 8, "fixed", 2, 3)}
STAGES = ("input", "root", "branch", "leaf", "dp")


def storage(mode):
    # For each direction, inputs, roots, branches, leaves and DP input links.
    core = 1 if mode in ("elastic", "fixed", "shallow", "compact", "retimed") else 2
    final = 2 if mode == "retimed" else core
    capacities = {}
    controls = 0
    for side, trees in (("a", 32), ("b", 16)):
        for k, (count, depth) in enumerate((
                (trees, 1 if mode == "root_one" else 2),
                (trees, final if side == "a" else core),
                (0 if side == "a" else 32, final),
                (0 if mode in FOLDED else 64, core),
                (64, 1 if mode == "edge_one" else 2))):
            capacities[side + "_" + STAGES[k]] = count * depth
            # Two retimed stages use separate valid bits, no circular FIFO pointers.
            pair = mode == "retimed" and ((side == "a" and k == 1) or (side == "b" and k == 2))
            controls += count * (2 if pair else 1 if depth == 1 else 3)
    slots = sum(capacities.values())
    return dict(mode=mode, **capacities, slots=slots, payload_KiB=slots/32, control_bits=controls)


def run(exe, case):
    stream, mode = case
    m, n, steps, count, peer, head, pause = CASES[stream]
    single = stream == "single8"
    args = (m, n, steps, count, "single" if single else "auto", peer, 2 if single else head,
            mode, pause)
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace"
        result = subprocess.run([exe, *map(str, args), trace], text=True, capture_output=True,
                                timeout=900)
        if result.returncode:
            raise RuntimeError((case, result.stdout, result.stderr))
        r, = csv.DictReader(io.StringIO(result.stdout))
        digest = sha(trace)
    # The archived a_wait counts local A allocation stalls, not broadcast input stalls.
    for side in ("a", "b"):
        r[side+"_input_wait"] = r.pop(side+"_wait")
    v = {k: int(x) for k, x in r.items() if x.isdecimal()}
    dt = v["end"] - v["begin"]
    cap = storage(mode)
    if (v["peak_broadcast"] > cap["slots"] or
            (peer == "fixed" and not v["peer_reads"] == v["peer_writes"] == dt*16)):
        raise ValueError(case)
    for side in ("a", "b"):
        for stage in STAGES:
            key = side + "_" + stage
            if not v[key+"_cycles"] <= v[key+"_peak"] * v["cycles_all"] <= cap[key]*v["cycles_all"]:
                raise ValueError((case, key))
        expected = v[side+"_delivered"] if mode not in FOLDED else 0
        if v[side+"_leaf_copies"] != expected:
            raise ValueError((case, side))
    return dict(stream=stream, mode=mode, pause=pause, cycles=dt,
                issue_gflops=round(3*v["products"]/dt, 4),
                retire_gflops=round(48*m*n*count/dt, 4),
                whole_gflops=round(48*m*n*v["total"]/v["cycles_all"], 4),
                peer_read_Bpc=round(4*v["peer_reads"]/dt, 4),
                peer_write_Bpc=round(4*v["peer_writes"]/dt, 4), trace_sha256=digest, **r)


def verify(rows, source):
    index = {(r["stream"], r["mode"]): r for r in rows}
    with source.open() as f:
        old = {r["stream"]: r for r in csv.DictReader(f) if r["config"] == "base"}
    if set(old) != set(STREAMS) | {"single8"}:
        raise ValueError("missing defaults")
    for stream, r in old.items():
        new = index[stream, "base"]
        for k in r.keys() & new.keys():
            if str(new[k]) != r[k]:
                raise ValueError((stream, k, r[k], new[k]))
    for r in rows:
        base = index[r["stream"], "base"]
        r["delta_cycles"] = r["cycles"] - base["cycles"]
        r["same_trace"] = int(r["trace_sha256"] == base["trace_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/ab_broadcast")
    parser.add_argument("--jobs", type=int, default=12)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    prev = ROOT / "docs/experiments/ab_feasibility"
    baseline = prev / "sweep.csv"
    files = (Path(__file__).resolve(), ROOT / "scripts/study_ab_local.py",
             ROOT / "scripts/common/experiment.py", baseline, prev / "storage.csv")
    source = fingerprint(*files)
    binary = sha(exe)
    cases = [(s, m) for s in CASES for m in MODES]
    cases.extend((s, m) for s in ("n8", "wide", "fixed", "both") for m in NEGATIVE)
    rows = []
    with ThreadPoolExecutor(opts.jobs) as pool:
        for row in pool.map(lambda c: run(exe, c), cases):
            rows.append(row)
            if len(rows) % 6 == 0:
                print(len(rows), "/", len(cases), flush=True)
    verify(rows, baseline)
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or executable changed")
    opts.out.mkdir(parents=True, exist_ok=True)
    budgets = [storage(m) for m in MODES + NEGATIVE]
    with (prev / "storage.csv").open() as f:
        old = next(r for r in csv.DictReader(f) if r["config"] == "base")
    for row in budgets:
        fixed = sum(int(old[k]) for k in ("core_payload_bits", "core_control_bits",
                                         "ingress_payload_bits", "ingress_control_bits"))
        row["supply_bits"] = fixed + row["slots"]*256 + row["control_bits"]
        row["supply_KiB"] = round(row["supply_bits"]/8192, 4)
    if budgets[0]["supply_bits"] != int(old["total_bits"]):
        raise ValueError("inconsistent storage boundary")
    write_csv(opts.out / "storage.csv", budgets)
    write_csv(opts.out / "sweep.csv", rows)
    meta = dict(rows=len(rows), source=source, executable=binary, baseline=sha(baseline),
                storage=sha(opts.out / "storage.csv"), sweep=sha(opts.out / "sweep.csv"))
    (opts.out / "metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
