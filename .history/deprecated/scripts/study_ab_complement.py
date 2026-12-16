"""分叉后的独立缓冲深度与互补停收的吞吐上限。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_multileaf import MODES, PAIRS, compare, run


def cases():
    # First common fork in a B tree is one hop higher for lanes 0 and 4.
    for pair in ("b_same", "b_fork", "a_same", "b_tree"):
        lengths = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13) if pair != "b_tree" else (5, 7, 13)
        for length in lengths:
            yield pair, length, "boundary"
    for pair in ("b_same", "b_fork"):
        for group in ("wide", "fixed", "load"):
            yield pair, 7, group


def evaluate(exe, pair, length, group, mode):
    peer = group if group in ("fixed", "load") else "none"
    shape = (64, 64, 1, 12) if group == "boundary" else (128, 256, 1 if group == "wide" else 4, 4)
    job = dict(group=group, name=f"{pair}_{length}", pair=pair, length=length,
               period=2*length, phase=0, offset=length, shape=shape, slow=0, peer=peer,
               spec=[(a, b, 2*length, length, j*length) for j, (a, b) in enumerate(PAIRS[pair])])
    r = run(exe, job, mode)
    # Queue entries on the path *after* the lowest common fork. Different trees
    # have no common fork here, so only the per-port duty bound applies.
    depth = 2 + (2 if mode == "base" else 0)
    if pair == "b_fork":
        depth += 1 if mode == "compact" else 2
    cap = .5 if pair == "b_tree" else min(.5, depth/length)
    r["independent_slots"] = depth if pair != "b_tree" else ""
    r["limit_flits_per_cycle"] = round(cap, 6)
    r["limit_gflops"] = round(3072 * cap, 4)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/ab_multileaf")
    parser.add_argument("--jobs", type=int, default=10)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    old = ROOT / "docs/experiments/ab_broadcast/sweep.csv"
    files = (Path(__file__).resolve(), ROOT / "scripts/study_ab_multileaf.py",
             ROOT / "scripts/common/experiment.py", old)
    source, binary = fingerprint(*files), sha(exe)
    jobs = [(*case, mode) for case in cases() for mode in MODES]
    rows = [None]*len(jobs)
    with ThreadPoolExecutor(opts.jobs) as pool:
        tasks = {pool.submit(evaluate, exe, *job): j for j, job in enumerate(jobs)}
        for n, task in enumerate(as_completed(tasks), 1):
            rows[tasks[task]] = task.result()
            if n % 9 == 0:
                print(n, "/", len(jobs), flush=True)
    compare(rows, old)
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    opts.out.mkdir(parents=True, exist_ok=True)
    path = opts.out / "complement.csv"
    write_csv(path, rows)
    meta = dict(rows=len(rows), source=source, executable=binary, sweep=sha(path))
    (opts.out / "complement.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
