"""Compare full-matrix FP16 layout, collector issue order and frame budget."""
import argparse
import csv
import itertools
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv

FORMATS = [m+str(w) for m in ("k", "mn") for w in (0, 32, 64, 128)]
PARAMS = "a b order frames ports ab steps count".split()
POLICIES = list(itertools.product(("sorted", "perm"), (34, 35)))


def screen():
    for a, b in [("legacy", "legacy"), *itertools.product(FORMATS, repeat=2)]:
        for order, frames in POLICIES:
            yield a, b, order, frames, "1r1w", 16, 4, 4


def measure(binary, case, smem_bytes=256*1024):
    data = subprocess.check_output([binary, *map(str, case), str(smem_bytes)], text=True, timeout=600)
    rows = list(csv.DictReader(data.splitlines()))
    if len(rows) != 2:
        raise ValueError(case)
    first = rows[0]
    cycles = int(first["end"]) - int(first["begin"])
    out = dict(zip(PARAMS, case))
    out.update(a_bytes=int(first["a_bytes"]), b_bytes=int(first["b_bytes"]), cycles=cycles)
    out.update(smem_bytes=smem_bytes, partition_bytes=smem_bytes//2)
    total = retired = 0
    for i, r in enumerate(rows):
        if (tuple(r[k] for k in PARAMS) != tuple(map(str, case)) or int(r["client"]) != i or
                any(r[k] != first[k] for k in ("begin", "end", "a_bytes", "b_bytes")) or
                int(r["retired"]) < case[-1] or int(r["peak_tmem"]) != 131072 or
                int(r["smem_bytes"]) != smem_bytes or int(r["partition_bytes"])*2 != smem_bytes or
                int(r["peak_ab"]) > smem_bytes//2 or int(r["reads"]) > cycles*case[5]):
            raise ValueError(r)
        rate = 3*int(r["products"])/cycles
        done = 1572864*int(r["retired"])/cycles
        if not 0 < rate <= 384:
            raise ValueError(r)
        total += rate
        retired += done
        out["issue"+str(i)] = round(rate, 4)
        out["retire"+str(i)] = round(done, 4)
        for k in ("begin", "end", "products", "retired", "reads", "conflicts", "missing",
                  "credit_wait", "staged", "handed", "p99", "peak_ab", "peak_tmem"):
            out[k+str(i)] = int(r[k])
    return dict(out, issue=round(total, 4), retire=round(retired, 4))


def finalists(rows):
    pairs = [("legacy", "legacy")]
    for order, frames in POLICIES:
        choices = [r for r in rows if r["a"] != "legacy" and r["order"] == order
                   and r["frames"] == frames]
        best = min(choices, key=lambda r: (-r["issue"], -r["retire"], r["a_bytes"]+r["b_bytes"],
                                           r["missing0"]+r["missing1"], r["a"], r["b"]))
        pair = best["a"], best["b"]
        if pair not in pairs:
            pairs.append(pair)
    for a, b in pairs:
        for ports in ("1r1w", "1rw"):
            for order, frames in POLICIES:
                yield a, b, order, frames, ports, 16, 16, 16
            yield a, b, "sorted", 34, ports, 32, 16, 16


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smem-kib", type=int, default=256, choices=(128, 228, 256),
                       help="Total SMEM per SM. Use 128 for the original 64 KiB per client.")
    group.add_argument("--capacity-study", action="store_true",
                       help="Only compare capacity boundaries for the two K-major layouts.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    binary_hash = sha(args.binary)
    with ThreadPoolExecutor(args.jobs) as pool:
        def sweep(cases, name):
            rows = list(pool.map(lambda pair: measure(args.binary, *pair), cases))
            write_csv(args.out/name, rows)
            return rows
        if args.capacity_study:
            budgets = (128*1024, 192*1024-8, 192*1024, 228*1024, 256*1024)
            cases = (((fmt, fmt, "sorted", 35, "1r1w", 16, 4, 4), budget)
                     for fmt in ("k32", "k128") for budget in budgets)
            rows = sweep(cases, "capacity.csv")
            for r in rows:
                size = r["a_bytes"] + r["b_bytes"]
                fits = size*2 <= r["partition_bytes"]
                for i in ("0", "1"):
                    if (r["peak_ab"+i] != size*(2 if fits else 1) or
                            r["handed"+i] != (3 if fits else 0) or
                            r["staged"+i] != int(fits)):
                        raise ValueError(r)
            counts = dict(capacity=len(rows))
            files = ["capacity.csv"]
        else:
            budget = args.smem_kib*1024
            rows = sweep(((case, budget) for case in screen()), "screen.csv")
            tested = sweep(((case, budget) for case in finalists(rows)), "long.csv")
            counts = dict(screen=len(rows), long=len(tested), smem_bytes=budget)
            files = ["screen.csv", "long.csv"]
    if binary_hash != sha(args.binary):
        raise ValueError("binary changed during scan")
    meta = dict(binary_sha256=binary_hash, **counts,
                source_sha256=fingerprint(Path(__file__).resolve(), ROOT/"scripts/common/experiment.py"),
                files={f: sha(args.out/f) for f in files},
                frequency_GHz=1.5, warm_retired=4, shape=[128, 256, 16])
    (args.out/"provenance.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    main()
