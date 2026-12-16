"""Validate the narrow A/B profile against the original collector under identical loads."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv

KEYS = "profile smem_kib ports m0 n0 m1 n1 steps count shift mode words part".split()
COMMON = "frames ab peak_pool peer_reads peer_writes peer_wait begin end".split()
PROFILES = ("wide", "sw32")


def cases():
    # One independent stream and two short chains for every single-CTA shape.
    for steps in (1, 2, 4):
        for m in (64, 128):
            for n in range(8, 257, 8):
                for p in PROFILES:
                    yield p, 256, "1r1w", m, n, m, n, steps, 4, 0, "none", 0, 0

    for ports in ("1r1w", "1rw"):
        for p in PROFILES:
            for m, n in ((64, 128), (128, 136), (128, 256)):
                for shift in (0, 1, 7, 32, 77, m*n//16):
                    yield p, 256, ports, m, n, m, n, 4, 8, shift, "none", 0, 0
            for steps in (1, 2, 4, 8, 16):
                yield p, 256, ports, 128, 256, 128, 256, steps, 16, 0, "none", 0, 0
            # No port, idle port, allocation only, then read+write injection.
            for n0, n1 in ((256, 256), (256, 128), (128, 128)):
                for mode, rate in (("none", 0), ("empty", 0), ("peer", 0),
                                   ("peer", 8), ("peer", 16), ("peer", 32)):
                    yield p, 256, ports, 128, n0, 128, n1, 4, 8, 0, mode, rate, 0
            for m, n, m1, n1 in ((128, 256, 64, 128), (128, 128, 64, 256)):
                for mode, rate in (("none", 0), ("peer", 0), ("peer", 32)):
                    yield p, 256, ports, m, n, m1, n1, 2, 8, 77, mode, rate, 3

        # Check the lower SMEM budget and the unswizzled layout.
        for m, n in ((64, 8), (64, 256), (128, 128), (128, 136), (128, 256)):
            for p, kib in (("sw32", 256), ("sw32", 228), ("k0", 256), ("wide", 256)):
                yield p, kib, ports, m, n, m, n, 2, 8, 7, "none", 0, 0
        for mode, rate in (("peer", 0), ("peer", 32)):
            for p, kib in (("sw32", 256), ("sw32", 228), ("k0", 256), ("wide", 256)):
                yield p, kib, ports, 128, 256, 128, 128, 4, 8, 77, mode, rate, 0


def measure(binary, case):
    raw = subprocess.check_output([binary, *map(str, case)], text=True, timeout=600)
    rows = list(csv.DictReader(raw.splitlines()))
    if len(rows) != 2:
        raise ValueError(case)
    r = dict(zip(KEYS, case))
    r.update({k: int(rows[0][k]) for k in COMMON})
    cycles = r["end"] - r["begin"]
    if (cycles <= 0 or r["peak_pool"] > 262144 or
            r["frames"] != (34 if r["profile"] == "wide" else 35) or
            r["ab"] != (32 if r["profile"] in ("wide", "sw32wide") else 16) or
            (r["peer_reads"] > 0) != bool(r["words"]) or (r["peer_writes"] > 0) != bool(r["words"])):
        raise ValueError(r)
    for i, row in enumerate(rows):
        if (tuple(row[k] for k in KEYS) != tuple(map(str, case)) or int(row["client"]) != i or
                any(int(row[k]) != r[k] for k in COMMON) or int(row["retired"]) < r["count"] or
                not 0 < int(row["products"]) <= 128*cycles or int(row["reads"]) > r["ab"]*cycles or
                int(row["peak_ab"]) > r["smem_kib"]*512 or int(row["peak_tmem"]) > 131072 or
                int(row["first_accept"]) < r["shift"]*i):
            raise ValueError(row)
        for k in row:
            if k not in KEYS and k not in COMMON and k != "client":
                r[k+str(i)] = int(row[k])
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    binary_hash = sha(args.binary)
    source_hash = fingerprint(Path(__file__).resolve(), ROOT/"scripts/common/experiment.py")
    tests = list(dict.fromkeys(cases()))
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = []
        for r in pool.map(lambda case: measure(args.binary, case), tests):
            rows.append(r)
            if len(rows) % 64 == 0:
                print(len(rows), "/", len(tests), flush=True)
                write_csv(args.out/"partial.csv", rows)
    if binary_hash != sha(args.binary) or source_hash != fingerprint(
            Path(__file__).resolve(), ROOT/"scripts/common/experiment.py"):
        raise ValueError("inputs changed during scan")
    write_csv(args.out/"counters.csv", rows)
    (args.out/"partial.csv").unlink(missing_ok=True)
    meta = dict(binary_sha256=binary_hash, source_sha256=source_hash, cases=len(rows),
                files={"counters.csv": sha(args.out/"counters.csv")}, frequency_GHz=1.5,
                warm_retired=4, k=16)
    (args.out/"provenance.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    main()
