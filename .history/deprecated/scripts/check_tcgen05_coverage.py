"""Replay selected cases with a longer window, then compare identical workloads."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from study_tcgen05_coverage import KEYS, ROOT, cases, fingerprint, measure, sha, write_csv


def checks():
    for profile in ("wide", "sw32", "sw32wide", "k0"):
        for m, n, steps in ((64, 8, 1), (64, 8, 2), (64, 8, 4), (64, 8, 8),
                            (128, 8, 4), (128, 136, 1), (128, 136, 4)):
            yield profile, 256, "1r1w", m, n, m, n, steps, 32, 0, "none", 0, 0
        for n, rate in ((128, 0), (128, 32), (256, 32)):
            yield profile, 256, "1rw", 128, 256, 128, n, 4, 16, 0, "peer", rate, 0

        # The largest regression in the main sweep was M64N8 with two steps.
        for port in ("1r1w", "1rw"):
            for shift in range(1 if port == "1r1w" else 0, 32):
                yield profile, 256, port, 64, 8, 64, 8, 2, 32, shift, "none", 0, 0


def metrics(r):
    d = {k: r[k] for k in KEYS}
    c = d["cycles"] = r["end"] - r["begin"]
    d["peak_pool"] = r["peak_pool"]
    d["peer_rate"] = (r["peer_reads"] + r["peer_writes"])/c
    for i in ("0", "1"):
        d["issue"+i] = 3*r["products"+i]/c
        d["retire"+i] = 48*r["m"+i]*r["n"+i]*r["retired"+i]/c
        d["read_rate"+i] = r["reads"+i]/c
        d["p99"+i] = r["p99"+i]
    for k in ("issue", "retire"):
        d[k] = d[k+"0"] + d[k+"1"]
    return d


def compare(folder):
    meta = json.loads((folder/"provenance.json").read_text())
    extra = json.loads((folder/"checks.json").read_text())
    if (meta["binary_sha256"] != extra["binary_sha256"] or
            meta["source_sha256"] != extra["source_sha256"]):
        raise ValueError("incompatible versions")
    table = {}
    for info, name, expected in ((meta, "counters.csv", cases()), (extra, "checks.csv", checks())):
        if sha(folder/name) != info["files"][name]:
            raise ValueError(name)
        with (folder/name).open() as f:
            rows = list(csv.DictReader(f))
        if len(rows) != info["cases"]:
            raise ValueError(name)
        for row, key in zip(rows, dict.fromkeys(expected), strict=True):
            if tuple(row[k] for k in KEYS) != tuple(map(str, key)) or key in table:
                raise ValueError(key)
            table[key] = metrics({k: v if k in ("profile", "ports", "mode") else int(v)
                                  for k, v in row.items()})
    results = []
    for key, r in table.items():
        ref = table[("wide", 256, *key[2:])]
        if key[1] == 228:
            base = table[("sw32", 256, *key[2:])]
            if any(r[k] != base[k] for k in r if k != "smem_kib"):
                raise ValueError(("SMEM budget changed performance", key))
        result = dict(r, issue_delta_pct=100*(r["issue"]/ref["issue"]-1),
                      retire_delta_pct=100*(r["retire"]/ref["retire"]-1))
        results.append({k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()})
    write_csv(folder/"rates.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    folder = args.out
    if not args.compare_only:
        binary_hash = sha(args.binary)
        source_hash = fingerprint(ROOT/"scripts/study_tcgen05_coverage.py", ROOT/"scripts/common/experiment.py")
        with ThreadPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(lambda case: measure(args.binary, case), checks()))
        if binary_hash != sha(args.binary):
            raise ValueError("binary changed during checks")
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder/"checks.csv", rows)
        meta = dict(binary_sha256=binary_hash, source_sha256=source_hash,
                    check_script_sha256=sha(Path(__file__)), cases=len(rows),
                    files={"checks.csv": sha(folder/"checks.csv")}, frequency_GHz=1.5, warm_retired=4, k=16)
        (folder/"checks.json").write_text(json.dumps(meta, indent=2)+"\n")
    if (folder/"provenance.json").exists():
        compare(folder)


if __name__ == "__main__":
    main()
