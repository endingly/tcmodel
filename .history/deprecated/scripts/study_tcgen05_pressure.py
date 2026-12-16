"""Measure supply limits, TMEM residency and real third-client contention separately."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv


def baseline_cases():
    for ports in ("1r1w", "1rw"):
        for ab in (*range(32, 14, -1), 12, 8):
            yield ports, 256, 256, 16, 16, ab, "none", 0, 32, 0
        yield ports, 256, 256, 1, 16, 32, "none", 0, 32, 0
        for m, n in ((256, 256), (256, 128), (128, 128)):
            if n != 256:
                yield ports, m, n, 16, 16, 32, "none", 0, 32, 0
            yield ports, m, n, 16, 16, 32, "empty", 0, 32, 0
            for rate in ((0, 32) if n == 256 else (0, 8, 16, 24, 32)):
                yield ports, m, n, 16, 16, 32, "peer", rate, 32, 0
        for part in (0, 3):
            yield ports, 256, 128, 16, 16, 32, "peer", 32, 4, part
        yield ports, 256, 128, 16, 16, 32, "peer", 32, 32, 3
        yield ports, 256, 128, 16, 16, 16, "peer", 32, 32, 0
        yield ports, 256, 128, 16, 16, 16, "peer", 0, 32, 0


def cases():
    for case in baseline_cases():
        yield *case, 6
    for ports in ("1r1w", "1rw"):
        for contexts in (7, 8):
            for ab in (16, 24, 32):
                yield ports, 256, 256, 16, 16, ab, "none", 0, 32, 0, contexts


KEYS = "ports n0 n1 steps measure ab mode words lanes part contexts".split()
STAGES = "issue dp_result cpa root c_read c_due c_commit add sum fifo last_write".split()


def measure(binary, case):
    data = subprocess.check_output([binary, *map(str, case)], text=True, timeout=480)
    rows = [{k: v if k in ("ports", "mode") else int(v) for k, v in r.items()}
            for r in csv.DictReader(data.splitlines())]
    first = rows[0]
    result = dict(zip(KEYS, case))
    cycles = first["end"] - first["begin"]
    result["cycles"] = cycles
    for k in "peak_pool_B peer_reads peer_writes peer_wait peer_lost peer_max_gap".split():
        result[k] = first[k]
    result["peer_rate"] = round((first["peer_reads"] + first["peer_writes"])/cycles, 5)
    if first["peak_pool_B"] > 262144 or (case[7] > 0) != (result["peer_rate"] > 0):
        raise ValueError(case)
    total = retired = 0
    for i in (0, 1):
        group = [r for r in rows if r["client"] == i]
        r = group[0]
        if len(group) != r["retired_count"] or len(group) < case[4]:
            raise ValueError(case)
        rate = 3*r["products"]/cycles
        done = 48*128*case[1+i]*len(group)/cycles
        if not 0 < rate <= 384 or r["ab_reads"] > case[5]*cycles:
            raise ValueError(case)
        total += rate
        retired += done
        fields = dict(issue=round(rate, 4), retire=round(done, 4), ab_rate=round(r["ab_reads"]/cycles, 5))
        for k in ("retired_count", "bank_wait", "lost", "max_gap", "capacity_wait", "chain_wait",
                  "root_full", "root_wait_c", "operand_wait", "p99", "peak_tmem_B"):
            fields[k] = r[k]
        result.update({k+str(i): v for k, v in fields.items()})
        for j, t in enumerate(group):
            if (tuple(t[k] for k in KEYS) != case or t["sequence"] != r["sequence"] + j or
                    (t["begin"], t["end"]) != (first["begin"], first["end"]) or
                    not t["begin"] <= t["retire"] < t["end"]):
                raise ValueError(t)
            spans = [t[b]-t[a] for a, b in zip(STAGES, STAGES[1:])]
            t["lead"] = t["last_issue"]-t["issue"]
            t["tail"] = t["last_write"]-t["last_issue"]-1
            if min(spans) < 0 or t["lead"] < 0 or sum(spans)-t["lead"]-1 != t["tail"]:
                raise ValueError(t)
    result.update(total_issue=round(total, 4), total_retire=round(retired, 4))
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda case: measure(args.binary, case), cases()))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"summary.csv", [s for s, _ in results])
    write_csv(args.out/"events.csv", [r for _, group in results for r in group])
    meta = dict(binary_sha256=sha(args.binary), cases=len(results), warm_retired=4, frequency_GHz=1.5,
                source_sha256=fingerprint(Path(__file__).resolve(), ROOT/"scripts/common/experiment.py"),
                files={f: sha(args.out/f) for f in ("summary.csv", "events.csv")})
    (args.out/"provenance.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
