"""Reproduce shared-TMEM capacity, phase and dependency comparisons."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv


def cases():
    for ports in ("1r1w", "1rw"):
        for n in (128, 256):
            for policy in ("private", "private1", "capped", "dynamic"):
                yield "capacity", policy, ports, 128, n, 12, 0, 0, 0
        for policy in ("capped", "dynamic"):
            for shift in (2, 77):
                yield "startup", policy, ports, 128, 256, 8, shift, 0, 0
        for policy in ("private", "private1", "capped", "dynamic"):
            yield "rounding", policy, ports, 64, 136, 16, 0, 0, 0
        for policy in ("private", "capped", "dynamic"):
            for chains, block in ((0, 0), (1, 0), (4, 0), (0, 96)):
                yield "dependencies", policy, ports, 64, 8, 128, 0, chains, block
        for shift in (*range(1, 17), 24, 32, 48, 64):
            yield "phase", "dynamic", ports, 64, 8, 128, shift, 0, 0


def measure(binary, case):
    sweep, policy, _, m, n, count, shift, chains, block = case
    output = subprocess.check_output([binary, *map(str, case[1:])], text=True, timeout=300)
    row, = csv.DictReader(output.splitlines())
    shared = not policy.startswith("private")
    assert int(row["cycles"]) == int(row["end"]) - int(row["start"]) > 0
    assert int(row["pool_peak_B"]) <= (256 if shared else 512)*1024
    for i in ("0", "1"):
        retired = int(row["retired"+i])
        assert retired >= count and 0 < float(row["issue"+i]) <= 384
        assert abs(48*m*n*retired/int(row["cycles"]) - float(row["retire"+i])) < 1e-5
        if policy == "capped":
            assert int(row["peak_B"+i]) <= 128*1024
        if not shared:
            assert int(row["lost"+i]) == 0 and int(row["arbitration"+i]) == 0
    if not shift and shared:
        assert (int(row["first0"]), int(row["first1"])) == (0, 1)
    if chains == 0 and not block and m == 128 and n == 256 and shift:
        assert (int(row["first1"]) == shift) == (policy == "capped")
    return {"sweep": sweep, **row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"out"/"tcgen05_shared")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    binary = args.binary.resolve()
    script = Path(__file__).resolve()
    sources = (script, script.parent/"common"/"experiment.py")
    provenance = {"model_and_driver_sha256": fingerprint(*sources), "binary_sha256": sha(binary),
                  "frequency_ghz": 1.5, "minimum_warm_retirements_per_client": 4,
                  "block_contexts": 6, "instruction_slots": {"private1": 1, "others": 2}}
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda case: measure(binary, case), cases()))
    if (fingerprint(*sources) != provenance["model_and_driver_sha256"]
            or sha(binary) != provenance["binary_sha256"]):
        raise RuntimeError("model, driver or executable changed during scan")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"sweep.csv", rows)
    (args.out/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")


if __name__ == "__main__":
    main()
