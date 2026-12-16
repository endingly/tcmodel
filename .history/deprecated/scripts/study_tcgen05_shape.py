"""One resident, dense, single-CTA FP16 pipeline. Keep the three resource sweeps separate."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv


def cases():
    targets = [(64, 8), (128, 128)]
    shapes = targets + [(64, 24), (64, 64), (64, 256), (128, 8), (128, 80), (128, 256)]
    for m, n in shapes:
        yield "shape", m, n, 7, 32, 7
        yield "combined", m, n, 6, 32, 2
    for m, n in targets:
        for contexts in (1, 2, 3, 4, 5, 6, 8):
            yield "contexts", m, n, contexts, 32, 7
        for words in (8, 12, 16, 20, 24):
            yield "bandwidth", m, n, 7, words, 7
        for slots in (1, 2, 3, 4):
            yield "instructions", m, n, 7, 32, slots


def measure(binary, case):
    sweep, m, n, contexts, words, slots = case
    count = max(16, 131072 // (m * n))
    cmd = [binary, *map(str, (m, n, contexts, count, words, slots))]
    data = subprocess.check_output(cmd, text=True, timeout=300)
    row, = csv.DictReader(data.splitlines())
    if (int(row["tiles"]) != m*n//128 or int(row["partition_words_each_dir"]) != m*n//4
            or float(row["issue_gflops"]) > 384 or int(row["peak_blocks"]) > contexts
            or int(row["peak_instructions"]) > slots):
        raise RuntimeError(f"invalid counters for {case}: {row}")
    return {"sweep": sweep, **row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"out"/"tcgen05_shape")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    binary = args.binary.resolve()
    script = Path(__file__).resolve()
    sources = (script, script.parent/"common"/"experiment.py")
    provenance = {"model_and_driver_sha256": fingerprint(*sources), "binary_sha256": sha(binary),
                  "frequency_ghz": 1.5, "warmup_instructions": 8, "tail": "instruction_slots"}
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda case: measure(binary, case), cases()))
    if fingerprint(*sources) != provenance["model_and_driver_sha256"] or sha(binary) != provenance["binary_sha256"]:
        raise RuntimeError("model, driver or executable changed during scan")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"sweep.csv", results)
    (args.out/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")


if __name__ == "__main__":
    main()
