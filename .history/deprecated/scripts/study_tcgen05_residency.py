"""Compare M64 half-lane allocation and M128 A/B prefetch separately."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv


def cases():
    for ports in ("1r1w", "1rw"):
        for n in (8, 128, 136, 192, 256):
            for variant in ("base", "half"):
                yield "packing", ports, 64, n, max(12, 1024//n), 0, 0, 0, variant, ""
        for variant in ("base", "half"):
            yield "stagger", ports, 64, 256, 12, 77, 0, 0, variant, ""
            yield "chain", ports, 64, 256, 12, 0, 1, 0, variant, ""
            yield "control", ports, 128, 128, 8, 0, 0, 0, variant, ""
        for n, chains in ((128, 4), (256, 2)):
            yield "interleave", ports, 64, n, 16, 0, chains, 0, "half", ""
            yield "pressure", ports, 64, n, 16, 2, chains, 96, "half", ""
        for n in (136, 256):
            yield "prefetch", ports, 128, n, 12, 0, 0, 0, "base", ""
            for trigger in ("", "tail"):
                for variant in ("prefetch", "prefetch2", "prefetch3"):
                    yield "prefetch", ports, 128, n, 12, 0, 0, 0, variant, trigger
        for variant in ("base", "prefetch"):
            yield "negative", ports, 128, 128, 8, 0, 0, 0, variant, ""


def all_m64():
    for ports in ("1r1w", "1rw"):
        for n in range(8, 257, 8):
            yield "all_m64", ports, 64, n, max(16, 1024//n), 0, 0, 0, "half", ""


def measure(binary, case):
    sweep, ports, m, n, count, shift, chains, block, variant, trigger = case
    cmd = [binary, "capped", *map(str, case[1:-1])]
    if trigger:
        cmd.append(trigger)
    data = subprocess.check_output(cmd, text=True, timeout=300)
    row, = csv.DictReader(data.splitlines())
    packed = m == 64 and variant == "half"
    panels = {"prefetch": 1, "prefetch2": 2, "prefetch3": 3}.get(variant, 0)
    if int(row["pool_peak_B"]) > 262144 or int(row["end"])-int(row["start"]) != int(row["cycles"]):
        raise ValueError(case)
    for i in ("0", "1"):
        def value(field):
            return int(row[field+i])
        inputs = value("instructions")
        allocations = inputs//(4 if chains else 1)
        if (value("retired") < count or not 0 < float(row["issue"+i]) <= 384
                or value("peak_B") > 131072 or value("collector_B") != 1536+512*panels
                or value("low")+value("high") != (allocations if packed else 0)
                or value("words_a") != inputs*m*n or value("words_b") != inputs*m*n
                or value("hits") != panels*value("issued_prefetch")
                or value("early_words") != 128*value("hits")
                or bool(value("hits")) != (panels > 0 and n > 128)):
            raise ValueError((case, row))
    return {"sweep": sweep, "variant": variant, "trigger": trigger or ("dispatch" if panels else "-"), **row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"out"/"tcgen05_residency")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    binary = args.binary.resolve()
    script = Path(__file__).resolve()
    sources = (script, script.parent/"common"/"experiment.py")
    provenance = {"model_and_driver_sha256": fingerprint(*sources), "binary_sha256": sha(binary),
                  "frequency_ghz": 1.5, "minimum_warm_retirements_per_client": 4,
                  "block_contexts": 6, "instruction_slots": 2, "per_client_bytes": 131072}
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda case: measure(binary, case), cases()))
        coverage = list(pool.map(lambda case: measure(binary, case), all_m64()))
    if (fingerprint(*sources) != provenance["model_and_driver_sha256"]
            or sha(binary) != provenance["binary_sha256"]):
        raise RuntimeError("model, driver or executable changed during scan")
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"sweep.csv", rows)
    write_csv(args.out/"m64_all.csv", coverage)
    (args.out/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")


if __name__ == "__main__":
    main()
