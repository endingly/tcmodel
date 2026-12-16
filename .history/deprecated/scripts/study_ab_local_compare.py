"""对照本地 8×1R1W 和 4×2R1W，复测块仲裁与返回深度。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_local import run


def cases():
    for layout, local in (("row8", "r"), ("row4", "rr")):
        for stream in ("mixed", "fixed", "stress", "pause"):
            # The 16-word rotating baseline is already in sweep.csv.
            for depth in (24, 32, 64, 128):
                yield stream, layout, local, "rotate", depth, "r"
            for policy in ("oldest", "cast"):
                yield stream, layout, local, policy, 16, "r"
            for depth in (16, 32):
                yield stream, layout, local, "rotate", depth, "rr"
        for stream in ("wide", "early", "n136"):
            yield stream, layout, local, "rotate", 32, "r"
        yield "long", layout, local, "rotate", 16, "r"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/ab_local")
    parser.add_argument("--jobs", type=int, default=10)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    files = (Path(__file__).resolve(), ROOT / "scripts/study_ab_local.py")
    source = fingerprint(*files)
    configs = list(cases())
    rows = []
    with ThreadPoolExecutor(opts.jobs) as pool:
        for row in pool.map(lambda c: run(exe, c), configs):
            rows.append(row)
            if len(rows) % 8 == 0:
                print(len(rows), "/", len(configs), flush=True)
    if fingerprint(*files) != source:
        raise RuntimeError("sources changed during sweep")
    opts.out.mkdir(parents=True, exist_ok=True)
    path = opts.out / "compare.csv"
    write_csv(path, rows)
    meta = dict(rows=len(rows), source=source, executable=sha(exe), compare=sha(path))
    (opts.out / "compare.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
