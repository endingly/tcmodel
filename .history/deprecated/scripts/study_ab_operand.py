"""五阶段 A/B 复用实验。核对全程发射轨迹、退休、读量和第三客户端进展。"""
import argparse
import csv
import io
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv


def cases():
    base = 128, 256, 1, 8, "auto", "none", 0

    def case(stage, mode="panel", b="separate", depth=16, banks=0, port="r", slots=3,
             stages=3, slow=0, stream=base):
        return (stage, *stream, mode, b, depth, banks, port, stages, slots, slow)

    for stream in (base, (64, 8, 1, 8, "auto", "none", 0),
                   (128, 136, 2, 8, "auto", "fixed", 0),
                   (128, 256, 4, 8, "auto", "load", 2)):
        yield case(1, "original", depth=128, stream=stream)
        for depth in (128, 16, 8):
            yield case(1, depth=depth, stream=stream)
    for banks, port in ((4, "r"), (8, "rw"), (8, "r"), (8, "rr"), (16, "rw"),
                        (16, "r"), (16, "rr"), (32, "r"), (64, "r"), (8, "rrrr")):
        yield case(2, banks=banks, port=port)
    for a in ("worker", "partition"):
        for slots in (1, 2, 3):
            yield case(3, a, slots=slots)
        yield case(3, a, banks=8)
    for a in ("panel", "worker", "partition"):
        for b in ("cast", "replay"):
            for slow in (0, 1):
                yield case(4, a, b, slow=slow)
                yield case(4, a, b, banks=8, slow=slow)
        yield case(4, a, slow=1)
    for banks, port in ((4, "r"), (4, "rr"), (8, "rw"), (8, "rr"), (16, "r"),
                        (16, "rw"), (32, "r")):
        yield case(5, "partition", "cast", banks=banks, port=port)
    for slots in (1, 2):
        yield case(5, "partition", "cast", banks=8, slots=slots)
    for stages in (1, 2, 3, 4, 5, 6, 8):
        yield case(5, "merged", "cast", stages=stages)
        yield case(5, "merged", "cast", stages=stages, banks=64)
    for banks, port in ((8, "rr"), (16, "rr"), (32, "rr"), (64, "rw")):
        yield case(5, "merged", "cast", banks=banks, port=port)
    for m, n, steps, peer, head, slow, count in (
            (64, 8, 1, "none", 0, 0, 8), (64, 40, 2, "fixed", 0, 0, 8),
            (128, 136, 2, "fixed", 0, 0, 8), (128, 256, 2, "none", 0, 0, 8),
            (128, 256, 4, "load", 0, 0, 8), (128, 256, 4, "load", 2, 0, 8),
            (128, 256, 4, "load", 2, 1, 8), (128, 256, 1, "none", 0, 0, 32)):
        stream = m, n, steps, count, "auto", peer, head
        for a, b, banks in (("panel", "separate", 0), ("partition", "cast", 8),
                            ("partition", "replay", 8), ("merged", "cast", 64)):
            yield case(5, a, b, banks=banks, slow=slow, stream=stream)


def run(exe, case):
    phase, *args = case
    m, n, steps, count, residence, peer, head, mode, b, depth, banks, port, stages, slots, slow = args
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace"
        p = subprocess.run([exe, *map(str, args), trace], capture_output=True, text=True, timeout=900)
        if p.returncode:
            raise RuntimeError((case, p.stdout, p.stderr))
        row, = csv.DictReader(io.StringIO(p.stdout))
        digest = sha(trace)
    dt = int(row["end"]) - int(row["begin"])
    if (tuple(row.values())[:7] != tuple(map(str, args[:7])) or
            int(row["smem"]) > 32 * dt or
            (peer == "fixed" and not all(int(row[k]) == 16 * dt for k in ("peer_reads", "peer_writes")))):
        raise ValueError((case, row))
    for operand in ("a", "b"):
        for kind in ("in", "out"):
            key = operand + "_" + kind + "_"
            masks = [tuple(map(int, pair.split("="))) for pair in row[key+"masks"].split("|") if pair]
            if (sum(v for k, v in masks) != int(row[key+"lines"]) or
                    sum(k.bit_count()*8*v for k, v in masks) != int(row[key+"words"])):
                raise ValueError((case, key))
    row.update(phase=phase, mode=mode, delivery=b, depth=depth, banks=banks, port=port,
               stages=stages, slots=slots, slow=slow, trace_sha256=digest, cycles=dt,
               issue_gflops=round(int(row["products"])*3/dt, 4),
               retire_gflops=round(m*n*count*48/dt, 4),
               whole_gflops=round(m*n*int(row["total"])*48/int(row["cycles_all"]), 4))
    for key in ("smem", "peer_reads", "peer_writes", "a_win_words", "b_win_words",
                "a_win_reads", "b_win_reads"):
        row[key+"_Bpc"] = round(int(row[key])*(32 if key.endswith("win_reads") else 4)/dt, 4)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/ab_operand")
    parser.add_argument("--jobs", type=int, default=12)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    source = fingerprint(Path(__file__).resolve())
    configs = list(cases())
    rows = []
    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        for i, row in enumerate(pool.map(lambda c: run(exe, c), configs)):
            rows.append(row)
            if i % 4 == 3 and row["phase"] == 1:
                baseline, deep, small, tiny = rows[-4:]
                for key in ("trace_sha256", "cycles_all", "peer_reads", "peer_writes"):
                    if not baseline[key] == deep[key] == small[key]:
                        raise ValueError((i, key))
                if int(small["peak_reserved"]) != 16 or int(small["peak_channel"]) != 8:
                    raise ValueError(small)
            if i % 8 == 7:
                print(i+1, "/", len(configs), flush=True)
    if fingerprint(Path(__file__).resolve()) != source:
        raise RuntimeError("sources changed during sweep")
    opts.out.mkdir(exist_ok=True, parents=True)
    path = opts.out / "sweep.csv"
    write_csv(path, rows)
    meta = dict(rows=len(rows), source=source, executable=sha(exe), sweep=sha(path))
    (opts.out / "metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
