"""八条流水的 TMEM 端口、调度与私有累加实验。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import subprocess

from common.experiment import ROOT, fingerprint, sha, write_csv


def cases():
    for port in ("1rw", "1r1w", "ideal"):
        def case(mode="base", kib=0, n=256, steps=4, chains=1, count=8, res="single", peer="load"):
            return tuple(map(str, (mode, port, kib, n, steps, chains, count, res, peer)))

        if port != "ideal":
            for n in (128, 256):
                for peer in ("none", "reserve", "load"):
                    yield case(n=n, steps=1, res="auto", peer=peer)
            for chains in (1, 2):
                yield case(res="auto", peer="none", chains=chains)
        for peer in ("none", "reserve", "load"):
            yield case(steps=1, peer=peer)
            for mode in ("base", "prefetch", "segment"):
                yield case(mode, peer=peer)
        if port != "ideal":
            for size in (4, 8, 16, 32):
                for mode in ("tags", "queue", "prefix", "paired", "forward"):
                    yield case(mode, size)
            for size in (128, 256):
                for peer in ("none", "reserve", "load"):
                    yield case("resident", size, peer=peer)
                for steps in (1, 2, 8):
                    yield case("resident", size, steps=steps)
            for mode, size in (("queue", 32), ("prefix", 32), ("forward", 32),
                               ("resident", 128), ("resident", 256)):
                yield case(mode, size, count=32)
            for steps in (2, 8):
                yield case("segment", steps=steps)
        for mode in ("base", "segment"):
            yield case(mode, count=32)
        yield case("segment", steps=8, count=32)


def run(exe, args):
    p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=600)
    if p.returncode:
        raise RuntimeError((args, p.stdout, p.stderr))
    row, = csv.DictReader(io.StringIO(p.stdout))
    if tuple(row.values())[:9] != args:
        raise ValueError(args)
    c = {k: int(v) for k, v in row.items() if k not in ("mode", "ports", "residency", "peer")}
    dt = c["cycles"]
    words = c["count"] * 128 * c["n"]
    total = c["total_steps"] * 128 * c["n"]
    if not (dt > 0 and c["retired"] == c["count"] and c["products"] <= 1024 * dt
            and c["smem"] <= 32 * dt and c["delivered"] <= 128 * dt
            and c["peak_tmem"] <= 262144 and c["local_peak"] <= 256 * c["kib"]
            and c["total_local_reads"] == c["total_local_writes"]
            and total == c["verified"] == c["total_reads"] + c["total_local_reads"]
            and total == c["total_writes"] + c["total_local_writes"]
            and c["total_steps"] == 4 + c["count"] + c["drain_steps"]
            and c["drain_mma"] <= c["drain_all"]
            and (min(c["peer_reads"], c["peer_writes"]) > 0 if row["peer"] == "load"
                 else c["peer_reads"] == c["peer_writes"] == 0)):
        raise ValueError(row)
    if row["ports"] == "1rw" and c["reads"] + c["writes"] + c["peer_reads"] + c["peer_writes"] > dt * 128:
        raise ValueError(row)
    row["issue_gflops"] = round(c["products"] * 3 / dt, 4)
    row["retire_gflops"] = round(words * 48 / dt, 4)
    for k in ("reads", "writes", "smem", "local_reads", "local_writes", "peer_reads", "peer_writes"):
        row[k + "_Bpc"] = round(c[k] * 4 / dt, 4)
    row["hit_pct"] = round(100 * c["total_local_reads"] / total, 4)
    row["shared_KiB_per_step"] = round((c["total_reads"] + c["total_writes"]) / 256 / c["total_steps"], 4)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/tmem_private")
    parser.add_argument("--jobs", type=int, default=8)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tmem_private_study"
    baseline = ROOT / "docs/experiments/tcgen05_coop/candidate.csv"
    args = list(dict.fromkeys(cases()))

    def signature():
        return {"sources": fingerprint(Path(__file__).resolve(), ROOT / "scripts/common/experiment.py"),
                "executable": sha(exe), "baseline": sha(baseline)}

    before = signature()
    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        rows = list(pool.map(lambda a: run(exe, a), args))
    if before != signature():
        raise RuntimeError("source or executable changed")
    with baseline.open() as f:
        old = list(csv.DictReader(f))
    for r in rows:
        if r["residency"] == "auto":
            ref, = [b for b in old if b["m"] == "128" and all(b[k] == r[k] for k in
                    ("ports", "n", "steps", "chains", "count", "peer"))]
            for k in ("cycles", "products", "reads", "writes", "peer_reads", "peer_writes", "root_full"):
                if ref[k] != r[k]:
                    raise ValueError((r, k, ref[k]))
    opts.out.mkdir(exist_ok=True, parents=True)
    table = opts.out / "sweep.csv"
    write_csv(table, rows)
    info = {**before, table.name: sha(table), "rows": len(rows), "GHz": 1.5, "warm_retired": 4,
            "command_columns": list(rows[0])[:9]}
    (opts.out / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
