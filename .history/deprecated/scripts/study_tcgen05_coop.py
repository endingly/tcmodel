"""复现八条 FP16 流水协作、双组和共享存储对照。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import subprocess

from common.experiment import ROOT, fingerprint, sha, write_csv


def cases():
    def case(topology="eight", feed="reuse", port="1r1w", m=128, n=256,
             steps=1, chains=1, count=8, contexts=12, stages=4, peer="none", kib=256):
        return tuple(map(str, (topology, feed, port, m, n, steps, chains, count,
                               contexts, stages, peer, kib)))

    for port in ("1r1w", "1rw"):
        for topology in ("eight", "split"):
            for feed in ("plain", "reuse"):
                for contexts in (6, 12):
                    yield case(topology, feed, port, contexts=contexts)
            for peer in ("reserve", "load"):
                yield case(topology, port=port, peer=peer)
            for m, n in ((64, 8), (64, 256), (128, 136), (128, 256)):
                for steps, chains in ((1, 1), (4, 1), (4, 2)):
                    yield case(topology, port=port, m=m, n=n, steps=steps, chains=chains)
        for contexts in (6, 7, 8, 9, 10, 11, 12, 16):
            for stages in (3, 4):
                yield case(port=port, contexts=contexts, stages=stages)
        for stages in (1, 2, 6, 8):
            yield case(port=port, stages=stages)
        for contexts in (8, 9, 12):
            yield case(port=port, contexts=contexts, stages=3, count=32)
        yield case(port=port, kib=228)
        for n in (128, 224, 232, 256):
            for peer in ("none", "reserve", "load"):
                yield case(port=port, n=n, peer=peer)
        for steps in (2, 4, 8):
            yield case(port=port, steps=steps)
            yield case(port=port, steps=steps, chains=2, count=16)
        for n in range(8, 257, 8):
            for m in (64, 128):
                yield case(port=port, m=m, n=n)


def run(exe, args):
    p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=600)
    if p.returncode:
        raise RuntimeError((args, p.stdout, p.stderr))
    row, = csv.DictReader(io.StringIO(p.stdout))
    if tuple(row.values())[:12] != args:
        raise ValueError((args, row))
    c = {k: int(v) for k, v in row.items() if k not in ("topology", "feed", "ports", "peer")}
    dt = c["end"] - c["begin"]
    products = [c[f"products{i}"] for i in range(8)]
    valid = (dt > 0 and c["count"] == c["retired"] and c["products"] == sum(products)
             and max(products) <= dt * 128 and c["smem_reads"] <= dt * 32
             and c["delivered"] <= dt * 128 and c["peak_tmem"] <= 262144
             and c["peak_ab"] <= c["smem_kib"] * 1024 and c["peak_stages"] <= c["stages"]
             and all(sum(c[f"p{i}_{op}"] for i in range(4)) == c[op] for op in ("reads", "writes"))
             and (min(c["peer_reads"], c["peer_writes"]) > 0 if row["peer"] == "load"
                  else c["peer_reads"] == c["peer_writes"] == 0))
    for i in range(4):
        reads = c[f"p{i}_reads"] + (0 if i else c["peer_reads"])
        writes = c[f"p{i}_writes"] + (0 if i else c["peer_writes"])
        valid &= (reads + writes if row["ports"] == "1rw" else max(reads, writes)) <= 32 * dt
    if not valid:
        raise ValueError(row)
    row["cycles"] = dt
    row["issue_gflops"] = round(3 * c["products"] / dt, 4)
    row["retire_gflops"] = round(48 * c["m"] * c["n"] * c["retired"] / dt, 4)
    for key in ("smem_reads", "delivered", "reads", "writes", "peer_reads", "peer_writes"):
        row[key + "_Bpc"] = round(4 * c[key] / dt, 4)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/tcgen05_coop")
    parser.add_argument("--jobs", type=int, default=8)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_coop_study"
    args = list(dict.fromkeys(cases()))

    def signature():
        return {"sources": fingerprint(Path(__file__).resolve(), ROOT / "scripts/common/experiment.py"),
                "executable": sha(exe)}

    before = signature()
    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        rows = list(pool.map(lambda a: run(exe, a), args))
    if signature() != before:
        raise RuntimeError("sources or executable changed during scan")
    opts.out.mkdir(exist_ok=True, parents=True)
    table = opts.out / "sweep.csv"
    write_csv(table, rows)
    info = {**before, table.name: sha(table), "rows": len(rows), "GHz": 1.5,
            "warm_retired": 4, "peak_gflops": 3072, "command_columns": list(rows[0])[:12]}
    (opts.out / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
