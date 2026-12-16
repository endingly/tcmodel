"""复核 B 主线及链头 A/B 提前装填。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv


def cases():
    for peer in ("none", "reserve", "fixed", "load"):
        for depth in (0, 1, 2, 3):
            yield 128, 256, 4, 8, "auto", peer, depth
    for depth in (0, 2, 3):
        yield 128, 256, 4, 8, "single", "none", depth
        for steps in (1, 2, 8):
            yield 128, 256, steps, 8, "auto", "load", depth
        for m, n in ((64, 8), (64, 40), (128, 128), (128, 136)):
            yield m, n, 4, 8, "auto", "fixed", depth
            yield m, n, 4, 8, "single", "fixed", depth
        yield 128, 256, 4, 32, "auto", "load", depth
    yield 128, 256, 1, 8, "auto", "none", 0


def run(exe, case):
    args = tuple(map(str, case))
    m, n, steps, count, residence, peer, depth = case
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "events.csv"
        p = subprocess.run([exe, *args, trace], capture_output=True, text=True, timeout=600)
        if p.returncode:
            raise RuntimeError((args, p.stdout, p.stderr))
        row, = csv.DictReader(io.StringIO(p.stdout))
        with trace.open() as f:
            events = list(csv.DictReader(f))
    if tuple(row.values())[:7] != args:
        raise ValueError(row)
    c = {k: int(v) for k, v in row.items() if k not in ("residence", "peer")}
    dt = c["end"] - c["begin"]
    missing = dt * 64 - c["products"] // 16
    if not (c["total"] == len(events) and c["retired"] == count
            and 64 * c["empty"] + c["partial"] <= missing <= 64 * c["empty"] + 63 * c["partial"]
            and c["smem"] <= dt * 32 and c["peak_tmem"] <= 262144 and c["peak_slots"] <= 2
            and (peer != "fixed" or c["peer_reads"] == c["peer_writes"] == 16 * dt)):
        raise ValueError(row)
    for i, event in enumerate(events):
        if int(event["seq"]) != i or int(event["step"]) != i % steps:
            raise ValueError(event)
        if i:
            prev = events[i - 1]
            gap = int(event["issue"]) - int(prev["last_issue"]) - 1
            event["gap"] = gap
            event["dispatch_before_retire"] = int(prev["retire"]) - int(event["dispatch"])
        event.update(dict(zip(list(row)[:7], args)))
    row["cycles"] = dt
    row["issue_gflops"] = round(c["products"] * 3 / dt, 4)
    row["retire_gflops"] = round(48 * m * n * count / dt, 4)
    row["missing_dp16"] = missing
    for key in ("smem", "peer_reads", "peer_writes"):
        row[key + "_Bpc"] = round(4 * c[key] / dt, 4)
    row["head_gap"] = events[steps]["gap"]
    return row, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/tcgen05_chain_head")
    parser.add_argument("--jobs", type=int, default=8)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    old = ROOT / "docs/experiments/tmem_private/sweep.csv"

    def signature():
        return {"sources": fingerprint(Path(__file__).resolve(), ROOT / "scripts/common/experiment.py"),
                "executable": sha(exe), "baseline": sha(old)}

    before = signature()
    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        results = list(pool.map(lambda a: run(exe, a), cases()))
    if signature() != before:
        raise RuntimeError("sources or executable changed")
    rows = [r for r, events in results]
    events = [e for _, batch in results for e in batch]
    with old.open() as f:
        baseline = list(csv.DictReader(f))
    for row in rows:
        if (row["m"], row["n"], row["head_tiles"], row["steps"], row["peer"]) == (
                "128", "256", "0", "4", "load"):
            ref, = [r for r in baseline if r["mode"] == "segment" and r["ports"] == "1r1w"
                    and all(row[k] == r[k] for k in ("n", "steps", "peer", "count"))]
            for k in ("cycles", "products", "reads", "writes", "smem", "root_full", "peer_reads", "peer_writes"):
                if int(row[k]) != int(ref[k]):
                    raise ValueError((k, row[k], ref[k]))
    opts.out.mkdir(exist_ok=True, parents=True)
    paths = [opts.out / name for name in ("sweep.csv", "events.csv")]
    write_csv(paths[0], rows)
    write_csv(paths[1], events)
    info = {**before, **{p.name: sha(p) for p in paths}, "rows": len(rows), "events": len(events),
            "GHz": 1.5, "warm_retired": 4, "command_columns": list(rows[0])[:7]}
    (opts.out / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
