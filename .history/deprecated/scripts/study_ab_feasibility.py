"""A 寄存文件与共享块分层仲裁的配对计时，复用端口实验的流定义。"""
import argparse
import csv
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_local import STREAMS


def cases():
    # Controls separate physical data placement, priority logic and added latency.
    for stream in (*STREAMS, "single8"):
        for config in ("sort", "exact", "base", "pipe"):
            yield stream, config
        if stream in ("wide", "early", "mixed", "fixed", "stress", "single8", "pause"):
            for config in ("row8", "q8", "q4", "age3", "rr64", "pipe64"):
                yield stream, config
        if stream in ("wide", "early", "fixed", "mixed"):
            yield stream, "pipe16"
            yield stream, "pipe24"


def run(exe, case):
    stream, name = case
    m, n, steps, count, peer, head, slow = STREAMS["n8" if stream == "single8" else stream]
    single = stream == "single8"
    layout, local = ("row8", "r") if name == "row8" else ("row4", "rr")
    policy = {"sort": "oldest", "rr64": "rotate"}.get(name, "tree")
    age_bits = 0 if name in ("sort", "exact", "rr64") else 3 if name == "age3" else 5
    pipe = int(name.startswith("pipe"))
    q = {"q4": 4, "q8": 8}.get(name, 16)
    depth = {"rr64": 64, "pipe64": 64, "pipe16": 16, "pipe24": 24}.get(name, 32)
    args = (m, n, steps, count, "single" if single else "auto", peer, 2 if single else head,
            "partition", "cast", depth, 8, "r", 3, 3, slow)
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace"
        cmd = [exe, *map(str, args), trace, layout, local, policy, str(age_bits), str(pipe), str(q)]
        result = subprocess.run(cmd, text=True, capture_output=True, timeout=900)
        if result.returncode:
            raise RuntimeError((case, result.stdout, result.stderr))
        r, = csv.DictReader(io.StringIO(result.stdout))
        digest = sha(trace)
    v = {k: int(x) for k, x in r.items() if x.isdecimal()}
    dt = v["end"] - v["begin"]
    if (v["reg_reads"] != v["local_reads"] + v["local_broadcasts"] or
            v["reg_writes"] != v["a_reads"] or v["reg_writes"] * 8 != v["a_out_words"] or
            v["bit_flips"] > v["reg_writes"] * 256 or v["peak_reserved"] > depth or
            v["peak_request_lines"] > q or v["peak_source"] > 8 or v["peak_delayed"] > 16 or
            v["delayed_rows"] != pipe*v["response_rows"] or
            (layout == "row4" and v["local_read_wait"]) or
            (peer == "fixed" and not v["peer_reads"] == v["peer_writes"] == dt*16)):
        raise ValueError(case)
    return dict(stream=stream, config=name, layout=layout, policy=policy, age_bits=age_bits,
                pipe=pipe, q_lines=q, depth=depth, slow=slow, cycles=dt,
                issue_gflops=round(3*v["products"]/dt, 4),
                retire_gflops=round(48*m*n*count/dt, 4),
                whole_gflops=round(48*m*n*v["total"]/v["cycles_all"], 4),
                peer_read_Bpc=round(4*v["peer_reads"]/dt, 4),
                peer_write_Bpc=round(4*v["peer_writes"]/dt, 4), trace_sha256=digest, **r)


def verify(rows, reference):
    indexed = {(r["stream"], r["config"]): r for r in rows}
    for r in rows:
        key = r["stream"]
        if r["config"] in ("exact", "base"):
            baseline = indexed[key, "sort"]
            if r["config"] == "exact" or (r["config"] == "base" and r["age_clipped"] == "0"):
                for k in ("trace_sha256", "cycles_all", "a_reads", "b_reads", "bank_wait",
                          "sink_wait", "reg_reads", "reg_writes", "bit_flips", "local_write_wait",
                          "peer_reads", "peer_writes", "peak_reserved"):
                    if r[k] != baseline[k]:
                        raise ValueError((key, r["config"], k, r[k], baseline[k]))
    for r in reference:
        if r["policy"] != "oldest":
            continue
        x = indexed[r["stream"], "sort" if r["layout"] == "row4" else "row8"]
        for k in ("trace_sha256", "cycles_all", "local_reads", "local_write_wait",
                  "bank_wait", "peer_reads", "peer_writes"):
            if x[k] != r[k]:
                raise ValueError((x["stream"], x["config"], k, x[k], r[k]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/ab_feasibility")
    parser.add_argument("--jobs", type=int, default=10)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    old = ROOT / "docs/experiments/ab_local/joint.csv"
    files = (Path(__file__).resolve(), ROOT / "scripts/study_ab_local.py")
    source = fingerprint(*files)
    configs = list(cases())
    rows = []
    with ThreadPoolExecutor(opts.jobs) as pool:
        for row in pool.map(lambda c: run(exe, c), configs):
            rows.append(row)
            if len(rows) % 8 == 0:
                print(len(rows), "/", len(configs), flush=True)
    with old.open() as f:
        verify(rows, list(csv.DictReader(f)))
    if fingerprint(*files) != source:
        raise RuntimeError("sources changed during sweep")
    opts.out.mkdir(parents=True, exist_ok=True)
    path = opts.out / "sweep.csv"
    write_csv(path, rows)
    meta = dict(rows=len(rows), source=source, executable=sha(exe), sweep=sha(path), baseline=sha(old))
    (opts.out / "metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
