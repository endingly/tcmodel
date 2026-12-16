"""分区 A 本地端口、共享块仲裁与响应 FIFO 的配对实验。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv


# M, N, steps, measured, peer, prefetched tiles, paused collector.
STREAMS = {
    "n8": (64, 8, 1, 8, "none", 0, 0),
    "alias": (64, 8, 1, 8, "none", 0, 1),
    "tail": (64, 40, 2, 8, "fixed", 0, 0),
    "n136": (128, 136, 2, 8, "fixed", 0, 0),
    "mixed": (128, 136, 4, 8, "fixed", 2, 1),
    "wide": (128, 256, 1, 8, "none", 0, 0),
    "short": (128, 256, 2, 8, "none", 0, 0),
    "load": (128, 256, 4, 8, "load", 0, 0),
    "early": (128, 256, 4, 8, "load", 2, 0),
    "pause": (128, 256, 1, 8, "none", 0, 1),
    "stress": (128, 256, 4, 8, "load", 2, 1),
    "fixed": (128, 256, 4, 8, "fixed", 2, 1),
    "long": (128, 256, 1, 32, "none", 0, 0),
}


def cases():
    for stream in STREAMS:
        for layout, local in (("ideal", "r"), ("row8", "r"), ("skew8", "r"),
                              ("slot4", "r"), ("slot8", "r"), ("row4", "rr")):
            if stream == "long" and layout not in ("ideal", "slot4"):
                continue
            yield stream, layout, local, "rotate", 16, "r"
        if stream in ("alias", "mixed", "wide", "early", "stress"):
            for layout, local in (("row4", "r"), ("row8", "rw"), ("slot4", "rw")):
                yield stream, layout, local, "rotate", 16, "r"
    for stream in ("mixed", "pause", "fixed", "stress"):
        for policy in ("rotate", "oldest", "cast"):
            for depth in (16, 32):
                if (policy, depth) != ("rotate", 16):
                    yield stream, "slot4", "r", policy, depth, "r"
        for depth in (24, 64, 128):
            yield stream, "slot4", "r", "rotate", depth, "r"
        for depth in (16, 32, 64, 128):
            yield stream, "slot4", "r", "rotate", depth, "rr"
    for stream in ("wide", "early", "n136"):
        for policy in ("oldest", "cast"):
            yield stream, "slot4", "r", policy, 16, "r"


def run(exe, case):
    stream, layout, local, policy, depth, port = case
    m, n, steps, count, peer, head, slow = STREAMS[stream]
    args = (m, n, steps, count, "auto", peer, head, "partition", "cast", depth, 8, port, 3, 3, slow)
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace"
        cmd = [exe, *map(str, args), trace, layout, local, policy]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        if p.returncode:
            raise RuntimeError((case, p.stdout, p.stderr))
        r, = csv.DictReader(io.StringIO(p.stdout))
        digest = sha(trace)
    v = {k: int(x) for k, x in r.items() if x.isdecimal()}
    dt = v["end"] - v["begin"]
    if (v["retired"] != count or v["peak_reserved"] > depth or
            v["local_reads"] + v["local_broadcasts"] != v["a_root_lines"] or
            v["local_reads"] != v["a_root_unique"] or v["local_writes"] != v["a_reads"] or
            v["local_peak_slots"] > 3 or v["local_peak_writes"] > 4 or
            v["local_peak_reads"] > 8 or v["smem"] > dt*32 or
            v["local_rw_wait"] > v["local_write_wait"] + v["local_read_wait"] or
            (peer == "fixed" and not v["peer_reads"] == v["peer_writes"] == dt*16) or
            (layout != "ideal" and (v["local_peak_bank_writes"] > 1 or
                                    v["local_peak_bank_reads"] > (2 if local == "rr" else 1))) or
            (layout in ("ideal", "slot8") and (v["local_read_wait"] or v["local_write_wait"]))):
        raise ValueError((case, r))
    return dict(stream=stream, layout=layout, local_port=local, policy=policy, depth=depth,
                block_port=port, slow=slow, cycles=dt, issue_gflops=round(3*v["products"]/dt, 4),
                retire_gflops=round(48*m*n*count/dt, 4),
                whole_gflops=round(48*m*n*v["total"]/v["cycles_all"], 4),
                peer_read_Bpc=round(4*v["peer_reads"]/dt, 4),
                peer_write_Bpc=round(4*v["peer_writes"]/dt, 4), trace_sha256=digest, **r)


def verify(rows, old):
    by_case = {(r["stream"], r["layout"], r["local_port"], r["policy"],
                r["depth"], r["block_port"]): r for r in rows}
    if len(rows) != len(by_case):
        raise ValueError("duplicate case")
    def ref(stream, layout):
        return by_case[stream, layout, "r", "rotate", 16, "r"]
    for stream, params in STREAMS.items():
        ideal = ref(stream, "ideal")
        if stream != "long" and ref(stream, "slot8")["trace_sha256"] != ideal["trace_sha256"]:
            raise ValueError(("full sharding mismatch", stream))
        if stream in ("alias", "mixed", "fixed"):
            continue
        baseline = next(r for r in old if r["mode"] == "partition" and r["delivery"] == "cast"
                        and r["depth"] == "16" and r["banks"] == "8" and r["port"] == "r"
                        and r["slots"] == "3" and r["stages"] == "3" and
                        tuple(r[k] for k in ("m", "n", "steps", "count", "peer", "head_tiles",
                                              "slow")) == tuple(map(str, params)))
        for k in ("trace_sha256", "cycles_all", "peer_reads", "peer_writes", "bank_wait",
                  "a_root_lines", "a_root_unique", "peak_response", "sink_wait"):
            if ideal[k] != baseline[k]:
                raise ValueError((stream, k, ideal[k], baseline[k]))
    if any(ref(stream, "ideal")["local_first_alias"] != at
           for stream, at in (("alias", "117"), ("mixed", "1025"))):
        raise ValueError("local write alias was not reproduced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/ab_local")
    parser.add_argument("--jobs", type=int, default=12)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_chain_head_study"
    old = ROOT / "docs/experiments/ab_operand/sweep.csv"
    script = Path(__file__).resolve()
    source = fingerprint(script)
    configs = list(cases())
    rows = []
    opts.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(opts.jobs) as pool:
        for row in pool.map(lambda c: run(exe, c), configs):
            rows.append(row)
            if len(rows) % 8 == 0:
                print(len(rows), "/", len(configs), flush=True)
    with old.open() as f:
        verify(rows, list(csv.DictReader(f)))
    if fingerprint(script) != source:
        raise RuntimeError("sources changed during sweep")
    path = opts.out / "sweep.csv"
    write_csv(path, rows)
    meta = dict(rows=len(rows), source=source, executable=sha(exe), sweep=sha(path), baseline=sha(old))
    (opts.out / "metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
