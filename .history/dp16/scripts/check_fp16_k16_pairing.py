"""固定 K16 配对提案的现有 F 后端对照。没有模拟专用配对单元。"""

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

from archive_paths import ARCHIVE, ROOT, fingerprint, script, sha, write_csv
from common.measurement import run
from study_fp16_phase4k import F


def cases():
    for m, n, slots in ((8, 8, 4), (4, 4, 1), (4, 4, 4), (4, 8, 2), (8, 4, 2)):
        for ports in (4, 2):
            yield m, n, slots, ports, 1, 7
    for contexts in range(1, 8):
        for steps in (1, 2, 4):
            if (contexts, steps) != (7, 1):
                yield 8, 8, 4, 4, steps, contexts


def probe(exe, args):
    m, n, slots, ports, steps, contexts = args
    cfg = dict(
        F,
        csa_layout="h31_l32",
        state_slots=slots,
        operand_group_rows=m,
        operand_group_columns=n,
        final_ports=ports,
        chain_length=steps,
        contexts=contexts,
    )
    # Use the generic checks. The K-study's measure() assumes N=8 panel reuse.
    r = run(exe, ("audit", 16, 1024, cfg))
    s = r["stats"]
    cycles = int(s["measure_cycles"])
    count = int(s["requests"])
    assert int(s["a_read_words"]) == count * 128 * (8 // n)
    assert int(s["b_read_words"]) == count * 64 * (16 // m)
    assert int(s["final_cpa_lanes"]) == int(s["adders"]) == ports * 4
    row = {
        "panel_m": m,
        "panel_n": n,
        "slots": slots,
        "ports": ports * 4,
        "steps": steps,
        "contexts": contexts,
        "cycles": cycles,
        "issue_gflops": round(3 * int(s["measure_useful_products"]) / cycles, 6),
        "retire_gflops": s["measure_gflops"],
        "p99": s["measure_p99_latency"],
        "shared_ab_bytes": int(s["shared_read_bytes"]) // count,
        "private_bytes": s["private_data_bytes"],
        "control_bits": s["estimated_private_control_bits"],
    }
    for key in (
        "feedback_stalls",
        "cpa_stalls",
        "state_stalls",
        "root_select_conflicts",
        "scheduler_frame_wait",
        "tmem_chain_wait",
    ):
        row[key] = s["measure_" + key]
    return row


def chain_probe(exe, job):
    # ProcessPool isolates the request generator setting for each worker.
    steps, width = job
    os.environ["K16_WIDTH"] = str(width)
    return dict(interleaved=width, **probe(exe, (8, 8, 4, 4, steps, 7)))


def chain_driver(build, systemc, tmp):
    """Recompile only the request driver against the existing static libraries."""
    src = ROOT / "model/cmodel/examples"
    code = (src / "mma_study.cpp").read_text()
    old = "config.contexts, count / chain - base, std::size_t{16}"
    assert code.count(old) == 1
    source = tmp / "mma_chain.cpp"
    source.write_text(
        code.replace(
            old,
            'config.contexts, count / chain - base, std::size_t(std::atoi(std::getenv("K16_WIDTH")))',
        )
    )
    exe = tmp / "mma_chain"
    subprocess.run(
        [
            "c++",
            "-I",
            src,
            "-I",
            build / "include/cmodel/0",
            "-I",
            build / "include/fmodel/0",
            "-isystem",
            systemc / "include",
            "-O3",
            "-DNDEBUG",
            "-std=gnu++20",
            source,
            build / "model/cmodel/libtcmodel_cmodel.a",
            build / "libtcmodel_fmodel.a",
            systemc / "lib/libsystemc.a",
            "-o",
            exe,
        ],
        check=True,
    )
    return exe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument(
        "--systemc-prefix", type=Path, help="使用现有静态库，额外隔离交错链数和硬件上下文数"
    )
    args = parser.parse_args()
    exe = args.build_dir.resolve() / "model/cmodel/mma_study"
    meta = {
        "mma": sha(exe),
        "sources": fingerprint(),
        "script": sha(Path(__file__)),
        "reference": sha(script("study_fp16_phase4k.py")),
        "measurement": sha(script("common/measurement.py")),
    }
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda job: probe(exe, job), cases()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "controls.csv", rows)
    if args.systemc_prefix:
        with tempfile.TemporaryDirectory() as tmp:
            driver = chain_driver(args.build_dir.resolve(), args.systemc_prefix.resolve(), Path(tmp))
            meta["chain_driver"] = sha(driver)
            jobs = [(steps, width) for steps in (1, 2, 4, 16) for width in range(1, 8)]
            with ProcessPoolExecutor(args.jobs) as pool:
                chain_rows = list(pool.map(partial(chain_probe, driver), jobs))
        for row in chain_rows:
            if row["interleaved"] == 7 and row["steps"] <= 4:
                assert {k: v for k, v in row.items() if k != "interleaved"} in rows
        write_csv(args.output_dir / "chains.csv", chain_rows)
    (args.output_dir / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
