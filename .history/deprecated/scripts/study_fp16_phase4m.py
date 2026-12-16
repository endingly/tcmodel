"""阶段 M。复核双行 Dadda 的周期和资源差异，探测跨组宽状态槽与帧数。"""

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, sha, write_csv
from study_fp16_phase4k import cases, defaults, hashes, run

BASE = ROOT / "docs/experiments/fp16_phase4k/results.json.gz"
FIELDS = [
    "mixed_seed",
    "measure_requests",
    "measure_cycles",
    "measure_gflops",
    "measure_p99_latency",
    "frames_per_dp",
    "state_slots",
    "dp_stage_1_bits",
    "dp_stage_2_bits",
    "dp_stage_3_bits",
    "dp_data_register_bytes",
    "private_data_bytes",
    "packed_private_data_bits",
    "estimated_private_control_bits",
    "local_capacity_bytes",
    "output_buffer_bytes",
    "measure_dp_stalls",
    "measure_state_stalls",
    "measure_feedback_stalls",
    "measure_cpa_stalls",
    "measure_scheduler_frame_wait",
]


def probe(exe, job):
    index, task, old, layout, slots, frames = job
    name, label, k, n, cfg = task
    assert (name, label, k) == (old["option"], old["case"], old["workload"])
    cfg = dict(cfg, csa_layout=layout)
    if name == "F":
        cfg.update(state_slots=slots, frames_per_dp=frames)
    trial = run(exe, (name, label, k, n, cfg))
    s, ref = trial["stats"], old["stats"].copy()
    same = all(trial[key] == old[key] for key in ("details", "timings", "derived"))
    if slots == 8 and frames == 24:
        assert same, job[:2]
        stage2 = 730 if layout == "h31_l32" else 802
        bits = (408 + stage2 - int(ref["dp_stage_1_bits"]) - int(ref["dp_stage_2_bits"])) * 16
        ref.update(
            product_bits="51",
            align_shifter_bits="79",
            csa_layout=layout,
            dp_shift_max_selects="72",
            dp_sign_max_xors="158",
            dp_replica_bits="0",
            dp_compressors="240",
            dp_max_compressor_layers="5",
            dp_stage_1_bits="408",
            dp_stage_2_bits=str(stage2),
        )
        for key in (
            "dp_data_register_bytes",
            "private_data_bytes",
            "packed_private_data_bits",
            "padded_private_data_bits",
        ):
            ref[key] = str(int(ref[key]) + (bits // 8 if key.endswith("bytes") else bits))
        assert ref == s, (index, layout, ref.items() ^ s.items())
    return dict(
        k_id=index,
        option=name,
        case=label,
        workload=k,
        layout=layout,
        **{key: s[key] for key in FIELDS},
        **trial["derived"],
        same_window=int(same),
        timings=len(trial["timings"]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build_dir", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    exe = args.build_dir.resolve() / "model/cmodel/mma_study"

    def inputs():
        return {"k": hashes(exe), "script": sha(Path(__file__)), "archive": sha(BASE)}

    meta = inputs()
    assert list(defaults(exe))
    old = json.loads(gzip.decompress(BASE.read_bytes()))
    jobs = []
    for i, (task, r) in enumerate(zip(cases(), old["runs"], strict=True)):
        name, label, k, _, _ = task
        if name not in ("D", "F") or label not in ("full_k", "candidate", "windows", "chain"):
            continue
        if name == "D" and label != "full_k":
            continue
        jobs.extend((i, task, r, layout, 8, 24) for layout in ("h31_l32", "h15_l24"))
        if name == "F":
            jobs.append((i, task, r, "h31_l32", 4, 24))
            if label != "full_k" or k in (8, 9, 16, 17, 32, 64):
                jobs.append((i, task, r, "h31_l32", 4, 16))
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = []
        for row in pool.map(lambda j: probe(exe, j), jobs):
            rows.append(row)
            if len(rows) % 25 == 0:
                print(len(rows), len(jobs), flush=True)
    assert meta == inputs()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", rows)
    (out / "provenance.json").write_text(
        json.dumps(dict(**meta, measurements=len(rows)), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
