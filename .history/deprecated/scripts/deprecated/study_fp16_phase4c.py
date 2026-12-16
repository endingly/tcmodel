"""阶段 C。验证 K 分片、顺序广播、预留窗口和小容量配置。"""
import argparse
import gzip
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import MIXED, fingerprint, measure, sha, write_csv
from study_fp16_phase4b5 import PICK

SLICED = dict(PICK, operand_layout='k-slice')
ORDERED = dict(SLICED, broadcast_metadata='ordered')
COMPACT = dict(ORDERED, l0_slots=4, l1_slots=4, l2_slots=4, operand_buffers=12)
CANDIDATE = dict(COMPACT, reservation_window=6)
FIELDS = '''operand_layout broadcast_metadata operand_buffers reservation_window mixed_seed
    operand_group_rows_override short_group_rows l0_slots frames_per_dp chain_length
    mul_latency dp_add_latency add_latency requests measure_requests measure_cycles
    measure_gflops batch_gflops measure_useful_products measure_dp_tasks
    measure_mean_latency measure_p95_latency measure_p99_latency measure_scheduler_frame_wait
    measure_scheduler_panel_wait measure_scheduler_channel_wait measure_broadcast_order_wait
    measure_operand_root_missing measure_operand_root_blocked measure_bank_conflicts
    measure_tmem_conflicts measure_root_bank_full measure_root_response_conflicts
    measure_ack_conflicts measure_short_full measure_shared_bytes shared_read_bytes
    a_read_words b_read_words peak_operands peak_operand_data_bytes peak_short_per_dp
    peak_reservation_window peak_write_tags peak_tmem_bytes'''.split()
BUDGET = '''local_capacity_bytes output_buffer_bytes operand_data_bytes operand_panel_bytes
    private_data_bytes broadcast_metadata_bits_per_flit broadcast_control_bits dp_control_bits
    operand_control_bits scheduler_control_bits estimated_private_control_bits'''.split()


def cases():
    for k in (*range(1, 65), *MIXED):
        for label, cfg in [('baseline', PICK), ('row', dict(PICK, operand_layout='row-major')),
                           ('slice', SLICED), ('candidate', CANDIDATE)]:
            yield label, k, 1024, cfg
    for k in (*range(8, 65, 8), 9, 55, 57, *MIXED):
        yield 'ordered_metadata', k, 1024, ORDERED
        yield 'compact', k, 1024, COMPACT
        yield 'conservative', k, 1024, dict(CANDIDATE, arithmetic_timing='conservative',
                                            frames_per_dp=24)
    for k, b, w in itertools.product(MIXED, (12, 16, 24), (4, 6, 8)):
        if b == 12 and w in (4, 6):
            continue  # 已由 compact 和 candidate 覆盖
        yield 'window', k, 1024, dict(COMPACT, operand_buffers=b, reservation_window=w)
    for k, frames in itertools.product((16, 40, 56, 64, 'all-random'), (22, 24, 32)):
        yield 'wide_group', k, 128, dict(ORDERED, operand_group_rows=16, frames_per_dp=frames,
                                         operand_buffers=12)
    for k in (8, 17, 56, 64):
        yield 'chain', k, 1024, dict(CANDIDATE, chain_length=16)
    for k, seed in itertools.product(('random', 'all-random', 'tail-random'), (1, 42, 1729, 65537)):
        for label, cfg in [('baseline_seed', PICK), ('candidate_seed', CANDIDATE)]:
            yield label, k, 1024, dict(cfg, mixed_seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    exe = args.executable.resolve()

    def hashes():
        return dict(sources=fingerprint(), mma=sha(exe), script=sha(Path(__file__)),
                    helpers={t: sha(Path(__file__).with_name('study_fp16_phase' + t + '.py'))
                             for t in ('4', '4b', '4b5')})

    meta = hashes()
    results, summary, latency = [], [], []
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, r in enumerate(pool.map(lambda case: measure(exe, case), cases())):
            info = dict(id=i, case=r['case'], workload=r['workload'])
            summary.append(dict(**info, **{k: r['stats'][k] for k in FIELDS + BUDGET}, **r['derived']))
            latency.extend(dict(**info, **d) for d in r['details'])
            results.append(r)
            if (i + 1) % 20 == 0:
                print(i + 1, r['case'], r['workload'], flush=True)
    if meta != hashes():
        raise RuntimeError('实验期间源文件或程序已改变')
    meta.update(measurements=len(results))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'summary.csv', summary)
    write_csv(out / 'latency.csv', latency)
    (out / 'provenance.json').write_text(json.dumps(meta, indent=2) + '\n')
    (out / 'results.json.gz').write_bytes(gzip.compress(
        json.dumps(dict(meta=meta, runs=results)).encode(), mtime=0))
    print(meta)


if __name__ == '__main__':
    main()
