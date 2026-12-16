"""固定 M16N8K16，比较阶段 M、两条 DP8 锁步和原生 DP16。"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from archive_paths import ARCHIVE, ROOT, fingerprint, script, sha, write_csv
from common.measurement import run
from study_fp16_phase4k import F, defaults


def cases():
    baseline = dict(F, state_slots=4, csa_layout='h31_l32')
    common = {k: v for k, v in F.items() if k not in (
        'short_entries', 'short_group_rows', 'feedback_latency', 'feedback_forward', 'state_slots')}
    # 阶段 M 的 16×24 帧，对应 8 个逻辑 owner 各 48 帧。
    common.update(dp=16, frame_admission='group', frames_per_dp=48,
                  group_order=6, final_ports=2, cpa_ports=2)
    for tree in ('M', 'pair', 'native'):
        cfg = baseline if tree == 'M' else dict(common, **{'k16_' + tree: 85}, k16_carry_first=0)
        yield tree, 'main', cfg
        if tree != 'M':
            yield tree, 'wide', dict(cfg, **{'k16_' + tree: 87})
            for label, change in (
                ('serial', dict(serial_admission=1)),
                ('round_robin_admit', dict(group_order=5)),
                ('frames24', dict(frames_per_dp=24)),
                ('frames32', dict(frames_per_dp=32)),
                ('frames40', dict(frames_per_dp=40)),
                ('two_panels', dict(operand_buffers=8)),
                ('half_broadcast', dict(broadcast_width=8)),
            ):
                yield tree, label, dict(cfg, **change)
            for cpa, final in ((4, 4), (2, 4), (4, 2), (1, 2), (2, 1)):
                yield tree, 'ports', dict(cfg, cpa_ports=cpa, final_ports=final)
        for count in (1, 2, 4, 6, 7):
            yield tree, 'chain', dict(cfg, chain_length=8, chain_interleave=count)


def study(exe, job):
    tree, label, cfg = job
    r = run(exe, (tree, 16, 1024, cfg))
    s = r['stats']
    ticks = int(s['measure_cycles'])
    count = int(s['requests'])
    words = count * 128
    assert int(s['multipliers']) == 128
    assert int(s['a_read_words']) == int(s['b_read_words']) == 128 * count
    assert int(s['cpa_issued']) == words
    assert int(s['dp_tasks']) == words * (2 if tree == 'M' else 1)
    assert int(s['measure_useful_products']) == int(s['measure_dp_tasks']) * int(s['dp_width'])
    assert int(s['operand_data_bytes']) == int(s['operand_panel_count']) * int(s['operand_panel_bytes'])
    assert int(s['peak_operand_data_bytes']) <= int(s['operand_data_bytes'])
    assert int(s['estimated_private_control_bits']) == sum(
        int(v) for k, v in s.items() if k.endswith('_control_bits')
        and k != 'estimated_private_control_bits')
    if tree != 'M':
        assert int(s['final_cpa_lanes']) == cfg['cpa_ports'] * 4
        assert int(s['adders']) == cfg['final_ports'] * 4
        assert int(s['k16_group_starts']) == count * 2
        assert int(s['product_cpa_lanes']) == 128 and int(s['usable_root_entries']) == 80
        assert not any(int(s[k]) for k in ('feedback_register_bits', 'state_slots',
                                           'csa_updates', 'csa_merges', 'short_grants'))
        if label in ('main', 'wide'):
            assert int(s['measure_k16_gap_eight']) == int(s['measure_k16_group_starts']) == ticks // 8
            assert int(s['measure_useful_products']) == 128 * ticks
    row = dict(tree=tree, case=label, steps=cfg['chain_length'],
               interleave=cfg.get('chain_interleave', 0), cycles=ticks,
               issue_gflops=round(3 * int(s['measure_useful_products']) / ticks, 6),
               retire_gflops=s['measure_gflops'], p99=s['measure_p99_latency'],
               shared_ab_bytes=int(s['shared_read_bytes']) // count,
               root_bytes_per_cycle=2 * int(s['broadcast_width']) * (int(s['rows']) + int(s['columns'])))
    for key in ('dp_total_latency', 'dp_csa_bits', 'dp_compressors', 'dp_data_register_bytes',
                'frames_per_dp', 'group_order', 'final_cpa_lanes', 'adders', 'd_channels',
                'operand_data_bytes', 'operand_panel_count', 'feedback_register_bits',
                'private_data_bytes', 'estimated_private_control_bits', 'peak_local_frames_sum',
                'measure_k16_group_starts', 'measure_k16_gap_eight', 'measure_scheduler_frame_wait',
                'measure_frame_credit_wait', 'measure_cpa_stalls', 'measure_root_select_conflicts',
                'measure_tmem_chain_wait'):
        row[key] = s.get(key, '')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--out', type=Path, default=ARCHIVE / 'out/replay/k16')
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    exe = args.exe.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    defaults(exe)
    jobs = list(cases())
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda job: study(exe, job), jobs))
    write_csv(args.out / 'results.csv', rows)
    digest = fingerprint(Path(__file__).resolve(), ROOT / 'scripts/common/measurement.py',
                         ROOT / 'scripts/study_fp16_phase4k.py', ROOT / 'scripts/common/experiment.py')
    meta = dict(source_sha256=digest, binary_sha256=sha(exe), warmup=512, measure=1024, tail=64,
                k=16, cases=len(rows), results_sha256=sha(args.out / 'results.csv'))
    (args.out / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
