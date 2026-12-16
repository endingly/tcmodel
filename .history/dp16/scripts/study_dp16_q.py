"""Stage Q. Hold the TMEM chain barrier fixed and change K16 tile dispatch."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from archive_paths import ARCHIVE, ROOT, fingerprint, script, sha, write_csv
from common.measurement import run
from study_fp16_k16 import cases


def settings():
    base = {tree: cfg for tree, label, cfg in cases() if label == 'main'}
    native = base['native']
    carry = dict(native, k16_carry_first=1)
    early = dict(carry, k16_early_dispatch=1)
    modes = dict(M=base['M'], native=native, carry=carry, early=early,
                 early32=dict(early, frames_per_dp=32), early40=dict(early, frames_per_dp=40),
                 early_age=dict(early, group_order=3), early_two=dict(early, operand_buffers=8))
    for frames in range(33, 40):
        modes[f'early{frames}'] = dict(early, frames_per_dp=frames)
    for name, cfg in modes.items():
        for width in range(8):
            args = dict(cfg, front_profile=1)
            if width:
                args.update(chain_length=8, chain_interleave=width)
            yield name, width, args


def edges(total, width):
    # The final group may have fewer chains. Tags reflect the driver's issue order.
    if not width:
        return {}
    return {base * 8 + step * n + i: base * 8 + (step - 1) * n + i
            for base in range(0, total // 8, width)
            for n in (min(width, total // 8 - base),)
            for step in range(1, 8) for i in range(n)}


def measure(exe, job):
    name, width, cfg = job
    r = run(exe, (name, 16, 1024, cfg), keep_timings=True)
    stats = r['stats']
    times = r['timings']
    tags = {t['tag']: t for t in times}
    parents = edges(len(times), width)
    for child, prev in parents.items():
        assert tags[prev]['compute_done'] < tags[child]['accepted']
    assert len(parents) == (len(times) * 7 // 8 if width else 0)
    for t in times:
        assert t['accepted'] < t['budget'] < t['admitted'] <= t['dispatch'] < t['roots'] < t['first_issue']
        if name != 'M':
            assert t['admitted'] - t['budget'] == (2 if cfg.get('k16_early_dispatch') else 9)
    if cfg.get('k16_carry_first'):
        assert stats['csa_layout'] == 'x2_r13'
        assert [int(stats[f'dp_stage_{i}_bits']) for i in range(1, 5)] == [800, 908, 492, 172]
        assert int(stats['input_copy_bits_per_engine']) == 64
        assert int(stats['dp_replica_bits']) == 224
        assert int(stats['dp_shift_max_selects']) == 25 and int(stats['dp_sign_max_xors']) == 13
    count = int(stats['requests'])
    assert int(stats['cpa_issued']) == count * 128
    assert int(stats['shared_read_bytes']) == count * 1024
    cycles = int(stats['measure_cycles'])
    products = int(stats['measure_useful_products'])
    if name in ('carry', 'early') and width == 0:
        assert products == 128 * cycles
        assert int(stats['measure_k16_gap_eight']) == int(stats['measure_k16_group_starts']) == cycles // 8
    row = dict(mode=name, interleave=width, steps=cfg['chain_length'], cycles=cycles,
               issue_gflops=round(3 * products / cycles, 6), retire_gflops=stats['measure_gflops'],
               p99=stats['measure_p99_latency'], frames=cfg['frames_per_dp'],
               order=cfg['group_order'], panels=stats['operand_panel_count'],
               private_bytes=stats['private_data_bytes'], control_bits=stats['estimated_private_control_bits'],
               chain_wait=stats['measure_tmem_chain_wait'], frame_wait=stats['measure_scheduler_frame_wait'],
               credit_wait=stats['measure_frame_credit_wait'])
    # Decompose the predecessor-to-successor path for retired dependent children.
    window = [t for t in times[512:1536] if t['tag'] in parents]
    row['dependent_samples'] = len(window)
    if window:
        for key, start, end in (
                ('accept_to_budget', 'accepted', 'budget'),
                ('budget_to_ready', 'budget', 'admitted'),
                ('ready_to_dispatch', 'admitted', 'dispatch'),
                ('dispatch_to_issue', 'dispatch', 'first_issue'),
                ('issue_to_done', 'first_issue', 'compute_done')):
            row[key] = round(mean(t[end] - t[start] for t in window), 4)
        for key, field in (('done_to_accept', 'accepted'), ('done_to_done', 'compute_done')):
            row[key] = round(mean(t[field] - tags[parents[t['tag']]]['compute_done'] for t in window), 4)
    return row, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--out', type=Path, default=ARCHIVE / 'out/replay/dp16_chain')
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    exe = args.exe.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda job: measure(exe, job), settings()))
    rows, traces = [], {}
    for row, times in results:
        name, width = row['mode'], row['interleave']
        if name == 'native':
            traces[width] = times
        if name == 'carry':
            assert traces[width] == times
        rows.append(row)
    write_csv(args.out / 'chains.csv', rows)
    sources = [Path(__file__).resolve(), script('study_fp16_k16.py'),
               ROOT / 'scripts/common/measurement.py', ROOT / 'scripts/common/experiment.py',
               ROOT / 'scripts/study_fp16_phase4k.py']
    meta = dict(source_sha256=fingerprint(*sources), binary_sha256=sha(exe),
                results_sha256=sha(args.out / 'chains.csv'), cases=len(rows),
                warmup=512, measure=1024, tail=64, k=16)
    (args.out / 'cmodel.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
