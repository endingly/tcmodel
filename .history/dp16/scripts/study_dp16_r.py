"""Stage R. Native K16 finalization, C latency and resource sensitivity."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from archive_paths import ARCHIVE, ROOT, fingerprint, script, sha, write_csv
from common.measurement import run
from study_dp16_q import edges, settings

BASE = dict(dp='fp16-k16', m=16, n=8, clock_mhz=1500, max_cycles=1000000,
            chain_length=1, front_profile=1)
BITS = {2: [89, 36, 0, 0], 3: [89, 38, 36, 0], 4: [132, 89, 38, 36]}


def cases():
    for depth in BITS:
        for add in range(1, 5):
            for width in range(8):
                yield 'latency', width, dict(finalizer_stages=depth, add_latency=add)
        for frames in (32, 33, 34, 35, 36, 40, 48):
            yield 'frames', 0, dict(finalizer_stages=depth, frames_per_dp=frames)
        for size in range(16, 161, 16):
            yield 'roots', 0, dict(finalizer_stages=depth, reduction_queue=size)
    for width in (0, 1, 5, 6):
        for cpa in (1, 2, 4):
            for ports in (1, 2, 4):
                yield 'ports', width, dict(cpa_ports=cpa, final_ports=ports)
        for params in (dict(add_ii=2), dict(add_ii=2, final_ports=4), dict(tmem_mma_width=8),
                       dict(tmem_read_latency=3), dict(tmem_write_latency=3)):
            yield 'pressure', width, params
    for latency in (2, 3, 4):
        for slots in range(6, 11):
            yield 'compact', 0, dict(root_layout='k16-banked', reduction_queue=8*slots,
                                     tmem_read_latency=latency)
    for depth in BITS:
        for width in range(8):
            yield 'compact_chain', width, dict(finalizer_stages=depth, root_layout='k16-banked',
                                               reduction_queue=64)



def measure(exe, job):
    sweep, width, overrides = job
    cfg = dict(BASE, **overrides)
    if width:
        cfg.update(chain_length=8, chain_interleave=width)
    result = run(exe, (sweep, 16, 1024, cfg), keep_timings=True)
    s, times = result['stats'], result['timings']
    depth = int(s['finalizer_stages'])
    assert depth == cfg.get('finalizer_stages', 3)
    assert int(s['add_latency']) == cfg.get('add_latency', 2)
    assert int(s['add_ii']) == cfg.get('add_ii', 1)
    assert [int(s[f'finalizer_stage_{i}_bits']) for i in range(1, 5)] == BITS[depth]
    lanes = 4 * cfg.get('cpa_ports', 2)
    assert int(s['final_cpa_lanes']) == lanes
    assert int(s['finalizer_register_bits']) == lanes * sum(BITS[depth])
    control = 23 + (int(s["frames_per_dp"]) - 1).bit_length()
    assert int(s["finalizer_control_bits"]) == lanes * depth * control
    assert int(s['peak_finalizer']) <= lanes * depth
    words = len(times) * 128
    assert int(s['cpa_issued']) == int(s['final_issues']) == words
    blocked = {}
    for name, live in zip(('low', 'sum', 'norm', 'pack'), (depth == 4, True, depth >= 3, True)):
        busy = int(s[f'finalizer_{name}_cycles'])
        assert busy >= words if live else busy == 0
        blocked[name + '_extra'] = busy - words * live
    tags = {t['tag']: t for t in times}
    parents = edges(len(times), width)
    assert all(tags[p]['compute_done'] < tags[t]['accepted'] for t, p in parents.items())
    assert all(t['admitted'] == t['budget'] + 2 for t in times)
    if sweep.startswith('compact'):
        assert int(s['root_banks']) == 8 and int(s['root_select_candidates']) == 2
        assert int(s['usable_root_entries']) == cfg['reduction_queue']
        for key in ('root_reads_per_bank', 'root_writes_per_bank', 'root_c_returns_per_bank'):
            assert int(s[key]) == 1
        # 同深度的原始 16 bank 逐标签对照，覆盖根表饱和与不同 C 返回延迟。
        old = dict(cfg, root_layout='banked', reduction_queue=2*cfg['reduction_queue'])
        ref = run(exe, ('banked', 16, 1024, old), keep_timings=True)
        assert times == ref['timings'], job
        for key in ('measure_useful_products', 'measure_root_bank_full', 'measure_cpa_stalls'):
            assert s[key] == ref['stats'][key]
    if (sweep == 'latency' and depth == 3 and int(s['add_latency']) == 2
            or sweep == 'compact_chain' and depth == 3):
        legacy = next(job for job in settings() if job[:2] == ('early34', width))
        ref = run(exe, ('Q', 16, 1024, legacy[2]), keep_timings=True)
        assert times == ref['timings']
        assert s['measure_useful_products'] == ref['stats']['measure_useful_products']
        if sweep == 'latency':
            for key in ('private_data_bytes', 'estimated_private_control_bits'):
                assert s[key] == ref['stats'][key]
    cycles = int(s['measure_cycles'])
    window = times[512:1536]
    row = dict(sweep=sweep, interleave=width, stages=depth, add=int(s['add_latency']),
               cycles=cycles, issue_gflops=round(3 * int(s['measure_useful_products']) / cycles, 6),
               retire_gflops=s['measure_gflops'], p99=s['measure_p99_latency'],
               issue_to_done=round(mean(t['compute_done'] - t['first_issue'] for t in window), 4))
    for key in ('frames_per_dp', 'root_banks', 'root_depth', 'reduction_queue', 'usable_root_entries', 'peak_root_bank',
                'cpa_ports_per_cluster', 'final_ports_per_cluster', 'add_ii', 'tmem_mma_width',
                'tmem_read_latency', 'tmem_write_latency', 'final_cpa_max_slice_bits',
                'finalizer_register_bits', 'finalizer_control_bits', 'peak_finalizer',
                'packed_adder_register_bits', 'private_data_bytes', 'estimated_private_control_bits',
                'measure_cpa_stalls', 'measure_root_bank_full', 'measure_root_wait_c',
                'measure_scheduler_frame_wait', 'measure_frame_credit_wait', 'measure_tmem_chain_wait'):
        row[key] = s[key]
    return dict(row, **blocked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--out', type=Path, default=ARCHIVE / 'out/replay/dp16_r')
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    exe = args.exe.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda job: measure(exe, job), cases()))
    path = args.out / 'results.csv'
    write_csv(path, rows)
    sources = [script(name) for name in ('study_dp16_r.py', 'study_dp16_q.py',
               'study_fp16_k16.py', 'study_fp16_phase4k.py', 'common/measurement.py',
               'common/experiment.py')]
    meta = dict(source_sha256=fingerprint(*sources), binary_sha256=sha(exe),
                results_sha256=sha(path), cases=len(rows), warmup=512, measure=1024,
                tail=64, k=16, base=BASE)
    (args.out / 'cmodel.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
