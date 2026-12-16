"""阶段 I。比较 L0 队首仲裁、末项数据复用和加法出口深度。"""
import argparse
import gzip
import itertools
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import RANDOM, SEEDS, STANDARD, fingerprint, measure, sha, write_csv
from study_fp16_phase4h import ALIGNED, config


def setup(share=0, priority=0, extra=0, l1=2, l2=2, l0=5, cells=4):
    return dict(config(l0), l0_priority=priority, l0_tail_share=share, l0_output_extra=extra,
                l1_fifo=l1, l2_fifo=l2, l0_slots=cells)


# 每档有独立的资源参数。仅长窗比较使用这些简写。
OPTIONS = {
    'ref32': config(2, 1, 0, 2, 32), 'H': setup(),
    'left': setup(priority=1), 'shallow': setup(priority=2), 'deep': setup(priority=3),
    '1rw': setup(1), 'dual': setup(2), 'dual542': setup(2, l1=4),
    'dual541': setup(2, l1=4, l2=1),
    'dual541_q3': setup(2, l1=4, l2=1, extra=1),
    'dual541_q4': setup(2, l1=4, l2=1, extra=2),
    'dual541_q6': setup(2, l1=4, l2=1, extra=4),
    'left541_q4': setup(2, 1, 2, 4, 1),
    'dual542_q4': setup(2, l1=4, extra=2), 'dual542_q6': setup(2, l1=4, extra=4),
    'H_q4': setup(extra=2), 'H_q6': setup(extra=4),
}
FULL = ('dual541', 'dual541_q4', 'dual541_q6', 'dual542_q4')


def cases():
    for s, l1, l2, k in itertools.product((0, 1, 2), range(1, 6), (1, 2), (*ALIGNED, *RANDOM)):
        yield 'storage', k, 128, setup(s, l1=l1, l2=l2)
    for cells, l1, k in itertools.product((5, 6, 8), (2, 3, 4), (24, 40, 56, 'all-random')):
        yield 'cells', k, 128, setup(2, l1=l1, cells=cells)
    for p, e, k in itertools.product(range(4), range(5), (16, 24, 40, 56, *RANDOM)):
        for s, l1, l2 in ((0, 2, 2), (2, 4, 1)):
            yield 'policy', k, 128, setup(s, p, e, l1, l2)
    for key in FULL:
        for k in range(1, 65):
            yield 'full_k', k, 64, OPTIONS[key]
        for k in (8, 17, 40, 56, 64):
            yield 'chain', k, 256, dict(OPTIONS[key], chain_length=16)
    for key, cfg in OPTIONS.items():
        for k in STANDARD if key in FULL or key in ('ref32', 'H') else (16, 24, 40, 56, *RANDOM):
            yield 'candidate', k, 1024, cfg
        if key not in ('1rw', 'dual'):
            for seed, k in itertools.product(SEEDS[1:], RANDOM):
                yield 'seeds', k, 1024, dict(cfg, mixed_seed=seed)


def validate(r):
    s = r['stats']
    def n(k):
        return int(s[k])
    a, t, share, p, extra = map(n, ('adders','l0_tail_fifo','l0_tail_share','l0_priority','l0_output_extra'))
    order = 5 + extra + t if t else 0
    outputs = 128*n('requests')
    assert n('partial_bits') == 36 and n('dp_total_latency') == 10
    assert not n('hierarchy_pending') and n('binary_adds') == n('dp_tasks')
    assert n('partial_reads') == n('partial_writes') == n('dp_tasks')-outputs
    assert n('roots_accepted') == n('final_issues') == n('d_selected') == outputs
    assert n('l3_issued') + n('borrowed_l1') + n('borrowed_l2') == outputs
    assert n('l0_tail_sent') == n('l0_tail_enqueued')
    assert n('l0_reuse_reads') == n('l0_reuse_writes') == (n('l0_tail_sent') if share else 0)
    assert n('l0_1r1w') == (share == 2)
    assert n('peak_l0_order') <= n('l0_order_depth') == order and n('peak_l0_tail') <= t
    assert n('peak_l0_physical') <= n('l0_slots') and n('peak_l0_output') <= 2 + extra
    assert n('l0_cross_k') <= n('l0_contention') and n('l0_partial_contests') <= n('l0_contention')
    assert n('l0_priority_changes') <= n('l0_contention')
    assert share == 2 or not n('l0_dual_access')
    assert share or not (n('l0_port_wait') or n('l0_no_cell'))
    assert sum(n(f'l{i}_issued') for i in range(4)) == n('add_tasks')
    for i, lanes in enumerate((a-16, 8, 4, 4)):
        assert n(f'l{i}_adders') == lanes and n(f'measure_l{i}_issued') <= lanes*n('measure_cycles')
        if i < 3:
            assert n(f'l{i}_peak_queued') <= 16*n(f'l{i}_fifo')
            assert n(f'l{i}_reads') == n(f'l{i}_writes')
    local = 16 * (sum(n(f'l{i}_slots') + n(f'l{i}_fifo') for i in range(3)) + (0 if share else t))
    out = 32 + a*4 + 160 + (a-16)*extra
    assert n('packed_local_bits') == local*36 and n('local_capacity_bytes') == local*5
    assert n('packed_output_bits') == out*36 + 1792*8 and n('output_buffer_bytes') == out*5 + 1792
    assert n('packed_private_data_bits') == 14264*8 + 36*(local-288+out-320+2*(a-32))
    assert n('private_data_bytes') == 14608 + 5*(local-288+out-320+2*(a-32))
    def ptr(x):
        return 2*(x-1).bit_length() + x.bit_length() if x else 0
    assert n('l0_policy_control_bits') == (8 if p else 0)+(16*t*(n('l0_slots')-1).bit_length() if share else 0)
    assert n('l0_output_control_bits') == 8*(extra*31 + ptr(extra+2)-ptr(2))
    assert n('l0_extra_control_bits') == (16 if t else 0)+16*(28*t+ptr(t)+order+ptr(order))
    if isinstance(r['workload'], int):
        g = (r['workload']+7)//8
        for i in range(3):
            binary, tail = g//2, g%2 if g>1 else 0
            bypass = 0 if not i and t else tail
            issued = n(f'l{i}_issued') - (n(f'borrowed_l{i}') if i else 0)
            assert issued == (binary+bypass)*outputs and n(f'l{i}_reads') == binary*outputs
            assert n(f'l{i}_bypasses') == bypass*outputs
            if not i:
                assert n('l0_tail_sent') == (tail-bypass)*outputs
            g = (g+1)//2


def summarize(rows):
    for key in OPTIONS:
        for k in RANDOM:
            subset = [s for s in rows if s['option']==key and s['workload']==k]
            if len(subset)==1:
                continue
            assert sorted(int(s['mixed_seed']) for s in subset) == sorted(SEEDS)
            data = dict(option=key, workload=k)
            for field in ('measure_gflops', 'measure_l0_contention', 'measure_l0_input_blocked',
                          'measure_l0_output_blocked','measure_l0_cross_k','measure_l0_no_cell'):
                data[field] = statistics.mean(float(s[field]) for s in subset)
            data['worst_p99'] = max(int(s['measure_p99_latency']) for s in subset)
            yield data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    exe = args.build_dir.resolve()/'model/cmodel/mma_study'
    def hashes():
        return dict(sources=fingerprint(), mma=sha(exe), script=sha(Path(__file__)),
                    helpers={t: sha(Path(__file__).with_name('study_fp16_phase'+t+'.py'))
                             for t in ('4', '4b', '4b5', '4c', '4d', '4g', '4h')})
    fields = '''adders l0_priority l0_tail_share l0_output_extra l0_slots l0_fifo l1_fifo l2_fifo
        chain_length mixed_seed measure_requests measure_cycles measure_gflops measure_p99_latency
        measure_scheduler_frame_wait measure_l0_contention measure_l0_cross_k measure_l0_partial_contests
        measure_l0_priority_changes measure_l0_port_wait measure_l0_no_cell measure_l0_dual_access
        measure_l0_input_blocked measure_l0_output_blocked measure_l0_l1_full measure_l0_order_wait
        measure_l0_tail_full measure_l0_tail_sent measure_l0_issued measure_l1_backpressure
        l0_order_depth peak_l0_tail peak_l0_order peak_l0_output peak_l0_physical local_capacity_bytes
        output_buffer_bytes packed_private_data_bits private_data_bytes estimated_private_control_bits'''.split()
    meta, runs, rows, latency = hashes(), [], [], []
    experiments = list(cases())
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, r in enumerate(pool.map(lambda case: measure(exe, case), experiments)):
            validate(r)
            key = ''
            if r['case'] in ('candidate', 'seeds'):
                cfg = experiments[i][3].copy()
                cfg.pop('mixed_seed', None)
                key = next(k for k, c in OPTIONS.items() if c == cfg)
            info = dict(id=i, case=r['case'], option=key, workload=r['workload'])
            rows.append(dict(**info, **{k:r['stats'][k] for k in fields}, **r['derived']))
            latency.extend(dict(**info, **d) for d in r['details'])
            runs.append(r)
            if (i+1)%50 == 0:
                print(i+1, info, flush=True)
    if hashes() != meta:
        raise RuntimeError('实验期间源码或程序发生变化')
    meta.update(measurements=len(runs))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'summary.csv', rows)
    write_csv(out/'latency.csv', latency)
    write_csv(out/'seeds.csv', list(summarize(rows)))
    (out/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
    (out/'results.json.gz').write_bytes(gzip.compress(
        json.dumps(dict(meta=meta, runs=runs)).encode(), mtime=0))
    print(meta)


if __name__ == '__main__':
    main()
