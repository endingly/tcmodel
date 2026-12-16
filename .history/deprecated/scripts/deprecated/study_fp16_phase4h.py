"""阶段 H。相邻 DP 的连续授权、独立末项与前端容量对照。"""
import argparse
import gzip
import itertools
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import RANDOM, SEEDS, STANDARD, fingerprint, measure, sha, write_csv
from study_fp16_phase4g import BASE, ALIGNED


def config(l0, burst=4, tail=4, upper=2, adders=24):
    return dict(BASE, adders=adders, l0_fifo=l0, l1_fifo=upper, l2_fifo=upper,
                l0_burst=burst, l0_tail_fifo=tail)


def cases():
    # 同深度的 2×2 对照及临界深度。避免用浅队列的原方案代替同容量对照。
    for b, f, d in itertools.product(range(1, 5), range(2, 7), range(5)):
        for k in (16, 24, 40, 56, 64, 'all-random'):
            yield 'grid', k, 64, config(f, b, d)
    for f, d in itertools.product((5, 6, 8), (4, 5, 6, 8)):
        for k in (24, 40, 56, *RANDOM):
            yield 'margin', k, 128, config(f, tail=d)
    for frames, window, k in itertools.product((22, 24, 26), (4, 6, 8), (16, 24, 40, 'all-random')):
        for cfg in (config(2, 1, 0, adders=32), config(5)):
            yield 'front', k, 128, dict(cfg, frames_per_dp=frames, reservation_window=window)
    for cfg in (config(5), config(6), config(5, upper=3)):
        for k in range(1, 65):
            yield 'full_k', k, 64, cfg
        for k in (8, 17, 40, 56, 64):
            yield 'chain', k, 256, dict(cfg, chain_length=16)
        for k in (*ALIGNED, *RANDOM):
            yield 'pair_delay', k, 128, dict(cfg, pair_latency=2)
    for cfg in (config(2, 1, 0, 3, 32), config(2, 1, 0, 2, 32), config(2, 1, 0),
                config(5, 1, 0), config(5, 4, 0), config(5, 1, 4),
                config(5), config(6), config(8), config(5, upper=3)):
        for k in STANDARD:
            yield 'candidate', k, 1024, cfg
        if cfg['adders'] == 32 or cfg['l0_burst'] == cfg['l0_tail_fifo'] == 4:
            for seed, k in itertools.product(SEEDS[1:], RANDOM):
                yield 'seeds', k, 1024, dict(cfg, mixed_seed=seed)


def validate(r):
    s = r['stats']
    def num(key):
        return int(s[key])
    a, t, delay = map(num, ('adders', 'l0_tail_fifo', 'pair_latency'))
    order = t + delay + 4 if t else 0
    assert num('partial_bits') == 36 and num('dp_total_latency') == 10
    assert num('hierarchy_pending') == 0 and num('binary_adds') == num('dp_tasks')
    outputs = 128 * num('requests')
    assert num('partial_reads') == num('partial_writes') == num('dp_tasks') - outputs
    assert num('roots_accepted') == num('final_issues') == num('d_selected') == outputs
    assert num('l3_issued') + num('borrowed_l1') + num('borrowed_l2') == outputs
    assert num('l0_tail_sent') == num('l0_tail_enqueued')
    assert num('peak_l0_order') <= num('l0_order_depth') == order
    assert num('peak_l0_tail') <= t
    assert abs(num('measure_l0_tail_sent') - num('measure_l0_tail_enqueued')) <= 16*t
    assert not num('l0_bypasses' if t else 'l0_tail_sent')
    assert sum(num(f'l{i}_issued') for i in range(4)) == num('add_tasks')
    for i, lanes in enumerate((a-16, 8, 4, 4)):
        assert num(f'l{i}_adders') == lanes
        assert num(f'measure_l{i}_issued') <= lanes * num('measure_cycles')
        if i < 3:
            assert num(f'l{i}_peak_queued') <= 16*num(f'l{i}_fifo')
            assert num(f'l{i}_reads') == num(f'l{i}_writes')
    local = 16 * (12 + sum(num(f'l{i}_fifo') for i in range(3)) + t)
    output = 32 + a*4 + 160 + 2*(a-4)*(delay-1)
    assert num('packed_local_bits') == local*36 and num('local_capacity_bytes') == local*5
    assert num('packed_output_bits') == output*36 + 1792*8
    assert num('output_buffer_bytes') == output*5 + 1792
    assert num('packed_adder_register_bits') == a*2*36
    assert num('padded_private_data_bits')-num('packed_private_data_bits') == 4*(local+output+a*2+16)
    def pointers(n):
        return 2*(n-1).bit_length() + n.bit_length() if n else 0
    assert num('l0_extra_control_bits') == (8*(num('l0_burst')-1).bit_length() +
            16*(28*t + pointers(t) + order + pointers(order)))
    k = r['workload']
    if isinstance(k, int):
        g = (k+7)//8
        for i in range(3):
            binary, tail = g//2, g%2 if g > 1 else 0
            bypass = 0 if i == 0 and t else tail
            issued = num(f'l{i}_issued') - (num(f'borrowed_l{i}') if i else 0)
            assert issued == (binary + bypass)*outputs and num(f'l{i}_reads') == binary*outputs
            assert num(f'l{i}_bypasses') == bypass*outputs
            if not i:
                assert num('l0_tail_sent') == (tail-bypass)*outputs
            g = (g+1)//2


def summarize(rows):
    groups = {}
    for r in rows:
        if r['case'] in ('candidate', 'seeds') and r['workload'] in RANDOM:
            key = ('adders', 'l0_burst', 'l0_tail_fifo', 'l0_fifo', 'l1_fifo', 'l2_fifo', 'workload')
            groups.setdefault(tuple((k, r[k]) for k in key), []).append(r)
    for group, samples in groups.items():
        if len(samples) == 1:
            continue
        assert sorted(int(r['mixed_seed']) for r in samples) == sorted(SEEDS)
        values = [float(r['measure_gflops']) for r in samples]
        yield dict(group, mean=statistics.mean(values), minimum=min(values), maximum=max(values),
                   worst_p99=max(int(r['measure_p99_latency']) for r in samples))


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
                             for t in ('4', '4b', '4b5', '4c', '4d', '4g')})

    keys = '''adders l0_burst l0_tail_fifo l0_fifo l1_fifo l2_fifo pair_latency frames_per_dp
        reservation_window chain_length mixed_seed measure_requests measure_cycles measure_gflops
        measure_p99_latency measure_scheduler_frame_wait measure_l0_contention measure_l0_issued
        measure_l0_bypasses measure_l0_tail_enqueued measure_l0_tail_sent measure_l0_tail_full
        measure_l0_order_wait measure_l0_backpressure measure_l1_backpressure measure_l2_backpressure
        l0_order_depth peak_l0_tail peak_l0_order packed_local_bits local_capacity_bytes output_buffer_bytes
        packed_private_data_bits private_data_bytes l0_extra_control_bits estimated_private_control_bits'''.split()
    meta, runs, rows, latency = hashes(), [], [], []
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, r in enumerate(pool.map(lambda case: measure(exe, case), cases())):
            validate(r)
            info = dict(id=i, case=r['case'], workload=r['workload'])
            rows.append(dict(**info, **{k: r['stats'][k] for k in keys}, **r['derived']))
            latency.extend(dict(**info, **d) for d in r['details'])
            runs.append(r)
            if (i+1) % 50 == 0:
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
