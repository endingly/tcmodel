"""阶段 G。固定 raw27 CSA2、36 位部分和，分别扫描加法通路和配对 FIFO。"""
import argparse
import gzip
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import MIXED, STANDARD, fingerprint, measure, sha, write_csv
from study_fp16_phase4c import CANDIDATE

BASE = dict(CANDIDATE, dp_reduction='raw', window_bits=27, align_rounding='rtz',
            guard_bits=4, dp_topology='csa2', frames_per_dp=24, align_latency=2)
ALIGNED = tuple(range(8, 65, 8))


def cases():
    for count in (32, 24):
        base = dict(BASE, adders=count)
        for l1, l2 in itertools.product((1, 2, 3), repeat=2):
            for k in (*ALIGNED, *MIXED):
                yield 'grid', k, 128, dict(base, l1_fifo=l1, l2_fifo=l2)
        for l0, k in itertools.product((1, 4, 6), (8, 16, 24, 40, 56, 64, 'all-random')):
            yield 'l0', k, 128, dict(base, l0_fifo=l0)
        for depth in (3, 2):
            cfg = dict(base, l1_fifo=depth, l2_fifo=depth)
            for k in range(1, 65):
                yield 'full_k', k, 64, cfg
            for k in STANDARD:
                yield 'candidate', k, 1024, cfg
            for k in (8, 17, 56, 64):
                yield 'chain', k, 256, dict(cfg, chain_length=16)
            for k in (8, 16, 24, 40, 64, 'random', 'all-random'):
                yield 'pair_delay', k, 128, dict(cfg, pair_latency=2)
            if count == 32:
                for seed, k in itertools.product((1, 42, 1729, 65537),
                                                  ('random', 'all-random', 'tail-random')):
                    yield 'seeds', k, 1024, dict(cfg, mixed_seed=seed)


def validate(run):
    s = run['stats']
    num = lambda key: int(s[key])
    count = num('adders')
    assert num('partial_bits') == 36 and num('dp_total_latency') == 10
    assert num('hierarchy_pending') == 0 and num('binary_adds') == num('dp_tasks')
    assert num('partial_reads') == num('partial_writes') == num('dp_tasks')-128*num('requests')
    assert num('roots_accepted') == num('final_issues') == num('d_selected') == 128*num('requests')
    assert num('l3_issued') + num('borrowed_l1') + num('borrowed_l2') == num('final_issues')
    for i, lanes in enumerate((count-16, 8, 4, 4)):
        assert num(f'l{i}_adders') == lanes
        assert num(f'measure_l{i}_issued') <= lanes * num('measure_cycles')
        assert float(s[f'l{i}_utilization']) <= 1
        if i < 3:
            assert num(f'l{i}_peak_queued') <= 16*num(f'l{i}_fifo')
            assert num(f'l{i}_reads') == num(f'l{i}_writes')
    fifo = sum(num(f'l{i}_fifo') for i in range(3))
    local = 16 * (12 + fifo)
    output = 32 + count*4 + 160 + 2*(count-4)*(num('pair_latency')-1)
    assert num('packed_local_bits') == local*36 and num('local_capacity_bytes') == local*5
    assert num('packed_output_bits') == output*36 + 1792*8
    assert num('output_buffer_bytes') == output*5 + 1792
    assert num('packed_adder_register_bits') == count*2*36
    assert num('padded_private_data_bits')-num('packed_private_data_bits') == 4*(local+output+count*2+16)
    k = run['workload']
    if isinstance(k, int):
        n = (k+7)//8
        for i in range(3):
            issued = num(f'l{i}_issued') - (num(f'borrowed_l{i}') if i else 0)
            assert issued == ((n+1)//2 if n>1 else 0)*num('final_issues')
            assert num(f'l{i}_bypasses') == (n%2 if n>1 else 0)*num('final_issues')
            n = (n+1)//2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    exe = args.build_dir.resolve() / 'model/cmodel/mma_study'

    def hashes():
        return dict(sources=fingerprint(), script=sha(Path(__file__)), mma=sha(exe),
                    helpers={t: sha(Path(__file__).with_name('study_fp16_phase'+t+'.py'))
                             for t in ('4', '4b', '4b5', '4c', '4d')})

    fields = '''adders l0_adders l0_fifo l1_fifo l2_fifo pair_latency chain_length mixed_seed
        measure_requests measure_cycles measure_gflops measure_p99_latency
        measure_l0_issued measure_l0_bypasses measure_l0_arbitration_wait measure_l0_fifo_full
        measure_l0_backpressure measure_l1_issued measure_l1_fifo_full measure_l1_backpressure
        measure_l2_issued measure_l2_fifo_full measure_l2_backpressure measure_l3_issued
        measure_borrowed_l1 measure_borrowed_l2 measure_final_issues
        measure_scheduler_frame_wait measure_short_full measure_root_bank_full
        l0_peak_cells_per_dp l1_peak_cells_per_dp l2_peak_cells_per_dp
        local_capacity_bytes output_buffer_bytes adder_data_register_bytes
        packed_local_bits packed_output_bits packed_adder_register_bits packed_private_data_bits
        private_data_bytes pair_fifo_control_bits adder_control_bits estimated_private_control_bits'''.split()
    meta, runs, summary, latency = hashes(), [], [], []
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, r in enumerate(pool.map(lambda case: measure(exe, case), cases())):
            validate(r)
            s = r['stats']
            info = dict(id=i, case=r['case'], workload=r['workload'])
            summary.append(dict(**info, **{k: s[k] for k in fields}, **r['derived']))
            latency.extend(dict(**info, **d) for d in r['details'])
            runs.append(r)
            if (i+1) % 50 == 0:
                print(i+1, info, flush=True)
    if hashes() != meta:
        raise RuntimeError('实验期间源码或程序发生变化')
    meta.update(measurements=len(runs))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'summary.csv', summary)
    write_csv(out/'latency.csv', latency)
    (out/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
    (out/'results.json.gz').write_bytes(gzip.compress(
        json.dumps(dict(meta=meta, runs=runs)).encode(), mtime=0))
    print(meta)


if __name__ == '__main__':
    main()
