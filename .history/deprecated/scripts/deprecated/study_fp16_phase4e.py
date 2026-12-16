"""阶段 E 时序实验。原始指数窗口与 shared40、fixed40 的同延迟对照。"""
import argparse
import gzip
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import MIXED, STANDARD, fingerprint, measure, sha, write_csv
from study_fp16_phase4c import CANDIDATE


def cases():
    base = dict(CANDIDATE, guard_bits=8, align_latency=2, frames_per_dp=24)
    shared = dict(base, dp_reduction='shared')
    raw = [dict(base, dp_reduction='raw', window_bits=w, align_rounding=r)
           for w in (25, 27, 30) for r in ('rtz', 'rne')]
    for cfg in [shared, dict(base, dp_reduction='fixed'), *raw]:
        for k in (*range(1, 65), *MIXED) if cfg == shared or cfg in raw[::2] else STANDARD:
            yield 'candidate', k, 1024, cfg
        for k in (8, 17, 56, 64):
            yield 'chain', k, 1024, dict(cfg, chain_length=16)
    for cfg, align, add in itertools.product([shared, *raw[::2]], (1, 2, 3), (1, 2)):
        for k in (8, 16, 24, 40, 64, 'random', 'all-random'):
            yield 'latency', k, 128, dict(cfg, align_latency=align, dp_add_latency=add)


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

    meta = hashes()
    results, summary, latency, reference = [], [], [], {}
    fields = '''arithmetic_policy window_bits align_rounding product_bits aligned_lane_bits
        align_shifter_bits align_rne_units integer_level_1_bits integer_level_2_bits
        integer_level_3_bits guard_bits partial_bits align_latency dp_total_latency
        mul_latency dp_add_latency add_latency frames_per_dp contexts short_entries_per_dp
        peak_tmem_bytes chain_length measure_requests measure_cycles measure_gflops batch_gflops
        measure_p95_latency measure_p99_latency measure_scheduler_frame_wait measure_short_full
        local_capacity_bytes output_buffer_bytes dp_data_register_bytes adder_data_register_bytes
        private_data_bytes estimated_private_control_bits'''.split()
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, r in enumerate(pool.map(lambda case: measure(exe, case), cases())):
            s = r['stats']
            info = dict(id=i, case=r['case'], workload=r['workload'])
            assert int(s['local_capacity_bytes']) == 1600 and int(s['output_buffer_bytes']) == 3392
            assert int(s['partial_bits']) == 40
            key = (r['case'], r['workload'], s['dp_add_latency'], s['align_latency'])
            observed = (s['measure_cycles'], s['measure_useful_products'], r['details'])
            if s['arithmetic_policy'] == 'fp16_shared_rne':
                reference[key] = observed
            assert observed == reference[key], (key, s['arithmetic_policy'])
            if r['case'] == 'candidate' and isinstance(r['workload'], int):
                assert r['derived']['window_dp_utilization'] == 1
            summary.append(dict(**info, **{k: s[k] for k in fields}, **r['derived']))
            latency.extend(dict(**info, **d) for d in r['details'])
            results.append(r)
            if (i + 1) % 20 == 0:
                print(i + 1, r['case'], r['workload'], flush=True)
    if hashes() != meta:
        raise RuntimeError('实验期间源码或程序发生变化')
    meta.update(measurements=len(results))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'summary.csv', summary)
    write_csv(out/'latency.csv', latency)
    (out/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
    (out/'results.json.gz').write_bytes(gzip.compress(
        json.dumps(dict(meta=meta, runs=results)).encode(), mtime=0))
    print(meta)


if __name__ == '__main__':
    main()
