"""阶段 F。比较 raw27 的压缩树、部分和精度及两种存储预算。"""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import MIXED, STANDARD, accuracy, fingerprint, measure, sha, write_csv
from study_fp16_phase4c import CANDIDATE


def cases():
    base = dict(CANDIDATE, dp_reduction='raw', window_bits=27, align_rounding='rtz',
                align_latency=2, frames_per_dp=24)
    for topology in ('binary', 'csa4', 'csa2'):
        for width in range(40, 31, -1):
            cfg = dict(base, dp_topology=topology, guard_bits=width-32)
            for k in (*range(1, 65), *MIXED):
                yield 'grid', k, 64, cfg
            for k in (8, 17, 56, 64):
                yield 'chain', k, 64, dict(cfg, chain_length=16)
            if width == 40 or (topology == 'csa2' and width in (34, 36)):
                for k in STANDARD:
                    yield 'candidate', k, 1024, cfg


def check_budget(s):
    w, topology = int(s['partial_bits']), s['dp_topology']
    copies = 2 if topology == 'binary' else 1
    assert s['dp_total_latency'] == '10' and s['align_rounding'] == 'rtz'
    assert int(s['packed_local_bits']) == w * 320
    assert int(s['packed_output_bits']) == 1792*8 + w*320
    assert int(s['packed_adder_register_bits']) == w*64
    assert int(s['packed_local_read_bits']) == w*int(s['partial_reads'])
    assert int(s['packed_local_write_bits']) == w*int(s['partial_writes'])
    stages = sum(int(s[f'dp_reduce_stage_{i}_bits']) for i in range(1, 7))
    assert int(s['dp_data_register_bytes']) == 2*(8*29 + 2*(8*30+11) + stages)
    padding = (-w) % 8
    assert int(s['padded_private_data_bits']) == int(s['private_data_bytes'])*8
    assert int(s['packed_private_data_bits']) + (704+16*copies)*padding == int(s['padded_private_data_bits'])


def acceptance(totals):
    lookup = {(r['dataset'], r['mode']): r for r in totals}
    for w in range(32, 41):
        for dataset in ('bounded16', 'finite16', 'random_c16'):
            ref, trial = (lookup[dataset, name] for name in ('tcgen', f'raw27_{w}'))
            assert trial['samples'] == ref['samples']
            yield dict(width=w, dataset=dataset,
                       bit_match_margin=trial['bit_matches']-ref['bit_matches'],
                       within_one_margin=trial['within_one']-ref['within_one'],
                       p99_margin=ref['p99_ulp']-trial['p99_ulp'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    build = args.build_dir.resolve()
    exe, driver = build/'model/cmodel/mma_study', build/'numeric_driver'
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    def hashes():
        return dict(sources=fingerprint(), script=sha(Path(__file__)), mma=sha(exe),
                    numeric=sha(driver), comparison=sha(Path(__file__).with_name('compare_fp16_windows.py')),
                    helpers={t: sha(Path(__file__).with_name('study_fp16_phase'+t+'.py'))
                             for t in ('4', '4b', '4b5', '4c', '4d')})

    meta = hashes()
    accuracy.directed(driver)
    fields = '''dp_topology partial_bits dp_total_latency dp_tree_adders dp_compressors
        dp_max_compressor_layers dp_cpa_bits dp_max_cpa_slice_bits dp_data_register_bytes
        local_capacity_bytes output_buffer_bytes adder_data_register_bytes private_data_bytes
        packed_local_bits packed_output_bits packed_adder_register_bits packed_private_data_bits
        padded_private_data_bits estimated_private_control_bits chain_length measure_requests
        measure_cycles measure_gflops measure_p99_latency'''.split()
    fields.extend(f'dp_reduce_stage_{i}_bits' for i in range(1, 7))
    results, summary, latency, reference = [], [], [], {}
    with ThreadPoolExecutor(args.jobs) as pool:
        numeric = pool.submit(accuracy.compare, driver, 128, 'widths')
        for i, r in enumerate(pool.map(lambda case: measure(exe, case), cases())):
            s = r['stats']
            check_budget(s)
            info = dict(id=i, case=r['case'], workload=r['workload'])
            key = (r['case'], r['workload'])
            observed = (s['measure_cycles'], s['measure_useful_products'], r['details'])
            if s['dp_topology'] == 'binary' and s['partial_bits'] == '40':
                reference[key] = observed
            assert observed == reference[key], (key, s['dp_topology'], s['partial_bits'])
            if r['case'] == 'candidate' and isinstance(r['workload'], int):
                assert r['derived']['window_dp_utilization'] == 1
            summary.append(dict(**info, **{k: s[k] for k in fields}, **r['derived']))
            latency.extend(dict(**info, **d) for d in r['details'])
            results.append(r)
            if (i + 1) % 100 == 0:
                print(i + 1, key, flush=True)
        totals, per_k, worst = numeric.result()
    if hashes() != meta:
        raise RuntimeError('实验期间源码或程序发生变化')
    gates = list(acceptance(totals))
    passed = [w for w in range(32, 41) if all(min(r['bit_match_margin'], r['within_one_margin'],
             r['p99_margin']) >= 0 for r in gates if r['width'] == w)]
    meta.update(seed=accuracy.SEED, extra_seed=accuracy.SEED+1, samples_per_k=128, measurements=len(results),
                accepted_widths=passed)
    for name, rows in [('summary', summary), ('latency', latency), ('accuracy', totals),
                       ('accuracy_by_k', per_k), ('acceptance', gates)]:
        write_csv(out/(name+'.csv'), rows)
    for name, value in [('worst_cases', worst), ('provenance', meta)]:
        (out/(name+'.json')).write_text(json.dumps(value, indent=2)+'\n')
    (out/'results.json.gz').write_bytes(gzip.compress(
        json.dumps(dict(meta=meta, runs=results)).encode(), mtime=0))
    print(meta)


if __name__ == '__main__':
    main()
