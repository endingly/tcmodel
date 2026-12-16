"""阶段 G 补测。对 K40 满发的四种 FIFO 配置作同种子长窗比较。"""
import argparse
import csv
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import fingerprint, measure, sha, write_csv
from study_fp16_phase4g import BASE, validate

RANDOM = ('random', 'all-random', 'tail-random')
SEEDS = (2026, 1, 42, 1729, 65537)


def cases():
    for l1, l2 in ((2, 3), (3, 2)):
        cfg = dict(BASE, adders=32, l1_fifo=l1, l2_fifo=l2)
        yield 'candidate', 40, 1024, cfg
        for seed in SEEDS:
            for k in RANDOM:
                yield 'seeds', k, 1024, dict(cfg, mixed_seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    exe = args.build_dir.resolve()/'model/cmodel/mma_study'
    out = args.output_dir
    meta = json.loads((out/'provenance.json').read_text())
    assert meta['mma'] == sha(exe) and meta['sources'] == fingerprint()
    assert meta['script'] == sha(Path(__file__).with_name('study_fp16_phase4g.py'))
    with (out/'summary.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['case'] in ('candidate', 'seeds')
                and r['adders'] == '32' and r['workload'] in (*RANDOM, '40')]
    with ThreadPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(lambda case: measure(exe, case), cases()))
    for r in runs:
        validate(r)
        rows.append(dict(workload=str(r['workload']), **r['stats'], **r['derived']))
    summary = []
    for l1, l2 in ('22', '23', '32', '33'):
        subset = [r for r in rows if r['l1_fifo'] == l1 and r['l2_fifo'] == l2]
        assert len(subset) == 16
        fixed = next(r for r in subset if r['workload'] == '40')
        for k in RANDOM:
            samples = [r for r in subset if r['workload'] == k]
            assert sorted(int(r['mixed_seed']) for r in samples) == sorted(SEEDS)
            rates = [float(r['measure_gflops']) for r in samples]
            summary.append(dict(l1=l1, l2=l2, workload=k,
                                k40_issue=fixed['issue_gflops'],
                                packed_bytes=int(fixed['packed_private_data_bits'])//8,
                                control_bits=fixed['estimated_private_control_bits'],
                                mean=statistics.mean(rates), minimum=min(rates), maximum=max(rates),
                                worst_p99=max(int(r['measure_p99_latency']) for r in samples)))
    write_csv(out/'fifo_sensitivity.csv', summary)
    (out/'fifo_runs.json').write_text(json.dumps(dict(script=sha(Path(__file__)), runs=runs))+'\n')


if __name__ == '__main__':
    main()
