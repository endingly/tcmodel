"""阶段 J。在相同的后端和帧预算下拆分准入、派发的年龄仲裁。"""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import RANDOM, SEEDS, STANDARD, fingerprint, measure, sha, write_csv
from study_fp16_phase4i import OPTIONS, setup, validate

BASES = dict(I=setup(extra=4, l1=1, l2=1), H=OPTIONS['H'], ref32=OPTIONS['ref32'])


def cases():
    for base, modes in [('I', range(7)), ('H', (0, 3, 6)), ('ref32', (0, 3, 5, 6))]:
        for mode in modes:
            cfg = dict(BASES[base], group_order=mode)
            name = base + str(mode)
            for k in STANDARD:
                yield name, 'candidate', k, 1024, dict(cfg, front_profile=int(isinstance(k, str)))
            for seed in SEEDS[1:]:
                for k in RANDOM:
                    yield name, 'candidate', k, 1024, dict(cfg, mixed_seed=seed, front_profile=1)
            if mode == 0 or name in ('I3', 'I5', 'I6'):
                yield name, 'unprofiled', 'ordered', 1024, dict(cfg, front_profile=0)
            if base == 'I' and mode in (0, 3, 5, 6):
                for k in range(1, 65):
                    yield name, 'full_k', k, 64, cfg
                for k in (8, 17, 40, 56, 64):
                    yield name, 'chain', k, 256, dict(cfg, chain_length=16)


def run(exe, case):
    name, label, k, n, cfg = case
    r = measure(exe, ('candidate' if label == 'unprofiled' else label, k, n, cfg))
    validate(r)
    r.update(option=name, case=label)
    s = r['stats']
    assert int(s['group_order']) == cfg['group_order']
    assert int(s['group_order_control_bits']) == (24 if cfg['group_order'] else 0)
    assert int(s['front_profile']) == cfg.get('front_profile', 0)
    if r['timings']:
        w = r['timings'][n//2:n+n//2]
        assert sorted(t['retired']-t['accepted'] for t in w)[(99*n-1)//100] == int(s['measure_p99_latency'])
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    exe = args.build_dir.resolve()/'model/cmodel/mma_study'

    def hashes():
        return dict(sources=fingerprint(), mma=sha(exe), script=sha(Path(__file__)),
                    helpers={t: sha(Path(__file__).with_name('study_fp16_phase'+t+'.py'))
                             for t in ('4', '4b', '4b5', '4c', '4d', '4g', '4h', '4i')})

    meta, runs, rows, latency = hashes(), [], [], []
    fields = '''group_order group_order_control_bits front_profile adders l0_fifo l1_fifo l2_fifo
                l0_output_extra chain_length mixed_seed measure_requests measure_cycles measure_gflops
                measure_mean_latency measure_p99_latency measure_scheduler_frame_wait
                measure_scheduler_panel_wait measure_scheduler_channel_wait measure_l0_input_blocked
                measure_l0_output_blocked packed_private_data_bits private_data_bytes
                estimated_private_control_bits'''.split()
    tasks = list(cases())
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, r in enumerate(pool.map(lambda case: run(exe, case), tasks)):
            runs.append(r)
            info = dict(id=i, option=r['option'], case=r['case'], workload=r['workload'])
            rows.append(dict(**info, **{k: r['stats'][k] for k in fields}, **r['derived']))
            latency.extend(dict(**info, **d) for d in r['details'])
            if (i+1) % 20 == 0:
                print(i+1, len(tasks), r['option'], flush=True)
    assert meta == hashes()
    meta['measurements'] = len(runs)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'summary.csv', rows)
    write_csv(out/'latency.csv', latency)
    (out/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
    (out/'results.json.gz').write_bytes(gzip.compress(json.dumps(dict(meta=meta, runs=runs)).encode(),
                                                     compresslevel=6, mtime=0))


if __name__ == '__main__':
    main()
