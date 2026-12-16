"""阶段 I 补测。核验独立末项配较深 L0 出口，尝试从上级 FIFO 回收等量存储。"""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import RANDOM, SEEDS, STANDARD, fingerprint, measure, sha, write_csv
from study_fp16_phase4i import OPTIONS, setup, validate


def cases():
    for name, cfg in (('H_q6', OPTIONS['H_q6']), ('511_q6', setup(extra=4, l1=1, l2=1)),
                      ('521_q6', setup(extra=4, l2=1)), ('521_q4', setup(extra=2, l2=1)),
                      ('541_q6_c5', setup(2, extra=4, l1=4, l2=1, cells=5))):
        for k in range(1, 65):
            yield name, 'full_k', k, 64, cfg
        for k in (8, 17, 40, 56, 64):
            yield name, 'chain', k, 256, dict(cfg, chain_length=16)
        for k in STANDARD:
            yield name, 'candidate', k, 1024, cfg
        for seed in SEEDS[1:]:
            for k in RANDOM:
                yield name, 'seeds', k, 1024, dict(cfg, mixed_seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    exe = args.build_dir.resolve()/'model/cmodel/mma_study'
    out = args.output_dir
    meta = json.loads((out/'provenance.json').read_text())
    assert meta['mma'] == sha(exe) and meta['sources'] == fingerprint()
    assert meta['script'] == sha(Path(__file__).with_name('study_fp16_phase4i.py'))
    meta = dict(sources=fingerprint(), mma=sha(exe), script=sha(Path(__file__)), helper=meta['script'])
    tasks, runs, rows = list(cases()), [], []
    keys = '''l0_tail_share l0_output_extra l0_slots l0_fifo l1_fifo l2_fifo mixed_seed
              measure_gflops measure_p99_latency measure_l0_contention measure_l0_input_blocked
              measure_l0_output_blocked measure_l0_no_cell measure_l0_port_wait
              local_capacity_bytes output_buffer_bytes packed_private_data_bits private_data_bytes
              estimated_private_control_bits'''.split()
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, r in enumerate(pool.map(lambda x: measure(exe,x[1:]), tasks)):
            validate(r)
            rows.append(dict(id=i, option=tasks[i][0], case=r['case'], workload=r['workload'],
                             **{k:r['stats'][k] for k in keys}, **r['derived']))
            runs.append(r)
            if (i+1)%98 == 0:
                print(i+1, tasks[i][0], flush=True)
    assert meta['mma'] == sha(exe) and meta['sources'] == fingerprint()
    write_csv(out/'depth.csv', rows)
    (out/'depth.json.gz').write_bytes(gzip.compress(
        json.dumps(dict(meta=meta, runs=runs)).encode(), mtime=0))


if __name__ == '__main__':
    main()
