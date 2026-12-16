"""阶段 J。将三类有序流窗口放大四倍，检查短周期重复对排名的影响。"""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import fingerprint, sha, write_csv
from study_fp16_phase4j import cases, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    exe = args.build_dir.resolve()/'model/cmodel/mma_study'
    out = args.output_dir

    def hashes():
        return dict(mma=sha(exe), sources=fingerprint(), script=sha(Path(__file__)),
                    helper=sha(Path(__file__).with_name('study_fp16_phase4j.py')))

    meta = hashes()
    tasks = [(name, label, k, 4096, dict(cfg, front_profile=0))
             for name, label, k, _, cfg in cases()
             if label == 'candidate' and k in ('ordered', 'all-ordered', 'tail-ordered')
             and name not in ('I1', 'I2', 'I4')]
    with ThreadPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(lambda t: run(exe, t), tasks))
    assert meta == hashes()
    rows = []
    for i, r in enumerate(runs):
        w = r['timings'][2048:6144]
        lat = sorted(t['retired']-t['accepted'] for t in w)
        s = r['stats']
        rows.append(dict(id=i, option=r['option'], workload=r['workload'],
                         measure_gflops=s['measure_gflops'], issue_gflops=r['derived']['issue_gflops'],
                         measure_p99_latency=s['measure_p99_latency'], maximum=lat[-1]))
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out/'windows.csv', rows)
    (out/'windows.json.gz').write_bytes(gzip.compress(json.dumps(dict(meta=meta, runs=runs)).encode(),
                                                     compresslevel=6, mtime=0))


if __name__ == '__main__':
    main()
