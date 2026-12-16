"""阶段 F 补测。对 K16 普通输入更换随机种子，检查最窄合格位宽是否稳定。"""
import argparse
from pathlib import Path
import random

from _shared import accuracy, write_csv
from study_fp16_phase4f import acceptance


def sample(driver, seed, n=4096):
    rng = random.Random(seed)
    for dataset in ('bounded16', 'finite16', 'random_c16'):
        lo, hi = (12 << 10, 18 << 10) if dataset == 'bounded16' else (0, 0x7c00)

        def vector():
            return [rng.randrange(lo, hi) | rng.getrandbits(1) << 15 for _ in range(16)]

        inputs = [(vector(), vector(), (rng.randrange(accuracy.INF) | rng.getrandbits(1) << 31)
                   if dataset == 'random_c16' else 0) for _ in range(n)]
        rows = accuracy.evaluate(driver, inputs, 'widths')
        for mode in rows[0]:
            if mode == 'exact':
                continue
            ulps = sorted(abs(accuracy.rank(r[mode]) - accuracy.rank(r['exact'])) for r in rows)
            yield dict(seed=seed, dataset=dataset, mode=mode, samples=n,
                       bit_matches=sum(r[mode] == r['exact'] for r in rows),
                       within_one=sum(d <= 1 for d in ulps),
                       p99_ulp=ulps[(99*n-1)//100], max_ulp=ulps[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    driver = args.build_dir.resolve()/'numeric_driver'
    results, gates = [], []
    for seed in (1, 42, 1729, 65537, 2026, 2027, 314159, 8675309):
        batch = list(sample(driver, seed))
        results.extend(batch)
        gates.extend(dict(seed=seed, **r) for r in acceptance(batch))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir/'seeds.csv', results)
    write_csv(args.output_dir/'seed_margins.csv', gates)


if __name__ == '__main__':
    main()
