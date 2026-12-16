"""阶段 E 数值对照。只研究稠密 FP16 × FP16，C/D 为 FP32。"""
import argparse
import json
from pathlib import Path

from _shared import accuracy, fingerprint, sha, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--samples-per-k', type=int, default=128)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.samples_per_k < 1 or not (args.check or args.output_dir):
        parser.error('至少采样一次，并提供 --output-dir 或 --check')
    driver = args.build_dir.resolve() / 'numeric_driver'
    cases = accuracy.directed(driver)
    if args.check:
        return

    def hashes():
        return dict(sources=fingerprint(), script=sha(Path(__file__)), numeric_driver=sha(driver),
                    helpers={t: sha(Path(__file__).with_name('study_fp16_phase'+t+'.py'))
                             for t in ('4', '4d')})

    meta = hashes()
    totals, per_k, worst = accuracy.compare(driver, args.samples_per_k)
    if meta != hashes():
        raise RuntimeError('实验期间源码或程序发生变化')
    meta.update(seed=accuracy.SEED, extra_seed=accuracy.SEED+1, samples_per_k=args.samples_per_k,
                reference=accuracy.SOURCE+'MODEL.md', frozen=accuracy.SOURCE+'validation.py',
                frozen_f16_seed=103, frozen_words=['7fffffff', '49776bba'])
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'accuracy.csv', totals)
    write_csv(out/'accuracy_by_k.csv', per_k)
    for name, value in [('worst_cases', worst), ('directed', cases), ('numeric_provenance', meta)]:
        (out/(name+'.json')).write_text(json.dumps(value, indent=2)+'\n')
    print(meta)


if __name__ == '__main__':
    main()
