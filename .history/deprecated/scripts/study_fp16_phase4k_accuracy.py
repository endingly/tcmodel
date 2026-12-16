"""阶段 K。用阶段 F 的输入和门槛比较延迟进位、逐组定点和 raw27。"""
import argparse
import csv
import json
from pathlib import Path

from common.accuracy import SEED, compare, directed
from common.experiment import ROOT, sha, write_csv

REFERENCE = ROOT / 'docs/experiments/fp16_phase4f/accuracy.csv'
MODES = ('raw27_36', 'fixed32', 'deferred36')


def check_baselines(totals):
    """原始数据与比较方法均不得因新候选而改变。"""
    lookup = {(r['dataset'], r['mode']): r for r in totals}
    matches = 0
    with REFERENCE.open() as stream:
        for old in csv.DictReader(stream):
            if old['mode'] in ('raw27_36', 'tcgen', 'step_exact'):
                row = lookup[old['dataset'], old['mode']]
                if old != {k: str(v) for k, v in row.items()}:
                    raise ValueError((old, row))
                matches += 1
    if matches != sum(r['mode'] in ('raw27_36', 'tcgen', 'step_exact') for r in totals):
        raise ValueError('原有输入覆盖范围变动')
    return matches


def acceptance(totals):
    lookup = {(r['dataset'], r['mode']): r for r in totals}
    for mode in MODES:
        for dataset in ('bounded16', 'finite16', 'random_c16'):
            ref, row = lookup[dataset, 'tcgen'], lookup[dataset, mode]
            assert ref['samples'] == row['samples'] == 4096
            margins = dict(bit_match_margin=row['bit_matches'] - ref['bit_matches'],
                           within_one_margin=row['within_one'] - ref['within_one'],
                           p99_margin=ref['p99_ulp'] - row['p99_ulp'])
            yield dict(dataset=dataset, mode=mode, **margins, passed=min(margins.values()) >= 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    driver = args.build_dir.resolve() / 'numeric_driver'
    out = args.output_dir

    def hashes():
        inputs = ['model/fmodel/include/fmodel.hpp', 'model/fmodel/src/fmodel.cpp',
                  'model/fmodel/test/numeric_driver.cpp', 'scripts/common/__init__.py',
                  'scripts/common/experiment.py', 'scripts/common/accuracy.py']
        return dict(driver=sha(driver), script=sha(Path(__file__)), reference=sha(REFERENCE),
                    sources={name: sha(ROOT / name) for name in inputs})

    meta = hashes()
    directed(driver)
    totals, per_k, worst = compare(driver, 128, 'deferred')
    matched = check_baselines(totals)
    gates = list(acceptance(totals))
    accepted = [m for m in MODES if all(g['passed'] for g in gates if g['mode'] == m)]
    if hashes() != meta:
        raise RuntimeError('数值实验期间输入发生变化')
    meta.update(seed=SEED, extra_seed=SEED + 1, samples_per_k=128,
                matched_baseline_rows=matched, accepted=accepted)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'accuracy.csv', totals)
    write_csv(out / 'accuracy_by_k.csv', per_k)
    write_csv(out / 'accuracy_acceptance.csv', gates)
    for name, data in [('accuracy_provenance', meta), ('accuracy_worst', worst)]:
        (out / (name + '.json')).write_text(json.dumps(data, indent=2) + '\n')
    print(f'历史对照一致 {matched} 行，三类普通输入均过线的配置为 {accepted}')


if __name__ == '__main__':
    main()
