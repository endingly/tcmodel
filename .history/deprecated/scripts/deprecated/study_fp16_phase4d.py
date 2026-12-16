"""阶段 D。DP8 归约精度、共享指数和流水资源实验。"""
import argparse
import gzip
import itertools
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import MIXED, STANDARD, accuracy as numeric, fingerprint, measure, sha, write_csv
from study_fp16_phase4c import CANDIDATE

POLICIES = list(itertools.product(('tree', 'shared', 'fixed'), (0, 8, 16)))


def cases():
    for mode, guard in POLICIES:
        cfg = dict(CANDIDATE, dp_reduction=mode, guard_bits=guard)
        for k in STANDARD:
            yield 'matched', k, 1024, cfg
    shared = dict(CANDIDATE, dp_reduction='shared', guard_bits=8, align_latency=2)
    for align, add, frames in itertools.product((1, 2, 3), (1, 2), (22, 24)):
        cfg = dict(shared, align_latency=align, dp_add_latency=add, frames_per_dp=frames)
        for k in (8, 16, 24, 40, 64, 'random', 'all-random'):
            yield 'latency', k, 128, cfg
    for k in (*range(1, 65), *MIXED):
        yield 'candidate', k, 1024, dict(shared, dp_reduction='fixed', frames_per_dp=24)
        if k in STANDARD:
            yield 'shared_aligned', k, 1024, dict(shared, frames_per_dp=24)
    for k in STANDARD:
        yield 'fast_integer', k, 1024, dict(shared, dp_add_latency=1)
        yield 'slow_tree', k, 1024, dict(CANDIDATE, guard_bits=8, frames_per_dp=24,
                                          arithmetic_timing='conservative')
        yield 'slow_shared', k, 1024, dict(shared, frames_per_dp=24, arithmetic_timing='conservative')
        yield 'slow_fixed', k, 1024, dict(shared, dp_reduction='fixed', frames_per_dp=24,
                                        arithmetic_timing='conservative')
    slow = dict(shared, dp_reduction='fixed', frames_per_dp=24, arithmetic_timing='conservative')
    for contexts, entries in itertools.product((7, 8, 9), (16, 20, 24)):
        yield 'short_credit', 8, 128, dict(slow, contexts=contexts, short_entries=entries)
    for k in STANDARD:
        yield 'slow_credit', k, 1024, dict(slow, contexts=8, short_entries=20)
    for mode, k in itertools.product(('tree', 'shared', 'fixed'), (8, 17, 56, 64)):
        yield 'chain', k, 1024, dict(CANDIDATE, dp_reduction=mode, guard_bits=8, chain_length=16)


def evaluate(driver, inputs):
    lines = ['policies 8 %d %x ' % (len(a), c) + ' '.join(f'{v:x}' for v in a + b)
             for a, b, c in inputs]
    p = subprocess.run([driver], text=True, input='\n'.join(lines)+'\n', check=True,
                       capture_output=True, timeout=180)
    outputs = [[int(v, 16) for v in line.split()] for line in p.stdout.splitlines()]
    assert len(outputs) == len(inputs) and all(len(v) == 1 + len(POLICIES) for v in outputs)
    return outputs


def accuracy(driver, repetitions):
    data = numeric.sample_inputs(repetitions)
    result = {}
    for label, inputs in data.items():
        result[label] = evaluate(driver, inputs)
    data['cancel_c'] = [(a, b, ref[0] ^ 0x80000000)
                        for (a, b, _), ref in zip(data['finite'], result['finite'])]
    result['cancel_c'] = evaluate(driver, data['cancel_c'])
    totals, per_k, worst = [], [], []
    for label, inputs in data.items():
        for j, (mode, g) in enumerate(POLICIES, 1):
            info = dict(dataset=label, mode=mode, partial_bits=32+g)
            groups = defaultdict(list)
            max_distance = -1
            for (a, b, c), bits in zip(inputs, result[label]):
                exact, actual = bits[0], bits[j]
                distance = abs(numeric.rank(exact)-numeric.rank(actual))
                groups[len(a)].append((distance, abs(numeric.fp(exact)-numeric.fp(actual)), exact == actual,
                                       numeric.rank(exact) != 0 and numeric.rank(actual) == 0))
                if distance > max_distance:
                    max_distance = distance
                    example = dict(**info, k=len(a), a=a, b=b, c=c, exact=exact, actual=actual)
            totals.append(dict(**info, **numeric.metrics([v for group in groups.values() for v in group])))
            per_k.extend(dict(**info, k=k, **numeric.metrics(v)) for k, v in groups.items())
            worst.append(example)
    return totals, per_k, worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--samples-per-k', type=int, default=128)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.samples_per_k < 1:
        parser.error('每个 K 至少采样一次')
    build = args.build_dir.resolve()
    exe, driver = build/'model/cmodel/mma_study', build/'numeric_driver'

    def hashes():
        return dict(sources=fingerprint(), script=sha(Path(__file__)), mma=sha(exe),
                    numeric_driver=sha(driver),
                    helpers={t: sha(Path(__file__).with_name('study_fp16_phase'+t+'.py'))
                             for t in ('4', '4b', '4b5', '4c')})

    meta = hashes()
    results, summary, latency = [], [], []
    fields = '''arithmetic_policy guard_bits partial_bits align_latency dp_total_latency
        mul_latency dp_add_latency add_latency frames_per_dp contexts short_entries_per_dp peak_tmem_bytes chain_length measure_requests
        measure_cycles measure_gflops batch_gflops measure_p95_latency measure_p99_latency
        measure_scheduler_frame_wait measure_scheduler_channel_wait measure_scheduler_panel_wait
        measure_short_full peak_short_per_dp measure_ack_conflicts measure_root_bank_full
        local_capacity_bytes output_buffer_bytes local_read_bytes local_write_bytes
        dp_data_register_bytes adder_data_register_bytes private_data_bytes
        estimated_private_control_bits'''.split()
    with ThreadPoolExecutor(args.jobs) as pool:
        precision = pool.submit(accuracy, driver, args.samples_per_k)
        for i, r in enumerate(pool.map(lambda case: measure(exe, case), cases())):
            s = r['stats']
            byte_width = int(s['partial_bits']) // 8
            assert int(s['local_capacity_bytes']) == 320 * byte_width
            assert int(s['output_buffer_bytes']) == 3072 + 320 * (byte_width - 4)
            assert int(s['local_read_bytes']) == int(s['partial_reads']) * byte_width
            assert int(s['local_write_bytes']) == int(s['partial_writes']) * byte_width
            info = dict(id=i, case=r['case'], workload=r['workload'])
            summary.append(dict(**info, **{k: s[k] for k in fields}, **r['derived']))
            latency.extend(dict(**info, **d) for d in r['details'])
            results.append(r)
            if (i + 1) % 20 == 0:
                print(i + 1, r['case'], r['workload'], flush=True)
        totals, per_k, worst = precision.result()
    if hashes() != meta:
        raise RuntimeError('实验期间源码或程序发生变化')
    meta.update(seed=numeric.SEED, samples_per_k=args.samples_per_k, measurements=len(results))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('summary', summary), ('latency', latency), ('accuracy', totals),
                       ('accuracy_by_k', per_k)]:
        write_csv(out/(name+'.csv'), rows)
    for name, value in [('worst_cases', worst), ('provenance', meta)]:
        (out/(name+'.json')).write_text(json.dumps(value, indent=2)+'\n')
    (out/'results.json.gz').write_bytes(gzip.compress(
        json.dumps(dict(meta=meta, runs=results)).encode(), mtime=0))
    print(meta)


if __name__ == '__main__':
    main()
