"""阶段 L。对比控制寄存复制和符号扩展压缩，逐项复核阶段 K。"""
import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from study_fp16_phase4k import cases, defaults, hashes, run, sha, write_csv

K = Path(__file__).resolve().parents[1] / 'docs/experiments/fp16_phase4k/results.json.gz'
FIELDS = '''mixed_seed measure_requests dp_total_latency dp_stage_1_bits dp_stage_2_bits
            dp_replica_bits dp_shift_max_selects dp_sign_max_xors dp_data_register_bytes
            packed_private_data_bits private_data_bytes estimated_private_control_bits
            measure_cycles measure_gflops measure_p99_latency'''.split()


def compare(exe, entry):
    index, task, old, layout = entry
    name, case, k, n, cfg = task
    assert (name, case, k) == (old['option'], old['case'], old['workload'])
    cfg = dict(cfg, csa_layout=layout)
    now = run(exe, (name, case, k, n, cfg))
    # 仅允许布局元数据与两个寄存边界的数据预算变化，全部已有时序及统计逐字段比较。
    for field in ('timings', 'details', 'derived'):
        assert now[field] == old[field], (index, layout, field)
    s, expected = now['stats'], old['stats'].copy()
    copies = 48 if layout == 'replicated' else 0
    sinks = 40 if copies else 80
    expected.update(csa_layout=layout, dp_replica_bits=str(copies),
                    dp_shift_max_selects=str(sinks), dp_sign_max_xors=str(sinks))
    saved = (24 if name == 'D' else 48) if layout != 'full' else 0
    delta_bits = (copies - saved) * 16
    for key, delta in (('dp_stage_1_bits', copies), ('dp_stage_2_bits', -saved),
                       ('dp_data_register_bytes', delta_bits // 8),
                       ('private_data_bytes', delta_bits // 8),
                       ('packed_private_data_bits', delta_bits),
                       ('padded_private_data_bits', delta_bits)):
        expected[key] = str(int(expected[key]) + delta)
    assert s == expected, (index, layout, expected.items() ^ s.items())
    return dict(k_id=index, option=name, case=case, workload=k, layout=layout,
                csa_cycles=cfg['csa_cycles'], **{key: s[key] for key in FIELDS},
                issue_gflops=now['derived']['issue_gflops'], timings=len(now['timings']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    exe = args.build_dir.resolve() / 'model/cmodel/mma_study'

    def inputs():
        return dict(k_inputs=hashes(exe), script=sha(Path(__file__)), archive=sha(K))

    provenance = inputs()
    previous = json.loads(gzip.decompress(K.read_bytes()))
    assert list(defaults(exe))
    jobs = []
    for i, (task, old) in enumerate(zip(cases(), previous['runs'], strict=True)):
        if task[0] not in ('D', 'F'):
            continue
        jobs.append((i, task, old, 'replicated'))
        if task[1] in ('full_k', 'csa', 'chain'):
            jobs.append((i, task, old, 'compact'))
        if task[1] == 'csa':
            jobs.append((i, task, old, 'full'))
    rows = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for row in pool.map(lambda item: compare(exe, item), jobs):
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), len(jobs), flush=True)
    assert provenance == inputs()
    provenance.update(cases=len(rows), timings=sum(r['timings'] for r in rows))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'summary.csv', rows)
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(provenance['cases'], provenance['timings'])


if __name__ == '__main__':
    main()
