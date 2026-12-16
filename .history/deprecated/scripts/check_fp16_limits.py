"""Pair each limiting condition with a targeted change, preserving the issued workload."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from common.measurement import run
from study_fp16_pipeline import BASE, MODES, measure


def experiments():
    for key, constraint, changes in (
        ('ab16', dict(shared_read_words=16), [dict(operand_buffers=16), dict(frames_per_dp=40),
                                             dict(operand_buffers=16, frames_per_dp=40)]),
        ('ab24', dict(shared_read_words=24), [dict(operand_buffers=16), dict(frames_per_dp=40),
                                             dict(operand_buffers=16, frames_per_dp=40)]),
        ('ab_latency', dict(shared_read_latency=3), [dict(operand_buffers=16), dict(frames_per_dp=40),
                                                     dict(operand_buffers=16, frames_per_dp=40)]),
        ('c_latency', dict(tmem_read_latency=4), [dict(reduction_queue=72), dict(frames_per_dp=40)]),
        ('tags', dict(write_tags=32), [dict(write_tags=40), dict(write_tags=48), dict(write_tags=56)]),
        ('add_ii2', dict(add_ii=2), [dict(final_ports=4), dict(reduction_queue=72)]),
    ):
        for change in [{}, *changes]:
            yield key, 0, constraint | change
    for width in (0, 4):
        for frames in range(34, 41):
            for words, latency in ((16, 1), (24, 1), (32, 3)):
                yield 'prefetch', width, dict(frames_per_dp=frames, operand_buffers=16,
                                              shared_read_words=words, shared_read_latency=latency)
    for width in (1, 2, 3, 4):
        for cfg in ({}, dict(chain_policy='command'), dict(chain_policy='tile-forward'),
                    dict(frames_per_dp=40), dict(operand_buffers=16), dict(reduction_queue=72),
                    dict(tmem_read_latency=1), dict(tmem_write_latency=1),
                    dict(finalizer_stages=2), dict(add_latency=1)):
            yield 'dependency', width, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--out', type=Path, default=ROOT/'out/fp16_pipeline')
    opts = parser.parse_args()
    exe = opts.exe.resolve()
    jobs = list(experiments())

    def evaluate(job):
        row, _ = measure(exe, job, 1024)
        return dict(overrides=json.dumps(job[2], sort_keys=True), **row)

    with ThreadPoolExecutor(opts.jobs) as pool:
        rows = list(pool.map(evaluate, jobs))
    opts.out.mkdir(parents=True, exist_ok=True)
    path = opts.out/'limits.csv'
    write_csv(path, rows)
    sources = [ROOT/'scripts'/name for name in ('check_fp16_limits.py', 'study_fp16_pipeline.py',
                                                'common/experiment.py', 'common/measurement.py')]
    meta = dict(source_sha256=fingerprint(*sources), binary_sha256=sha(exe),
                results_sha256=sha(path), cases=len(rows), warmup=512, measure=1024, tail=64)
    # Recheck the reduced A/B bandwidth together with return traffic. Distinguish startup
    # reordering from steady-state arbitration by also recording the full run.
    def combined(job):
        width, mode, start, narrow = job
        cfg = dict(BASE, chain_length=8 if width else 1, tmem_ports='1r1w',
                   c_return=mode, peer_words=8, peer_start=start)
        if width:
            cfg['chain_interleave'] = width
        if narrow:
            cfg.update(shared_read_words=16, operand_buffers=16, frames_per_dp=38)
        s = run(exe, ('combined', 16, 1024, cfg))['stats']
        ticks = int(s['measure_cycles'])
        assert int(s['c_return_commits']) == int(s['tmem_reads'])
        # Grants can cross either boundary of a retirement window.
        for direction in ('reads', 'writes'):
            peer = int(s['measure_peer_' + direction])
            assert peer > 0 and peer + int(s['measure_tmem_' + direction]) <= 32*ticks
        result = dict(interleave=width, mode=mode, start=start, ab_width=16 if narrow else 32,
                      cycles=ticks, issue=round(3*int(s['measure_useful_products'])/ticks, 6))
        keys = ('c_return_bypasses', 'root_response_conflicts', 'c_return_input_stalls')
        for key in keys:
            result[key] = s[key]
            result['measure_'+key] = s['measure_'+key]
        for key in ('measure_dp_no_join', 'measure_dp_incomplete', 'measure_dp_stalls',
                    'measure_dp_no_grant', 'measure_dp_event_blocked', 'measure_dp_tasks',
                    'measure_p99_latency', 'measure_peer_reads', 'measure_peer_writes',
                    'measure_shared_bytes', 'private_data_bytes', 'estimated_private_control_bits'):
            result[key] = s[key]
        assert sum(int(v) for k, v in result.items() if k.startswith('measure_dp_')) == 8*ticks
        return result

    combinations = [(w, m, i, narrow) for w in (0, 4) for m in MODES for i in range(32)
                    for narrow in ([True, False] if m == 'window' else [True])]
    with ThreadPoolExecutor(opts.jobs) as pool:
        joint = list(pool.map(combined, combinations))
    joint_path = opts.out/'combined.csv'
    write_csv(joint_path, joint)
    meta.update(combined_cases=len(joint), combined_sha256=sha(joint_path))
    (opts.out/'limits.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(len(rows), len(joint), 'verified')


if __name__ == '__main__':
    main()
