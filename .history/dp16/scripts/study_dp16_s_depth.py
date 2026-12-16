"""Sweep the starting lane of the competing stream and the K16 root depth."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from archive_paths import ARCHIVE, ROOT, fingerprint, script, sha, write_csv
from common.measurement import run
from study_dp16_s import BASE


def measure(exe, job):
    depth, start = job
    cfg = dict(BASE, chain_policy='tile', chain_length=1, tmem_ports='1r1w',
               peer_words=8, peer_partition=0, peer_lanes=32, peer_start=start,
               reduction_queue=8*depth)
    s = run(exe, ('depth', 16, 1024, cfg))['stats']
    assert int(s['root_depth']) == depth and int(s['peer_start']) == start
    t = int(s['measure_cycles'])
    for suffix in ('reads', 'writes'):
        assert int(s['measure_tmem_' + suffix]) + int(s['measure_peer_' + suffix]) <= 32*t
    row = dict(depth=depth, start=start, cycles=t, p99=s['measure_p99_latency'],
               issue_gflops=round(3 * int(s['measure_useful_products']) / t, 6),
               private_bytes=s['private_data_bytes'], control_bits=s['estimated_private_control_bits'])
    for name in ('root_response_conflicts', 'root_read_conflicts', 'root_select_conflicts',
                 'root_bank_full', 'cpa_stalls', 'ack_conflicts', 'write_fifo_full',
                 'd_write_stalls', 'tag_wait', 'tmem_mma_lost', 'tmem_mma_wait',
                 'tmem_peer_lost', 'tmem_peer_wait', 'peer_reads', 'peer_writes'):
        row[name] = s['measure_' + name]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--out', type=Path, default=ARCHIVE / 'out/replay/dp16_s')
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    exe = args.exe.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [(d, i) for d in (8, 9, 10, 12) for i in range(32)]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda job: measure(exe, job), cases))
    path = args.out / 'depth.csv'
    write_csv(path, rows)
    scripts = [script(name) for name in ('study_dp16_s_depth.py', 'study_dp16_s.py',
               'study_dp16_q.py', 'study_fp16_k16.py', 'study_fp16_phase4k.py',
               'common/measurement.py', 'common/experiment.py')]
    meta = dict(source_sha256=fingerprint(*scripts), binary_sha256=sha(exe), results_sha256=sha(path),
                cases=len(rows), warmup=512, measure=1024, tail=64, k=16, base=BASE)
    (args.out / 'depth.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
