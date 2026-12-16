"""K16 dependency release and TMEM port competition in the integrated MMA model."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from archive_paths import ARCHIVE, ROOT, fingerprint, script, sha, write_csv
from common.measurement import run
from study_dp16_q import edges

BASE = dict(dp='fp16-k16', m=16, n=8, clock_mhz=1500, max_cycles=1000000,
            root_layout='k16-banked', reduction_queue=64, front_profile=1)
POLICIES = ('command', 'tile', 'tile-forward')


def cases():
    for policy in POLICIES:
        for width in range(8):
            yield policy, width, '1r1w', 0, 0, 32
        for width in (0, 1, 4, 6):
            for ports in ('1rw', '1r1w'):
                if ports == '1rw':
                    yield policy, width, ports, 0, 0, 32
                for rate in (8, 16, 32):
                    yield policy, width, ports, rate, 0, 32
                yield policy, width, ports, 32, 1, 32
                yield policy, width, ports, 8, 0, 4
    for ports in ('1rw', '1r1w'):
        for width in (0, 4):
            for start in (1, 4, 8, 12, 16, 20, 24, 28):
                yield 'tile', width, ports, 8, 0, 32, start


def measure(exe, job):
    policy, width, ports, rate, part, lanes = job[:6]
    start = job[6] if len(job) > 6 else 0
    cfg = dict(BASE, chain_length=8 if width else 1, chain_policy=policy, tmem_ports=ports,
               peer_words=rate, peer_partition=part, peer_lanes=lanes, peer_start=start)
    if width:
        cfg['chain_interleave'] = width
    result = run(exe, ('stage_s', 16, 1024, cfg), keep_timings=True)
    s, times = result['stats'], result['timings']
    assert s['chain_policy'] == policy and int(s['peer_start']) == start
    parents = edges(len(times), width)
    tags = {t['tag']: t for t in times}
    assert all(tags[p]['accepted'] < tags[t]['accepted'] and
               tags[p]['compute_done'] <= tags[t]['compute_done'] for t, p in parents.items())
    if policy == 'command':
        assert all(tags[p]['compute_done'] < tags[t]['accepted'] for t, p in parents.items())
    assert int(s['tile_releases']) == (0 if policy == 'command' else 16 * len(parents))
    assert int(s['d_forward_hits']) <= 128 * len(parents)
    if policy != 'tile-forward':
        assert int(s['d_forward_hits']) == 0
    cycles = int(s['measure_cycles'])
    reads, writes = (int(s[f'measure_tmem_{d}']) for d in ('reads', 'writes'))
    rd, wr = (int(s[f'measure_peer_{d}']) for d in ('reads', 'writes'))
    assert max(reads, writes) <= cycles * 16
    assert int(s['measure_tmem_conflicts']) == int(s['measure_tmem_mma_wait']) + int(s['measure_tmem_peer_wait'])
    assert int(s['measure_tmem_mma_lost']) <= int(s['measure_tmem_mma_wait'])
    assert int(s['measure_tmem_peer_lost']) <= int(s['measure_tmem_peer_wait'])
    assert bool(rd and wr) == bool(rate)
    if not part:
        assert max(reads + rd, writes + wr) <= cycles * 32
        assert s['measure_peer_wait'] == s['measure_tmem_peer_wait']
        if ports == '1rw':
            assert reads + writes + rd + wr <= cycles * 32
    if part or not rate:
        assert not any(int(s['measure_tmem_' + k]) for k in ('peer_wait', 'peer_lost', 'mma_lost'))
    row = dict(policy=policy, interleave=width, ports=ports, peer_words=rate,
               partition=part, lanes=lanes, start=start, cycles=cycles,
               issue_gflops=round(3 * int(s['measure_useful_products']) / cycles, 6),
               retire_gflops=s['measure_gflops'], p99=s['measure_p99_latency'],
               peer_read_rate=round(rd / cycles, 5), peer_write_rate=round(wr / cycles, 5),
               hit_pct=round(100 * int(s['d_forward_hits']) / (128 * len(parents)), 3) if parents else '')
    for key in ('tile_budget_wait', 'tile_wait', 'chain_overlap', 'tile_releases', 'd_forward_hits',
                'd_forward_port_wait', 'd_forward_fallback', 'tmem_chain_wait', 'tmem_reads', 'tmem_writes',
                'tmem_mma_wait', 'tmem_peer_wait', 'tmem_mma_lost', 'tmem_peer_lost',
                'peer_reads', 'peer_writes', 'peer_wait', 'root_bank_full'):
        row['measure_' + key] = s['measure_' + key]
    for key in ('tmem_reads', 'tmem_writes', 'd_forward_hits', 'private_data_bytes',
                'estimated_private_control_bits', 'output_buffer_bytes', 'peak_tmem_bytes'):
        row[key] = s[key]
    # Compare per-tag traces for idle versus other-partition traffic, ignoring only memory addresses.
    return row, [(t['tag'], t['accepted'], t['first_issue'], t['compute_done'], t['retired'])
                 for t in times] if not rate or part else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--out', type=Path, default=ARCHIVE / 'out/replay/dp16_s')
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    exe = args.exe.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, traces = [], {}
    with ThreadPoolExecutor(args.jobs) as pool:
        for row, trace in pool.map(lambda job: measure(exe, job), cases()):
            key = row['policy'], row['interleave'], row['ports']
            if not row['peer_words']:
                traces[key] = trace
            if row['partition']:
                assert traces[key] == trace, key
            rows.append(row)
    path = args.out / 'results.csv'
    write_csv(path, rows)
    scripts = [script(name) for name in ('study_dp16_s.py', 'study_dp16_q.py',
               'study_fp16_k16.py', 'study_fp16_phase4k.py', 'common/measurement.py',
               'common/experiment.py')]
    meta = dict(source_sha256=fingerprint(*scripts, ROOT / 'model/cmodel/test/test_k16_peer.py'),
                binary_sha256=sha(exe), results_sha256=sha(path), cases=len(rows),
                warmup=512, measure=1024, tail=64, k=16, base=BASE)
    (args.out / 'cmodel.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
