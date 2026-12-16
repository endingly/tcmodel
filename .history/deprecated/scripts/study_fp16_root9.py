"""Resident FP16 root-table and TMEM arbitration experiments. No RTL required."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from common.measurement import run


def cases(smoke):
    # Replay root stalls at a longer window and isolate the cost of the return stage.
    for width, start in ((0, 27), (4, 20), (4, 26)):
        for bind, depth, writes in ((0, 8, 1), (0, 8, 2), (1, 8, 2), (0, 9, 2), (1, 9, 2)):
            yield 'replay', width, start, 8, dict(fixed_cpa=bind, reduction_queue=8*depth,
                                                 root_c_writes=writes)
    for mode in ('fifo', 'window', 'banked'):
        for width in (0, 1, 4):
            yield 'returns', width, 0, 0, dict(c_return=mode, tmem_ports='1r1w')
    starts = (0, 27) if smoke else (0, 4, 20, 27)
    for arb in ('source', 'direction'):
        for shift in (0, 1, 2, 3, 4, None):
            mapping = dict(tmem_mapping='lane') if shift is None else dict(tmem_xor_shift=shift)
            for rate in ((8,) if smoke else (4, 6, 8, 12, 16)):
                for start in starts:
                    yield 'mapping', 0, start, rate, dict(tmem_arb=arb, **mapping)
    # Stress the two leading XOR shifts at a non-divisor rate and at overload.
    # Sweep the entire phase range independently of the four screening lanes.
    if not smoke:
        for arb in ('source', 'direction'):
            for shift in (2, 3):
                cfg = dict(tmem_arb=arb, tmem_xor_shift=shift)
                for rate in (6, 12):
                    for start in range(32):
                        yield 'stress', 0, start, rate, cfg
            for width in (0, 4):
                for start in range(32):
                    yield 'depth8', width, start, 8, dict(tmem_arb=arb, reduction_queue=64)
                for span in (4, 8, 16, 32):
                    for start in (0, span - 1):
                        yield 'span', width, start, 8, dict(tmem_arb=arb, peer_lanes=span)
    for ports, arb in (('1rw', 'source'), ('1rw', 'direction'), ('1r1w', 'source')):
        cfg = dict(tmem_ports=ports, tmem_arb=arb)
        for width in (0, 4):
            for start in ((0, 27) if smoke else range(32)):
                yield 'phase', width, start, 8, cfg
            yield 'idle', width, 0, 0, cfg
            yield 'remote', width, 0, 32, dict(cfg, peer_partition=1)
            for depth in (7, 8, 9):
                for start in starts:
                    yield 'depth', width, start, 8, dict(cfg, reduction_queue=8*depth)


def measure(exe, job, smoke):
    label, width, start, rate, changes = job
    cfg = dict(dp='fp16-root9', m=16, n=8, clock_mhz=1500, front_profile=1, tmem_ports='1rw',
               chain_length=8 if width else 1, peer_words=rate, peer_start=start)
    if width:
        cfg['chain_interleave'] = width
    cfg.update(changes)
    n = 64 if smoke else (1024 if label == 'replay' else 256)
    result = run(exe, (label, 16, n, cfg), keep_timings=label in ('idle', 'remote'))
    s = result['stats']
    count = int(s['measure_cycles'])
    keys = ('dp_tasks dp_no_join dp_incomplete dp_no_grant dp_event_blocked dp_stalls '
            'root_stalls root_bank_full root_write_conflicts root_response_conflicts '
            'root_c_second_writes c_return_commits cpa_stalls ack_conflicts tag_wait '
            'd_write_stalls tmem_reads tmem_writes peer_reads peer_writes '
            'tmem_mma_wait tmem_peer_wait tmem_mma_lost tmem_peer_lost')
    v = {k: int(s['measure_' + k]) for k in keys.split()}
    assert sum(x for k, x in v.items() if k.startswith('dp_')) == 8*count
    assert int(s['measure_useful_products']) == 16*v['dp_tasks']
    assert s['c_return_commits'] == s['tmem_reads']
    assert int(s['root_depth']) == cfg.get('reduction_queue', 72)//8
    assert int(s['peak_root_bank']) <= int(s['root_depth'])
    assert s['tmem_arb'] == cfg.get('tmem_arb', 'source')
    assert int(s['fixed_cpa']) == cfg.get('fixed_cpa', 1)
    assert v['root_stalls'] == v['root_bank_full'] + v['root_write_conflicts']
    if int(s['fixed_cpa']):
        assert int(s['root_write_conflicts']) == 0
    writes = int(s['root_c_returns_per_bank'])
    assert writes == cfg.get('root_c_writes', 2)
    assert v['c_return_commits'] <= count*8*writes
    assert 2*v['root_c_second_writes'] <= v['c_return_commits']
    if writes == 1:
        assert int(s['root_c_second_writes']) == 0
    if not cfg.get('peer_partition'):
        total = [v['tmem_' + d] + v['peer_' + d] for d in ('reads', 'writes')]
        assert max(total) <= 32*count
        if s['tmem_ports'] == '1rw':
            assert sum(total) <= 32*count
    for d in ('reads', 'writes'):
        assert v['tmem_'+d] <= 16*count and bool(v['peer_'+d]) == bool(rate)
    row = dict(case=label, width=width, start=start, rate=rate, span=cfg.get('peer_lanes', 32),
               ports=s['tmem_ports'],
               arb=s['tmem_arb'], mapping=s['tmem_mapping'], shift=s['tmem_xor_shift'],
               bind=s['fixed_cpa'], depth=s['root_depth'], writes=writes, mode=s['c_return'],
               n=n, cycles=count, issue=round(48*v['dp_tasks']/count, 6),
               retire=s['measure_gflops'], p99=s['measure_p99_latency'],
               private_bytes=s['private_data_bytes'], control_bits=s['estimated_private_control_bits'],
               **v)
    trace = [tuple(t[k] for k in ('tag', 'accepted', 'first_issue', 'compute_done', 'retired'))
             for t in result['timings']]
    return row, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT/'out/fp16_root9/results')
    args = parser.parse_args()
    exe = args.exe.resolve()
    rows, idle = [], {}
    with ThreadPoolExecutor(args.jobs) as pool:
        for row, trace in pool.map(lambda job: measure(exe, job, args.smoke), cases(args.smoke)):
            key = row['ports'], row['arb'], row['width']
            if row['case'] == 'idle':
                idle[key] = trace
            elif row['case'] == 'remote':
                assert trace == idle[key]
            rows.append(row)
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'results.csv', rows)
    files = [Path(__file__).resolve(), ROOT/'scripts/common/experiment.py',
             ROOT/'scripts/common/measurement.py']
    meta = dict(cases=len(rows), smoke=args.smoke, clock_mhz=1500, shape=[16, 8, 16],
                warmup='n/2', tail=64, cross_partition_checks=len(idle),
                source_sha256=fingerprint(*files), binary_sha256=sha(exe),
                results_sha256=sha(out/'results.csv'))
    (out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(len(rows), 'verified')


if __name__ == '__main__':
    main()
