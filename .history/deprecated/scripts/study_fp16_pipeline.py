"""Isolate lost issue slots and replay C return arbitration on the resident FP16 pipeline."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from common.measurement import run

BASE = dict(dp='fp16-k16', m=16, n=8, clock_mhz=1500, max_cycles=1000000,
            root_layout='k16-banked', reduction_queue=64, front_profile=1, chain_policy='tile')
MODES = ('fifo', 'staged', 'window', 'banked')
MISSES = 'dp_no_join dp_incomplete dp_no_grant dp_event_blocked dp_stalls'.split()
COUNTS = MISSES + """
dp_tasks shared_bytes scheduler_frame_wait scheduler_panel_wait scheduler_channel_wait
operand_root_missing operand_root_blocked reservation_wait_stalls output_stalls
root_bank_full root_read_conflicts root_response_conflicts root_select_conflicts cpa_stalls
c_return_commits c_return_buffered c_return_bypasses c_return_input_stalls
d_write_stalls write_fifo_full tag_wait ack_conflicts tile_wait tmem_chain_wait
tmem_reads tmem_writes tmem_mma_lost tmem_mma_wait tmem_peer_lost tmem_peer_wait
peer_reads peer_writes peer_wait
""".split()


def cases(smoke):
    yield 'base', 0, {}
    for key, values in dict(
        contexts=[4, 5, 6, 8], frames_per_dp=[24, 30, 32, 33, 36, 40],
        reservation_window=[4, 5, 7], operand_buffers=[8, 16],
        shared_read_words=[16, 20, 24, 28, 30, 31], shared_read_latency=[2, 3, 4],
        broadcast_width=[8], cpa_ports=[1], final_ports=[1], add_ii=[2],
        add_latency=[1, 3, 4], finalizer_stages=[2, 4], reduction_queue=[48, 56, 72, 80],
        tmem_mma_width=[8, 12], tmem_read_latency=[1, 3, 4], tmem_write_latency=[3, 4],
        write_tags=[32, 64], writeback_queue=[16]).items():
        for v in values[:1] if smoke else values:
            yield key, 0, {key: v}
    for panel in (12, 16):
        for words in (16, 24, 32):
            for latency in (1, 3):
                yield 'supply', 0, dict(operand_buffers=panel, shared_read_words=words,
                                        shared_read_latency=latency)
    for mode in MODES:
        for width in (1, 2, 3, 4, 5, 6):
            yield 'chain', width, dict(c_return=mode)
        for ports in ('1r1w', '1rw'):
            for width in (0, 4):
                cfg = dict(c_return=mode, tmem_ports=ports)
                yield 'idle', width, cfg
                yield 'remote', width, dict(cfg, peer_words=32, peer_partition=1)
                for start in (4, 27) if smoke else range(32):
                    yield 'phase', width, dict(cfg, peer_words=8, peer_start=start)
                for rate in (16, 32):
                    yield 'rate', width, dict(cfg, peer_words=rate)
                for start in (4, 27) if smoke else range(32):
                    yield 'depth', width, dict(cfg, reduction_queue=72, peer_words=8, peer_start=start)
                yield 'depth_idle', width, dict(cfg, reduction_queue=72)


def measure(exe, job, n):
    label, width, overrides = job
    cfg = dict(BASE, chain_length=8 if width else 1)
    cfg.update(overrides)
    if width:
        cfg['chain_interleave'] = width
    data = run(exe, (label, 16, n, cfg), keep_timings=label in ('idle', 'remote'))
    s = data['stats']
    ticks = int(s['measure_cycles'])
    metrics = {k: int(s['measure_' + k]) for k in COUNTS}
    tasks = metrics['dp_tasks']
    assert tasks + sum(metrics[k] for k in MISSES) == 8*ticks, job
    assert int(s['measure_useful_products']) == 16*tasks
    assert s['c_return'] == cfg.get('c_return', 'fifo')
    assert int(s['c_response_fifo_depth']) + int(s['c_return_slots']) == 128
    assert int(s['root_c_returns_per_bank']) == 1 and metrics['c_return_commits'] <= 8*ticks
    assert int(s['c_return_commits']) == int(s['tmem_reads'])
    assert int(s['c_return_buffered']) == (0 if s['c_return'] == 'fifo' else int(s['tmem_reads']))
    for direction in ('reads', 'writes'):
        assert metrics['tmem_' + direction] <= ticks * int(s['tmem_mma_width'])
    if not cfg.get('peer_partition'):
        counts = [metrics['tmem_' + d] + metrics['peer_' + d] for d in ('reads', 'writes')]
        assert max(counts) <= 32*ticks and (cfg.get('tmem_ports') != '1rw' or sum(counts) <= 32*ticks)
    assert sum(int(v) for k, v in s.items() if k.endswith('_control_bits') and
               k != 'estimated_private_control_bits') == int(s['estimated_private_control_bits'])
    row = dict(case=label, interleave=width, mode=s['c_return'], depth=s['root_depth'],
               ports=cfg.get('tmem_ports', '1r1w'), peer=cfg.get('peer_words', 0),
               partition=cfg.get('peer_partition', 0), start=cfg.get('peer_start', 0),
               panels=cfg.get('operand_buffers', 12)//4, ab_width=cfg.get('shared_read_words', 32),
               ab_latency=cfg.get('shared_read_latency', 1), value=overrides.get(label, ''), cycles=ticks, issue=round(48*tasks/ticks, 6),
               retire=s['measure_gflops'], p99=s['measure_p99_latency'],
               private_bytes=s['private_data_bytes'], control_bits=s['estimated_private_control_bits'],
               output_bytes=s['output_buffer_bytes'], **metrics)
    trace = [tuple(t[k] for k in ('tag', 'accepted', 'first_issue', 'compute_done', 'retired'))
             for t in data['timings']]
    return row, trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--jobs', type=int, default=12)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--out', type=Path, default=ROOT/'out/fp16_pipeline')
    opts = parser.parse_args()
    exe, out = opts.exe.resolve(), opts.out
    out.mkdir(parents=True, exist_ok=True)
    jobs = list(cases(opts.smoke))
    n = 64 if opts.smoke else 1024
    rows, idle = [], {}
    with ThreadPoolExecutor(opts.jobs) as pool:
        for row, trace in pool.map(lambda job: measure(exe, job, n), jobs):
            key = row['mode'], row['interleave'], row['ports']
            if row['case'] == 'idle':
                idle[key] = trace
            elif row['case'] == 'remote':
                assert idle[key] == trace, key
            rows.append(row)
            if len(rows) % 50 == 0:
                print(len(rows), '/', len(jobs), flush=True)
    assert rows[0]['issue'] == 384
    path = out/'results.csv'
    write_csv(path, rows)
    scripts = [Path(__file__).resolve(), ROOT/'scripts/common/measurement.py',
               ROOT/'scripts/common/experiment.py']
    meta = dict(source_sha256=fingerprint(*scripts), binary_sha256=sha(exe),
                results_sha256=sha(path), cases=len(rows), k=16, base=BASE, warmup=n//2,
                measure=n, tail=64, cross_partition_checks=len(idle))
    (out/'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(len(rows), 'verified')


if __name__ == '__main__':
    main()
