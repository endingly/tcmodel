"""第四阶段 B。短 K 帧准入、分组与根表容量的对照实验。"""
import argparse
import csv
import gzip
import itertools
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import fingerprint, sha, write_csv

BASE = ('--dp 8 --m 16 --n 8 --operand-buffers 24 --operand-group-columns 8 '
        '--reduction-architecture reconfigurable --final-ports 4 --clock-mhz 1500 '
        '--memory-architecture tmem --tmem-banks 32 --tmem-ports 1r1w --tmem-mapping xor '
        '--tmem-read-latency 2 --tmem-write-latency 2 --max-cycles 300000').split()
POLICIES = ('group', 'streaming', 'direct_short_k')
WORKLOADS = (1, 4, 8, 9, 16, 24, 32, 48, 64, 'ordered', 'random')
CANDIDATE = dict(short_rows=16, roots=160, writes=96)


def cases():
    for policy, rows, roots in itertools.product(POLICIES, (4, 8, 16), (88, 96, 112, 128, 144)):
        yield 'group_size', 8, 128, dict(policy=policy, rows=rows, roots=roots)
    for policy, contexts, frames in itertools.product(POLICIES, (4, 5, 6), (16, 18, 20)):
        for k in (8, 16):
            yield 'capacity', k, 128, dict(policy=policy, contexts=contexts, frames=frames,
                                            short_rows=16 if policy == 'direct_short_k' else 0)
    for entries in (8, 10, 12, 16, 20, 24):
        yield 'entries', 8, 128, dict(**CANDIDATE, entries=entries)
    for roots in (144, 148, 152, 156, 160, 168, 176, 184, 192):
        for k in (8, 16, 'ordered', 'random'):
            yield 'output_budget', k, 1024, dict(short_rows=16, roots=roots, writes=416-2*roots)
    for policy, rows in itertools.product(POLICIES, (8, 16)):
        yield 'matched_k8', 8, 1024, dict(policy=policy, rows=rows, roots=160, writes=96)
    for k in WORKLOADS:
        for policy in POLICIES:
            yield 'policy', k, 1024, dict(policy=policy)
        yield 'phase4a', k, 1024, dict(policy='group', contexts=4, frames=16, roots=88)
        yield 'adaptive_group', k, 1024, dict(short_rows=16)
        yield 'candidate', k, 1024, CANDIDATE
    for k, n in itertools.product((8, 16, 32, 48, 64, 'ordered', 'random'), (128, 256, 512)):
        yield 'window', k, n, CANDIDATE
    for k, length in itertools.product((8, 16, 32, 48, 64), (4, 8, 16)):
        yield 'chain', k, 1024, dict(**CANDIDATE, length=length)


def run(exe, case):
    label, k, n, params = case
    warm = n//2
    policy = params.get('policy', 'direct_short_k')
    length = params.get('length', 1)
    frames = params.get('frames', 20)
    fifo = 1 if frames == 20 else 4
    cmd = [exe, *BASE, '--k' if isinstance(k, int) else '--mixed-k', k,
           '--warmup-requests', warm, '--measure-requests', n, '--chain-length', length,
           '--contexts', params.get('contexts', 6), '--frames-per-dp', frames,
           '--l0-fifo', 2, '--l1-fifo', fifo, '--l2-fifo', fifo,
           '--operand-group-rows', params.get('rows', 8), '--frame-admission', policy,
           '--reduction-queue', params.get('roots', 128), '--writeback-queue', params.get('writes', 128)]
    if policy == 'direct_short_k':
        cmd += ['--short-entries', params.get('entries', 12)]
        if params.get('short_rows'):
            cmd += ['--short-group-rows', params['short_rows']]
    cmd = list(map(str, cmd))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'timings.csv'
        out = subprocess.run([*cmd, '--timings', str(path)], capture_output=True,
                             text=True, check=True, timeout=240)
        row = next(csv.DictReader(out.stdout.splitlines()))
        with path.open() as f:
            timings = [{key: int(v) for key, v in t.items()} for t in csv.DictReader(f)]
    total = warm+n+64
    assert total == len(timings) == int(row['requests'])
    assert sorted(t['tag'] for t in timings) == list(range(total))
    assert all(t['accepted'] < t['first_issue'] < t['compute_done'] < t['retired'] for t in timings)
    assert all(a['retired'] < b['retired'] for a, b in zip(timings, timings[1:]))
    window = timings[warm:warm+n]
    start, end = timings[warm-1]['retired'], window[-1]['retired']
    ticks = end-start
    flops = sum(2*t['m']*t['n']*t['k'] for t in window)
    assert ticks == int(row['measure_cycles']) and flops == int(row['measure_flops'])
    assert math.isclose(1.5*flops/ticks, float(row['measure_gflops']), rel_tol=1e-8)
    assert int(row['measure_useful_products']) <= 128*ticks
    words = total*128
    direct = 128*sum(t['k'] <= 8 for t in timings) if policy == 'direct_short_k' else 0
    for name in ('requests', 'acks', 'releases'):
        assert int(row['frame_'+name]) == words-direct
    for name in ('requests', 'grants', 'releases'):
        assert int(row['short_'+name]) == direct
    assert int(row['short_live']) == int(row['tmem_allocated_bytes']) == 0
    assert max(int(row[key]) for key in ('local_capacity_bytes', 'output_buffer_bytes')) <= 4096
    assert int(row['peak_short_per_dp']) <= int(row['short_entries_per_dp'])
    assert int(row['tmem_reads']) == int(row['tmem_writes']) == int(row['d_writes']) == words
    assert int(row['tmem_initialized_words']) == int(row['tmem_exported_words']) == words//length
    assert sum(int(row['measure_frame_'+r+'_wait']) for r in ('credit', 'port', 'ack', 'group')) == int(row['measure_scheduler_frame_wait'])
    assert int(row['measure_root_table_full']) + int(row['measure_root_credit_blocked']) == int(row['measure_root_stalls'])
    details = []
    for size in sorted({t['k'] for t in window}):
        subset = [t for t in window if t['k'] == size]
        lat = sorted(t['retired']-t['accepted'] for t in subset)
        count = len(lat)
        points = [start, *(t['retired'] for t in subset), end]
        details.append(dict(k=size, completed=count, mean=sum(lat)/count,
                            p95=lat[(95*count-1)//100], p99=lat[(99*count-1)//100], maximum=lat[-1],
                            max_gap=max(b-a for a, b in zip(points, points[1:])),
                            contribution_gflops=384*size*count/ticks))
    assert len(details) == (1 if isinstance(k, int) else 5)
    return dict(case=label, workload=k, command=cmd, stats=row, details=details,
                timings=timings if label == 'candidate' else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    exe = args.executable.resolve()
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)

    def hashes():
        return dict(sources=fingerprint(), script=sha(Path(__file__)), mma=sha(exe),
                    helpers=sha(Path(__file__).with_name('study_fp16_phase4.py')))

    meta = hashes()
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda case: run(exe, case), cases()))
    if meta != hashes():
        raise RuntimeError('实验期间源文件或程序已改变')
    meta.update(measurements=len(results))
    fields = ('frame_admission contexts frames_per_dp l0_fifo l1_fifo l2_fifo reduction_queue '
              'writeback_queue operand_group_rows_override short_group_rows short_entries_per_dp '
              'chain_length measure_requests measure_cycles measure_gflops batch_gflops '
              'measure_useful_products measure_mean_latency measure_p95_latency measure_p99_latency '
              'measure_frame_requests measure_frame_acks measure_frame_releases measure_frame_credit_wait '
              'measure_frame_port_wait measure_frame_ack_wait measure_frame_group_wait '
              'measure_scheduler_frame_wait measure_short_grants peak_short_per_dp measure_short_full '
              'measure_root_table_full measure_root_credit_blocked measure_output_stalls '
              'measure_scheduler_panel_wait measure_shared_bytes measure_tmem_conflicts '
              'measure_tmem_read_utilization measure_tmem_write_utilization measure_tmem_chain_wait '
              'local_capacity_bytes output_buffer_bytes peak_tmem_bytes').split()
    summary, details = [], []
    for i, result in enumerate(results):
        info = dict(id=i, case=result['case'], workload=result['workload'])
        summary.append(dict(**info, **{k: result['stats'][k] for k in fields}))
        details.extend(dict(**info, **d) for d in result['details'])
    write_csv(directory/'summary.csv', summary)
    write_csv(directory/'latency.csv', details)
    (directory/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
    (directory/'results.json.gz').write_bytes(gzip.compress(json.dumps(
        dict(meta=meta, runs=results)).encode(), mtime=0))
    print(meta)


if __name__ == '__main__':
    main()
