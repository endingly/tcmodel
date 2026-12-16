"""M16N8 驻留吞吐测量、逐请求时序和资源守恒检查。"""
import csv
import math
from pathlib import Path
import subprocess
import tempfile

MIXED = ('ordered', 'random', 'all-ordered', 'all-random', 'tail-ordered', 'tail-random')
STANDARD = (*range(8, 65, 8), 9, 17, 57, *MIXED)
RANDOM = ('random', 'all-random', 'tail-random')
SEEDS = (2026, 1, 42, 1729, 65537)


def run(exe, case, *, keep_timings=False):
    label, k, n, cfg = case
    warm = n // 2
    args = dict(cfg, warmup_requests=warm, measure_requests=n)
    args['k' if isinstance(k, int) else 'mixed_k'] = k
    cmd = [str(exe)]
    for key, value in args.items():
        cmd.extend(['--' + key.replace('_', '-'), str(value)])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'timings.csv'
        out = subprocess.run([*cmd, '--timings', str(path)], capture_output=True, text=True, timeout=360)
        if out.returncode:
            raise RuntimeError((case, out.stderr, out.stdout[-300:]))
        reader = csv.DictReader(out.stdout.splitlines())
        assert len(reader.fieldnames) == len(set(reader.fieldnames))
        row = next(reader)
        with path.open() as f:
            times = [{key: int(v) for key, v in t.items()} for t in csv.DictReader(f)]
    total = warm + n + 64
    assert len(times) == total == int(row['requests'])
    assert sorted(t['tag'] for t in times) == list(range(total))
    assert all(t['accepted'] < t['first_issue'] < t['compute_done'] < t['retired'] for t in times)
    assert all(a['retired'] < b['retired'] for a, b in zip(times, times[1:]))
    window = times[warm:warm + n]
    start, end = times[warm - 1]['retired'], window[-1]['retired']
    ticks = end - start
    flops = sum(256 * t['k'] for t in window)
    assert int(row['measure_cycles']) == ticks and int(row['measure_flops']) == flops
    assert math.isclose(float(row['measure_gflops']), 1.5 * flops / ticks, rel_tol=1e-8)
    assert int(row['measure_useful_products']) <= 128 * ticks
    words = 128 * total
    direct = 128 * sum(t['k'] <= 8 for t in times)
    for name in ('frame_requests', 'frame_acks', 'frame_releases'):
        assert int(row[name]) == words - direct
    for name in ('short_requests', 'short_grants', 'short_releases'):
        assert int(row[name]) == direct
    assert int(row['short_live']) == int(row['tmem_allocated_bytes']) == 0
    hits = int(row['d_forward_hits']) if cfg.get('chain_policy') == 'tile-forward' else 0
    assert int(row['tmem_reads']) + hits == int(row['tmem_writes']) == int(row['d_writes']) == words
    assert int(row['tmem_initialized_words']) == int(row['tmem_exported_words']) == words // cfg['chain_length']
    if row['write_mode'] == 'tagged':
        assert int(row['tag_grants']) == int(row['tag_acks']) == words
        assert int(row['peak_write_tags']) <= int(row['write_tags'])
    for level in range(3):
        assert int(row[f'l{level}_peak_cells_per_dp']) <= int(row[f'l{level}_slots'])
    assert max(int(row[s]) for s in ('local_capacity_bytes', 'output_buffer_bytes')) <= 4096
    details = []
    for size in sorted({t['k'] for t in window}):
        subset = [t for t in window if t['k'] == size]
        lat = sorted(t['retired'] - t['accepted'] for t in subset)
        count = len(lat)
        points = [start, *(t['retired'] for t in subset), end]
        details.append(dict(k=size, completed=count, mean=sum(lat)/count,
                            p95=lat[(95*count-1)//100], p99=lat[(99*count-1)//100], maximum=lat[-1],
                            max_gap=max(b-a for a, b in zip(points, points[1:])),
                            contribution_gflops=384*size*count/ticks))
    assert len(details) == (1 if isinstance(k, int) else 8 if k.startswith('all-') else 5)
    return dict(case=label, workload=k, command=cmd, stats=row, details=details,
                timings=times if keep_timings or (label == 'candidate' and isinstance(k, str)) else [])


def measure(exe, case):
    result = run(exe, case)
    s = result['stats']
    ticks = int(s['measure_cycles'])
    tasks = int(s['measure_dp_tasks'])
    products = int(s['measure_useful_products'])
    assert products <= 8 * tasks <= 128 * ticks
    assert int(s['peak_operands']) <= int(s['operand_buffers'])
    assert int(s['peak_reservation_window']) <= int(s['reservation_window'])
    assert int(s['a_read_words']) + int(s['b_read_words']) == int(s['shared_read_words'])
    assert sum(int(v) for k, v in s.items() if k.endswith('_control_bits')
               and k != 'estimated_private_control_bits') == int(s['estimated_private_control_bits'])
    if s['broadcast_metadata'] == 'ordered':
        assert int(s['broadcast_metadata_bits_per_flit']) == 16
    else:
        assert int(s['broadcast_order_wait']) == 0
    k = result['workload']
    if isinstance(k, int) and s['operand_layout'] == 'k-slice':
        # 固定 M16N8。每个 A 半字只读一次，B 按 M 方向的组数读 1 或 2 次。
        groups = 1 if k <= 8 or s['operand_group_rows_override'] == '16' else 2
        assert int(s['a_read_words']) == int(s['requests']) * 8 * k
        assert int(s['b_read_words']) == int(s['requests']) * 4 * k * groups
    # 窗口退休的请求集合和发射集合可能不同，分开报告两者的有效利用率。
    details = result['details']
    result['derived'] = dict(
        issue_gflops=3 * products / ticks, window_dp_utilization=tasks / (16 * ticks),
        window_lane_fill=products / (8 * tasks),
        retired_k_ceiling=384 * sum(d['completed'] * d['k'] for d in details) /
        sum(d['completed'] * ((d['k'] + 7) // 8) * 8 for d in details),
        mean_ab_bytes=int(s['shared_read_bytes']) / int(s['requests']))
    return result
