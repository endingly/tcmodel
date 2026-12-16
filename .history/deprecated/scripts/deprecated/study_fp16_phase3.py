#!/usr/bin/env python3
"""Sweep DP8 final-add routing. Keep analytical scale-out bounds separate from simulation."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import fingerprint

KS = (8, 16, 32, 48, 64)
TARGETS = dict(zip(KS, (192, 300, 380, 380, 380)))
PIPELINES = (1, 2, 4, 8, 10, 12, 16)


def source_hash():
    return hashlib.sha256(fingerprint().encode() + Path(__file__).read_bytes()).hexdigest()


def table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def bounds():
    """Each pipe computes a 16x8 tile in K ideal cycles. Shared A along N and B along M."""
    rows = []
    for p, k in itertools.product(PIPELINES, KS):
        # Rectangle of p different output tiles with minimum compulsory FP16 traffic.
        pm, pn = min(((m, p//m) for m in range(1, p+1) if p % m == 0),
                     key=lambda shape: 32*shape[0]+16*shape[1])
        for layout, ab in [('independent_8x8', 64*p), ('independent_16x8', 48*p),
                           ('ideal_broadcast', 32*pm+16*pn)]:
            for chain in (1, 4, 16):
                # One full read and write at chain endpoints. Interior values reside locally.
                cd = 1024*p/k
                traffic = ab + cd/chain
                ideal = 384*p
                rows.append(dict(pipelines=p, k=k, layout=layout, chain=chain,
                                 tiles_m=pm, tiles_n=pn, arithmetic_gflops=ideal,
                                 ab_bytes_per_cycle=ab, ab_reuse_vs_8x8=64*p/ab,
                                 cd_bytes_per_cycle=cd, external_bytes_per_cycle=traffic,
                                 cd_read_words=math.ceil(128*p/k), cd_write_words=math.ceil(128*p/k),
                                 accumulator_bytes_per_tile_wave=512*p,
                                 shared128_gflops=min(ideal, ideal*128/traffic),
                                 split_cd_gflops=min(ideal, ideal*128/ab),
                                 required_utilization_for_3072=8/p))
    return rows


def run(exe, case):
    k, ports, slots, banks, count = case
    mixed = isinstance(k, str)
    args = ['--dp', 8, '--m', 16, '--n', 8, '--operand-buffers', 24,
            '--operand-group-rows', 8, '--operand-group-columns', 8,
            '--frames-per-dp', 16, '--l0-fifo', 2, '--l1-fifo', 4, '--l2-fifo', 4,
            '--reduction-queue', slots, '--shared-banks', banks,
            '--shared-read-words', banks, '--shared-write-words', banks,
            '--clock-mhz', 1500, '--warmup-requests', count//2, '--measure-requests', count]
    args += ['--mixed-k' if mixed else '--k', k]
    if ports:
        args += ['--reduction-architecture', 'reconfigurable', '--final-ports', ports]
    else:
        args += ['--reduction-architecture', 'hierarchical']
    command = [str(exe), *map(str, args)]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'times.csv'
        result = subprocess.run(command+['--timings', str(path)], capture_output=True,
                                text=True, timeout=180)
        if result.returncode:
            raise RuntimeError(f'{command}: {result.stdout} {result.stderr}')
        row = next(csv.DictReader(result.stdout.splitlines()))
        with path.open() as stream:
            times = [{key: int(x) for key, x in r.items()} for r in csv.DictReader(stream)]
    first, end = count//2, count//2+count
    sample = times[first:end]
    cycles = times[end-1]['retired']-times[first-1]['retired']
    flops = sum(2*t['m']*t['n']*t['k'] for t in sample)
    assert int(row['measure_cycles']) == cycles and int(row['measure_flops']) == flops
    assert math.isclose(float(row['measure_gflops']), 1.5*flops/cycles, rel_tol=1e-8)
    assert int(row['measure_useful_products']) <= 128*cycles
    assert int(row['multipliers']) == 128 and int(row['adders']) == 32
    assert int(row['local_capacity_bytes']) == 3712 and int(row['output_buffer_bytes']) <= 4096
    assert int(row['shared_capacity_bytes']) == 65536 and int(row['operand_data_bytes']) == 3072
    assert int(row['shared_banks']) == banks and int(row['shared_separate']) == 0
    assert int(row['measure_shared_bytes']) <= 4*banks*cycles
    assert all(int(row[key]) == 0 for key in
               ('local_frames', 'local_occupied', 'local_reserved', 'hierarchy_pending'))
    assert all(int(row[key]) == len(times)*128 for key in
               ('c_reads', 'd_writes', 'final_issues', 'd_selected', 'roots_accepted'))
    assert int(row['dp_tasks']) == int(row['binary_adds'])
    assert int(row['reservation_requests']) == int(row['reservation_grants']) == int(row['dp_tasks'])
    by_k = {}
    for length in KS if mixed else [k]:
        latency = [t['retired']-t['accepted'] for t in sample if t['k'] == length]
        by_k[length] = dict(retired=len(latency), mean_latency=sum(latency)/len(latency),
                            max_latency=max(latency), contribution=384*length*len(latency)/cycles)
    return dict(case=case, command=command, row=row, by_k=by_k, timings=times if mixed else None)


def study(exe, dest, jobs):
    dest.mkdir(exist_ok=True, parents=True)
    source = source_hash()
    binary = hashlib.sha256(exe.read_bytes()).hexdigest()
    # Width 0 identifies the fixed hierarchical control, width 1 isolates direct K<=8 bypass.
    workloads = (*KS, 'ordered', 'random')
    grid = list(itertools.product((8, 16), (1, 2, 3, 4), (64, 72, 80, 88, 96), [32], [128]))
    with ThreadPoolExecutor(jobs) as pool:
        def invoke(case):
            return run(exe, case)
        runs = list(pool.map(invoke, grid))
        def score(pair):
            p, q = pair
            points = [x for x in runs if x['case'][1:3] == pair]
            minimum = min(float(x['row']['measure_gflops'])/TARGETS[x['case'][0]] for x in points)
            return minimum, -p, -q
        width, slots = max({x['case'][1:3] for x in runs}, key=score)
        print(f'Initial scan: {width} final ports, {slots} roots', flush=True)
        # Retest both fixed controls, selected design, and wider-memory sensitivity.
        todo = [(k, p, q, b, n) for k in workloads
                for p, q, b in [(0, 64, 32), (0, slots, 32), (width, slots, 32),
                                (width, slots, 64), (width, slots, 96)]
                for n in (128, 256, 512, 1024)]
        todo += [(k, p, slots, 32, 1024) for k in (8, 16) for p in range(1, 5)]
        runs.extend(pool.map(invoke, dict.fromkeys(c for c in todo if c not in grid)))
    assert source_hash() == source and hashlib.sha256(exe.read_bytes()).hexdigest() == binary
    fields = ('measure_cycles measure_flops measure_gflops batch_gflops measure_useful_products '
              'measure_shared_bytes measure_bank_conflicts measure_c_reads measure_d_writes '
              'measure_scheduler_frame_wait measure_output_stalls measure_root_stalls '
              'measure_root_wait_c measure_d_write_stalls measure_borrowed_l1 measure_borrowed_l2 '
              'peak_reductions peak_writebacks local_capacity_bytes output_buffer_bytes').split()
    summary, mixed, history = [], [], {}
    for x in runs:
        k, p, q, b, n = x['case']
        r = x['row']
        head = dict(workload=k, ports=p, root_entries=q, banks=b, measure=n)
        item = dict(head, **{field: r[field] for field in fields})
        for i in range(4):
            item[f'level{i}_utilization'] = (int(r[f'measure_l{i}_issued']) /
                                            (int(r[f'l{i}_adders'])*int(r['measure_cycles'])))
        summary.append(item)
        if isinstance(k, str):
            mixed.extend(dict(head, k=length, **details) for length, details in x['by_k'].items())
        if (p, q, b) == (width, slots, 32):
            history.setdefault(k, {})[n] = float(r['measure_gflops'])
    def stable(h):
        return all(abs(h[n]/h[n//2]-1) <= .01 for n in (512, 1024))
    meta = dict(source_sha256=source, executable_sha256=binary, runs=len(runs),
                ports=width, roots=slots, targets=TARGETS,
                achieved={k: h[1024] for k, h in history.items()},
                converged={k: stable(h) for k, h in history.items()},
                target_met={k: history[k][1024]>=TARGETS[k] and stable(history[k]) for k in KS})
    table(dest/'summary.csv', summary)
    table(dest/'mixed.csv', mixed)
    table(dest/'bounds.csv', bounds())
    (dest/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
    with gzip.GzipFile(dest/'results.json.gz', 'wb', mtime=0) as out:
        out.write(json.dumps(dict(meta=meta, runs=runs)).encode())
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    options = parser.parse_args()
    study(options.executable.resolve(), options.output_dir, options.jobs)
