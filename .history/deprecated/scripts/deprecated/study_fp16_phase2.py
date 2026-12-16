#!/usr/bin/env python3
"""扫描 DP8 的三级配对存储、分组及调度，归档原始观测和短波形。"""
import argparse
import concurrent.futures
import csv
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

from _shared import fingerprint


def source_hash():
    digest = hashlib.sha256(fingerprint().encode())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def experiment(executable, name, args, count=128, shape=(16, 8, 64), trace=None):
    m, n, k = shape
    cmd = [executable, '--m', m, '--n', n, '--k', k, '--clock-mhz', 1500, *args]
    if trace:
        cmd += ['--requests', 6, '--vcd', trace]
    else:
        cmd += ['--warmup-requests', count//2, '--measure-requests', count]
    cmd = list(map(str, cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode:
        raise RuntimeError(f'{cmd}: {proc.stdout} {proc.stderr}')
    row = next(csv.DictReader(proc.stdout.splitlines()))

    def number(key):
        return int(row[key])

    assert number('multipliers') == 128 and number('adders') == 32
    assert row['memory_profile'] == 'shared32-v1' and number('operand_data_bytes') == 3072
    assert number('local_capacity_bytes') <= 4096 and number('contexts') == 4
    assert number('dp_tasks') == number('reservation_requests') == number('reservation_grants')
    assert number('local_occupied') == number('local_reserved') == number('local_frames') == 0
    assert number('hierarchy_pending') == number('credits_in_use') == 0
    outputs = m*n*number('requests')
    assert number('c_reads') == number('d_writes') == outputs
    if row['reduction_architecture'] == 'hierarchical':
        assert 0 < number('output_buffer_bytes') <= 4096
        assert number('partial_reads') == number('partial_writes') == outputs*((k+7)//8-1)
        assert number('binary_adds') == number('dp_tasks')
    if not trace:
        assert number('measure_useful_products') <= 128*number('measure_cycles')
    return dict(name=name, args=args, command=cmd, row=row)


def rate(run):
    return float(run['row']['measure_gflops'])


def preference(run):
    # 退休窗口跨越完成突发时会偏离峰值，排序同时参考稳态发射量。
    r = run['row']
    speed = min(rate(run), 3*int(r['measure_useful_products'])/int(r['measure_cycles']))
    blocked = sum(int(r[f'measure_l{i}_backpressure']) for i in range(4))
    return (-speed, blocked, int(r['local_capacity_bytes']),
            int(r['tile_round_robin']) + int(r['panel_round_robin']), run['name'])


def study(exe, dest, jobs):
    source = source_hash()
    binary = hashlib.sha256(exe.read_bytes()).hexdigest()
    dest.mkdir(exist_ok=True, parents=True)
    base = ['--dp', 8, '--operand-buffers', 24, '--operand-group-columns', 8]
    cases = []
    depths = [(2, 2, 2), (2, 4, 4), (2, 6, 8), (4, 4, 8), (2, 8, 6)]
    for f, (a, b, c), m, policy in itertools.product(
            (8, 12, 16), depths, (4, 8, 12, 16), ('group', 'panel', 'tile')):
        args = base + ['--reduction-architecture', 'hierarchical', '--frames-per-dp', f,
                       '--l0-fifo', a, '--l1-fifo', b, '--l2-fifo', c, '--operand-group-rows', m]
        if policy != 'group':
            args += [f'--{policy}-round-robin', 1]
        cases.append((f'f{f}_q{a}{b}{c}_m{m}_{policy}', args))
    base8 = base + ['--early-frame-release', 1, '--local-reduction-slots', 64]
    refs = [('dynamic8_m12', base8 + ['--operand-group-rows', 12]),
            ('dynamic8_m8', base8 + ['--operand-group-rows', 8]),
            ('dynamic16_m10', ['--dp', 16, '--operand-group-rows', 10, '--operand-group-columns', 8,
                               '--local-reduction-slots', 96, '--early-frame-release', 1])]
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        grid = list(pool.map(lambda pair: experiment(exe, *pair), cases + refs))
        print(f'完成 {len(grid)} 组对照，检查窗口收敛', flush=True)
        lookup = {x['name']: x for x in grid}
        candidates = {name for name, _ in refs}
        for f in (8, 12, 16):
            group = sorted((r for r in grid if r['name'].startswith(f'f{f}_')), key=preference)
            candidates.update(r['name'] for r in group[:3])
        candidates.update(f'f{f}_q{q}_m8_group' for f in (8, 12, 16) for q in ('222', '244', '268'))
        candidates.update(f'f16_q268_m{m}_group' for m in (4, 12, 16))

        def converge(name):
            history = [lookup[name]]
            streak = 0
            for count in (256, 512, 1024):
                run = experiment(exe, name, history[0]['args'], count)
                change = abs(rate(run)/rate(history[-1])-1)
                streak = streak+1 if change <= .01 else 0
                run['relative_change'] = change
                history.append(run)
            return name, history, streak >= 2

        histories = list(pool.map(converge, sorted(candidates)))
        finals = [h[-1] for name, h, ok in histories if ok and name.startswith('f')]
        best = min(finals, key=preference)
        print('分层推荐', best['name'], rate(best), flush=True)
        matched = base + ['--early-frame-release', 1, '--local-reduction-slots',
                          int(best['row']['local_slots_per_dp']), '--operand-group-rows',
                          int(best['row']['operand_group_m'])]
        controls = [*refs, ('dynamic8_matched', matched), (best['name'], best['args'])]
        shapes = [(16, 8, k) for k in (8, 16, 32, 48)] + [(3, 5, 7), (7, 3, 17)]
        tails = list(pool.map(lambda x: experiment(exe, *x[0], shape=x[1]),
                              itertools.product(controls, shapes)))
        tails.append(experiment(exe, 'dynamic8_matched', matched, 1024))
    traces = []
    for name in dict.fromkeys([best['name'], 'f8_q244_m8_group', 'dynamic8_m8']):
        prefix = dest / name
        traces.append(experiment(exe, name, lookup[name]['args'], trace=prefix))
        with gzip.GzipFile(str(prefix)+'.vcd.gz', 'wb', mtime=0) as out:
            out.write(prefix.with_suffix('.vcd').read_bytes())
    if source_hash() != source or hashlib.sha256(exe.read_bytes()).hexdigest() != binary:
        raise RuntimeError('实验期间源文件或程序发生变化')
    runs = grid + [r for _, h, _ in histories for r in h[1:]] + tails
    meta = dict(source_sha256=source, executable_sha256=binary,
                head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                grid_cases=len(cases), measured_runs=len(runs), selected=best['name'],
                converged={name: ok for name, _, ok in histories},
                traces=[r['name'] for r in traces])
    (dest/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
    with gzip.GzipFile(dest/'results.json.gz', 'wb', mtime=0) as out:
        out.write(json.dumps(dict(meta=meta, runs=runs, traces=traces)).encode())
    keys = ('dp_width m n k measure_requests measure_cycles measure_gflops batch_gflops '
            'measure_useful_products local_capacity_bytes output_buffer_bytes '
            'measure_scheduler_frame_wait measure_scheduler_panel_wait measure_scheduler_channel_wait '
            'measure_operand_root_missing measure_output_stalls measure_root_stalls '
            'measure_l0_backpressure measure_l1_backpressure measure_l2_backpressure '
            'peak_reductions peak_writebacks').split()
    with (dest/'summary.csv').open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['name', *keys])
        for r in runs:
            writer.writerow([r['name'], *(r['row'][k] for k in keys)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    options = parser.parse_args()
    study(options.executable.resolve(), options.output_dir, options.jobs)
