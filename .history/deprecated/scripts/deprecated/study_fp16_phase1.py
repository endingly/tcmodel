#!/usr/bin/env python3
"""固定算术和存储资源，扫描单流水分组并复测退休窗口收敛性。"""
import argparse
import concurrent.futures
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import subprocess

from _shared import ROOT, fingerprint


def trace_events(path):
    """流式提取时钟沿后的调度观察量和 DP 握手，不展开全部 VCD 信号。"""
    scopes, names, state, rows = [], {}, {}, []
    root = 'SystemC.profile16.mma.'
    previous = cycle = 0

    def sample():
        nonlocal previous, cycle
        clock = state.get(root+'clk', 0)
        if clock and not previous and not state.get(root+'reset', 0):
            row = {'cycle': cycle}
            cycle += 1
            for key in ('dispatch', 'frame_wait', 'panel_wait', 'channel_wait'):
                row[key] = state.get(root+'scheduler.'+key, 0)
            assert sum(row[k] for k in ('dispatch', 'frame_wait', 'panel_wait', 'channel_wait')) <= 1
            row['writer_occupancy'] = state.get(root+'writer.occupancy', 0)
            row['blocked_dp_outputs'] = sum(
                state.get(root+f'dp_array.lane{i}.out_valid', 0) and
                not state.get(root+f'dp_array.lane{i}.out_ready', 0) for i in range(8))
            rows.append(row)
        previous = clock

    for line in path.open():
        line = line.strip()
        if line.startswith('$scope'):
            scopes.append(line.split()[2])
        elif line.startswith('$upscope'):
            scopes.pop()
        elif line.startswith('$var'):
            parts = line.split()
            name = '.'.join([*scopes, parts[4]])
            if (name in (root+'clk', root+'reset', root+'writer.occupancy') or
                    name.startswith(root+'scheduler.') or
                    (name.startswith(root+'dp_array.') and name.endswith(('.out_valid', '.out_ready')))):
                names[parts[3]] = name
        elif line.startswith('#'):
            sample()
        elif line and line[0] in '01' and line[1:] in names:
            state[names[line[1:]]] = int(line[0])
        elif line.startswith('b'):
            value, symbol = line[1:].split()
            if symbol in names and all(c in '01' for c in value):
                state[names[symbol]] = int(value, 2)
    sample()
    return rows


def main():
    """输出完整参数、原始统计、收敛记录及两条容量线的选择结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    options = parser.parse_args()
    if options.jobs < 1:
        parser.error('--jobs 必须为正数')
    executable = str(options.executable.resolve())
    options.output_dir.mkdir(parents=True, exist_ok=True)
    source_hash = fingerprint()
    runs = []

    def invoke(name, extra, measure=128, shape=(16, 8, 64), trace=False):
        args = [executable, '--dp', '16', '--m', str(shape[0]), '--n', str(shape[1]),
                '--k', str(shape[2]), '--clock-mhz', '1500', '--warmup-requests',
                str(measure//2), '--measure-requests', str(measure), *extra]
        if trace:
            # 短波形只作定位，不能替代收敛后的性能测量。
            args = [executable, '--dp', '16', '--m', '16', '--n', '8', '--k', '64',
                    '--requests', '8', '--vcd', str(options.output_dir/name), *extra]
        result = subprocess.run(args, capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError(f'{name}: {result.stderr}')
        row = next(csv.DictReader(io.StringIO(result.stdout)))
        # 每次执行均由 C++ 检查数值，这里独立检查固定预算和排空。
        assert int(row['multipliers']) == 128 and int(row['adders']) == 32
        assert int(row['shared_capacity_bytes']) == 65536
        assert int(row['shared_banks']) == int(row['shared_read_words_per_cycle']) == 32
        assert row['shared_separate'] == '0' and int(row['operand_data_bytes']) == 3072
        assert int(row['local_capacity_bytes']) <= 4096
        assert int(row['local_occupied']) == int(row['local_reserved']) == int(row['credits_in_use']) == 0
        assert int(row['reservation_requests']) == int(row['reservation_grants']) == int(row['dp_tasks'])
        return {'name': name, 'extra': extra, 'command': args, 'row': row}

    cases = []
    for slots in (64, 96, 128):
        cases.append((f'auto_s{slots}', ['--local-reduction-slots', str(slots)]))
        for m, n, policy, balance, release in itertools.product(range(2, 17, 2), (4, 8),
                                                      ('group', 'panel', 'tile'), (0, 1), (0, 1)):
            extra = ['--local-reduction-slots', str(slots), '--operand-group-rows', str(m),
                     '--operand-group-columns', str(n), '--balanced-writeback', str(balance),
                     '--early-frame-release', str(release)]
            if policy != 'group':
                extra += [f'--{policy}-round-robin', '1']
            cases.append((f's{slots}_g{m}x{n}_{policy}_b{balance}_e{release}', extra))
    with concurrent.futures.ThreadPoolExecutor(max_workers=options.jobs) as pool:
        runs = list(pool.map(lambda c: invoke(*c), cases))
    grid = list(runs)
    print(f'完成 {len(grid)} 项固定预算扫描，开始候选收敛检查', flush=True)

    def converge(run):
        previous = float(run['row']['measure_gflops'])
        streak = 0
        history = [run]
        for count in (256, 512, 1024, 2048):
            current = invoke(run['name'], run['extra'], count)
            rate = float(current['row']['measure_gflops'])
            change = abs(rate/previous-1)
            current['relative_change'] = change
            streak = streak+1 if change <= .01 else 0
            history.append(current)
            previous = rate
            if streak >= 2:
                break
        final = dict(history[-1])
        final['converged'] = streak >= 2
        final['history'] = history
        return final

    finalists = []
    for slots in (64, 96, 128):
        candidates = [r for r in grid if int(r['row']['local_slots_per_dp']) == slots]
        candidates.sort(key=lambda r: float(r['row']['measure_gflops']), reverse=True)
        finalists.extend(candidates[:3])
        baseline = next(r for r in candidates if r['name'] == f'auto_s{slots}')
        if baseline not in finalists:
            finalists.append(baseline)
    with concurrent.futures.ThreadPoolExecutor(max_workers=options.jobs) as pool:
        finals = list(pool.map(converge, finalists))
    selected = {}
    for budget in (2048, 4096):
        candidates = [r for r in finals if r['converged'] and
                      int(r['row']['local_capacity_bytes']) <= budget]
        if not candidates:
            selected[str(budget)] = None
            continue
        best = max(float(r['row']['measure_gflops']) for r in candidates)
        close = [r for r in candidates if float(r['row']['measure_gflops']) >= .99*best]
        selected[str(budget)] = min(close, key=lambda r: (
            int(r['row']['local_capacity_bytes']),
            sum(int(r['row'][k]) for k in ('balanced_writeback', 'panel_round_robin',
                                         'tile_round_robin', 'early_frame_release')),
            -float(r['row']['measure_gflops'])))
    for final in finals:
        runs.extend(final['history'][1:])
    for budget, chosen in selected.items():
        if chosen is None:
            continue
        print(f"{budget} B: {chosen['name']}: {chosen['row']['measure_gflops']} GFLOPs", flush=True)
        for shape in ((16, 8, 16), (16, 8, 32), (3, 5, 7), (7, 3, 17)):
            runs.append(invoke(chosen['name']+f'_shape{shape}', chosen['extra'], 128, shape))
        runs.append(invoke(f'trace_{budget}', chosen['extra'], trace=True))
        events = trace_events(options.output_dir/f'trace_{budget}.vcd')
        with (options.output_dir/f'trace_{budget}_events.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(events[0]))
            writer.writeheader()
            writer.writerows(events)
    if fingerprint() != source_hash:
        raise RuntimeError('实验期间源码发生变化，请重新构建后复测')
    provenance = {
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'source_sha256': source_hash,
        'executable_sha256': hashlib.sha256(Path(executable).read_bytes()).hexdigest(),
        'method': '退休边界差，固定 1.5 GHz；窗口翻倍，连续两次差异不超过 1%；最多 2048 次测量退休',
        'target_gflops': 350,
        'runs': runs, 'finalists': finals, 'selected': selected,
    }
    (options.output_dir/'results.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False)+'\n')
    fields = ['name', 'measure_requests', 'measure_gflops', 'batch_gflops',
              'local_capacity_bytes', 'operand_group_m', 'operand_group_n', 'panel_round_robin',
              'tile_round_robin', 'balanced_writeback', 'early_frame_release', 'measure_scheduler_frame_wait',
              'measure_scheduler_panel_wait', 'measure_scheduler_channel_wait',
              'measure_operand_root_missing', 'measure_output_stalls',
              'local_frame_metadata_entries', 'dependency_metadata_entries']
    with (options.output_dir/'summary.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow({key: run['name'] if key == 'name' else run['row'].get(key, '')
                             for key in fields})


if __name__ == '__main__':
    main()
