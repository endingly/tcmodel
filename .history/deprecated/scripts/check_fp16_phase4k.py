"""复核阶段 K 的历史回归、工作量守恒、性能门槛及短波形。"""
import argparse
import csv
import gzip
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import mean

from study_fp16_phase4k import (COUNTERS, E, F, OLD_MMA, OPTIONS, RANDOM, SEEDS, cases, hashes,
                                sha, write_csv)

PREVIOUS = Path(__file__).resolve().parents[1]/'docs/experiments/fp16_phase4j'


def history(runs):
    """同配置逐字段比较。阶段 J 的固定 K 与累加链仅保留汇总统计。"""
    names = {'I5': 'A', 'ref325': 'B'}
    current = {(r['option'], r['case'], r['workload'], r['stats']['mixed_seed']): r
               for r in runs if r['case'] in ('full_k', 'chain', 'candidate', 'windows')}
    matches = n_times = 0
    for file in ('results', 'windows'):
        prev = json.loads(gzip.decompress((PREVIOUS/(file+'.json.gz')).read_bytes()))
        assert prev['meta']['mma'] == OLD_MMA
        for r in prev['runs']:
            if r['option'] not in names or r['case'] == 'unprofiled':
                continue
            label = 'windows' if file == 'windows' else r['case']
            key = (names[r['option']], label, r['workload'], r['stats']['mixed_seed'])
            now = current[key]
            for field, value in r['stats'].items():
                assert value == now['stats'][field], (key, field, value, now['stats'][field])
            assert now['timings'] == r['timings'], key
            assert r['details'] == now['details'] and r['derived'] == now['derived'], key
            matches += 1
            n_times += len(r['timings'])
    assert matches == 69 + 2*(29+3)
    return matches, n_times


def validate(r, task):
    name, label, k, n, cfg = task
    s = r['stats']

    def count(field):
        return int(s[field])

    assert (r['option'], r['case'], r['workload']) == (name, label, k)
    assert count('measure_requests') == n and count('requests') == n+n//2+64
    assert count('mixed_seed') == cfg.get('mixed_seed', 2026)
    assert count('chain_length') == cfg['chain_length']
    outputs = 128*count('requests')
    dp = count('dp_tasks')
    assert count('roots_accepted') == count('final_issues') == count('d_selected') == outputs
    assert count('hierarchy_pending') == count('short_live') == count('tmem_allocated_bytes') == 0
    assert count('partial_reads') == count('partial_writes') == dp-outputs
    assert max(count('local_capacity_bytes'), count('output_buffer_bytes')) <= 4096
    assert count('packed_private_data_bits') <= count('private_data_bytes')*8
    if isinstance(k, int):
        assert count('useful_products') == outputs*k and dp == outputs*((k+7)//8)
    else:
        if r['timings']:
            assert 128*sum((t['k']+7)//8 for t in r['timings']) == dp
    if name not in ('E', 'F'):
        assert count('binary_adds') == dp and not any(count(c) for c in COUNTERS)
        return
    assert count('csa_updates') == dp and count('csa_merges') == dp - outputs
    assert count('cpa_issued') == count('binary_adds') == outputs
    assert count('csa_forwarded') <= count('csa_merges')
    assert cfg['feedback_forward'] or not count('csa_forwarded')
    assert not count('borrowed_l1') and not count('borrowed_l2')
    assert all(not count(f'l{i}_slots') for i in range(3))
    assert count('feedback_forward') == cfg['feedback_forward']
    assert count('feedback_latency') == cfg['feedback_latency']
    assert count('final_cpa_lanes') == 4*cfg['final_ports'] == count('adders')
    assert count('final_cpa_bits') == 87 and count('partial_bits') == 36
    assert count('state_slots') == cfg.get('state_slots', 8)
    assert count('frames_per_dp') == cfg['frames_per_dp']
    assert count('local_capacity_bytes') == 16*(count('state_slots')+2)*23
    assert count('measure_cpa_issued') <= count('measure_cycles')*count('final_cpa_lanes')
    assert count('measure_csa_updates') <= count('measure_cycles')*16


def acceptance(runs):
    """性能不合格时保留反例。固定 K 用发射工作量，随机流用五种子平均退休率。"""
    rows, reference = [], {}
    for name in OPTIONS:
        subset = [r for r in runs if r['option'] == name]
        for case in ('full_k', 'candidate', 'chain'):
            fixed = [r for r in subset if r['case'] == case and isinstance(r['workload'], int)]
            misses = [r['workload'] for r in fixed if r['derived']['window_dp_utilization'] != 1]
            rows.append(dict(option=name, case=case, samples=len(fixed), non_full_k='|'.join(map(str, misses)),
                             min_issue_utilization=min(r['derived']['window_dp_utilization'] for r in fixed),
                             aligned_full=all(k % 8 for k in misses)))
        for k in RANDOM:
            batch = [r for r in subset if r['case'] == 'candidate' and r['workload'] == k]
            assert sorted(int(r['stats']['mixed_seed']) for r in batch) == sorted(SEEDS)
            rates = [float(r['stats']['measure_gflops']) for r in batch]
            tail = [int(r['stats']['measure_p99_latency']) for r in batch]
            if name == 'A':
                reference[k] = mean(rates)
            rows.append(dict(option=name, case=k, samples=len(batch), retire=mean(rates),
                             issue=mean(r['derived']['issue_gflops'] for r in batch),
                             mean_p99=mean(tail), worst_p99=max(tail),
                             retire_change_pct=(mean(rates)/reference[k]-1)*100,
                             within_1pct=mean(rates) >= 0.99*reference[k]))
    return rows


def cycles(path, deferred):
    """按上升沿后的稳定值采样。DP 握手取沿前值，累计计数器取沿后值。"""
    prefix = 'SystemC.profile8.mma.'
    bits = ('in_valid', 'in_ready', 'out_valid', 'out_ready')
    signals = {'clk', 'reset'}
    signals.update(f'dp_array.lane{i}.{b}' for i in range(16) for b in bits)
    if deferred:
        signals.update('hierarchy.'+c for c in COUNTERS)
    names, scopes, state = {}, [], {}
    edge, previous = 0, {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line.startswith('$scope'):
                scopes.append(line.split()[2])
            elif line.startswith('$upscope'):
                scopes.pop()
            elif line.startswith('$var'):
                words = line.split()
                name = '.'.join([*scopes, words[4]]).removeprefix(prefix)
                if name in signals:
                    names[words[3]] = name
            elif line.startswith('#'):
                clk = state.get('clk', 0)
                if clk and not edge and not state['reset']:
                    row = {}
                    for port in ('in', 'out'):
                        mask = 0
                        for i in range(16):
                            src = f'dp_array.lane{i}.{port}_'
                            if previous[src+'valid'] and previous[src+'ready']:
                                mask |= 1 << i
                        row[port+'_mask'] = mask
                    if deferred:
                        row.update({c: state['hierarchy.'+c] for c in COUNTERS})
                    yield row
                edge = clk
                previous = state.copy()
            elif line and line[0] in '01' and line[1:] in names:
                state[names[line[1:]]] = int(line[0])
            elif line.startswith('b'):
                value, symbol = line[1:].split()
                if symbol in names:
                    state[names[symbol]] = int(value, 2)
    assert set(names.values()) == signals


def trace(exe, out):
    meta, rows = [], []
    configs = [('C', OPTIONS['C']), ('D', OPTIONS['D']), ('F_slots4', dict(F, state_slots=4)),
               ('F_slots4_latency5', dict(F, state_slots=4, feedback_latency=5))]
    for name, cfg in [('E', E), ('F', F)]:
        configs.extend([(name, cfg), (name+'_ports4', dict(cfg, final_ports=1)),
                        (name+'_latency5', dict(cfg, feedback_latency=5)),
                        (name+'_latency5f', dict(cfg, feedback_latency=5, feedback_forward=1))])
    with tempfile.TemporaryDirectory() as tmp:
        for name, cfg in configs:
            # 五档顺序重复，覆盖短 K、反馈相依及最终化宽度不足。
            cmd = [str(exe), *(a for k, v in cfg.items() for a in ('--'+k.replace('_', '-'), str(v))),
                   '--requests', '20', '--mixed-k', 'ordered']
            path = Path(tmp)/name
            res = subprocess.run([*cmd, '--vcd', str(path)], capture_output=True,
                                 text=True, check=True, timeout=120)
            s = next(csv.DictReader(res.stdout.splitlines()))
            deferred = name.startswith(('E', 'F'))
            data = list(cycles(path.with_suffix('.vcd'), deferred))
            for field in ('in_mask', 'out_mask'):
                assert sum(t[field].bit_count() for t in data) == int(s['dp_tasks']), (name, field)
            if deferred:
                for c in COUNTERS:
                    assert data[-1][c] == int(s[c]), (name, c)
                    assert all(x[c] <= y[c] for x, y in zip(data, data[1:]))
                for x, y in zip(data, data[1:]):
                    assert y['cpa_issued']-x['cpa_issued'] <= 4*cfg['final_ports']
                    assert y['csa_updates']-x['csa_updates'] <= 16
            rows.extend(dict(option=name, cycle=i, **r) for i, r in enumerate(data))
            meta.append(dict(option=name, command=cmd, stats=s, cycles=len(data)))
    write_csv(out/'trace.csv', rows)
    (out/'trace.json').write_text(json.dumps(meta, indent=2)+'\n')
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--build-dir', type=Path, help='默认使用归档中的程序路径')
    args = parser.parse_args()
    out = args.directory
    data = json.loads(gzip.decompress((out/'results.json.gz').read_bytes()))
    runs, meta = data['runs'], data['meta']
    exe = (args.build_dir.resolve()/'model/cmodel/mma_study' if args.build_dir
           else Path(runs[0]['command'][0]))
    assert meta == json.loads((out/'provenance.json').read_text())
    assert meta == dict(hashes(exe), measurements=len(runs))
    for i, (r, task) in enumerate(zip(runs, cases(), strict=True)):
        try:
            validate(r, task)
        except AssertionError as exc:
            raise RuntimeError((i, task)) from exc
    matches, times = history(runs)
    rows = acceptance(runs)
    write_csv(out/'acceptance.csv', rows)
    samples = trace(exe, out)
    report = dict(checker=sha(Path(__file__)), archive=sha(out/'results.json.gz'),
                  historical_runs=matches, historical_timings=times, trace_samples=samples,
                  default_runs=len(data['defaults']))
    (out/'checks.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
