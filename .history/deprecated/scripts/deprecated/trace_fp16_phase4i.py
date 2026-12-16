"""对照相邻 DP0/DP1 的 VCD 队首、入口与出口，逐拍检查连续竞争的授权。"""
import argparse
import csv
import gzip
import json
import subprocess
import tempfile
from pathlib import Path

from _shared import fingerprint, sha, write_csv
from study_fp16_phase4i import OPTIONS


def samples(vcd):
    base = 'SystemC.profile8.mma.'
    pair = base+'hierarchy.pair0.'
    signals = {base+'clk': 'clk', base+'reset': 'reset'}
    for name in ('contenders', 'grant', 'entry_busy', 'output_depth'):
        signals[pair+name] = name
    for i in (0, 1):
        for name in ('k', 'left', 'depth'):
            signals[f'{pair}dp{i}.{name}'] = name+str(i)
    symbols, scopes, state = {}, [], {}
    prev = 0
    with vcd.open() as f:
        for line in f:
            line = line.strip()
            if line.startswith('$scope'):
                scopes.append(line.split()[2])
            elif line.startswith('$upscope'):
                scopes.pop()
            elif line.startswith('$var'):
                parts = line.split()
                path = '.'.join([*scopes,parts[4]])
                if path in signals:
                    symbols[parts[3]] = signals[path]
            elif line.startswith('#'):
                clk = state.get('clk', 0)
                if clk and not prev and not state['reset']:
                    yield {k:state[k] for k in signals.values() if k not in ('clk','reset')}
                prev = clk
            elif line and line[0] in '01' and line[1:] in symbols:
                state[symbols[line[1:]]] = int(line[0])
            elif line.startswith('b'):
                v, s = line[1:].split()
                if s in symbols:
                    state[symbols[s]] = int(v, 2)
    assert len(symbols) == len(signals)


def check(trace, cfg):
    cursor = streak = conflicts = after_block = cross_k = blocked = 0
    previous_block = False
    for r in trace:
        mask, winner = r['contenders'], r['grant']
        assert r['output_depth'] <= 2+cfg['l0_output_extra']
        assert winner in (0, 1, 2) and winner & mask == winner
        assert bool(winner) == bool(mask and not r['entry_busy'])
        if mask == 3 and winner:
            conflicts += 1
            after_block += previous_block
            cross_k += r['k0'] != r['k1']
        previous_block = bool(mask in (1, 2) and r['entry_busy'])
        blocked += previous_block
        if not winner:
            continue
        limit, policy = cfg['l0_burst'], cfg['l0_priority']
        side = winner-1
        if mask == 3:
            expected = cursor
            if policy:
                field = 'left' if policy == 1 else 'depth'
                a, b = r[field+str(cursor)], r[field+str(1-cursor)]
                if streak == limit or (b > a if policy == 3 else b < a):
                    expected = 1-cursor
            assert side == expected
        streak = (streak if cursor == side else 0) + 1
        cursor = side
        if policy and mask != 3:
            streak = 0
        assert streak <= limit
        if not policy and streak == limit:
            cursor, streak = 1-cursor, 0
    return dict(conflicts=conflicts, cross_k=cross_k, single_blocked=blocked,
                conflict_after_single_block=after_block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    exe = args.build_dir.resolve()/'model/cmodel/mma_study'
    meta = dict(sources=fingerprint(), mma=sha(exe), script=sha(Path(__file__)),
                helper=sha(Path(__file__).with_name('study_fp16_phase4i.py')))
    stats, rows, commands = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'trace'
        for key in ('H','left','shallow','deep','H_q4','H_q6','dual','dual541','dual541_q4',
                    'dual541_q6','left541_q4'):
            cfg = OPTIONS[key]
            for mixed in ('random','all-random','tail-random'):
                cmd = [str(exe), *(x for k,v in cfg.items() for x in
                                   ('--'+k.replace('_','-'),str(v))), '--requests','64',
                       '--mixed-k',mixed, '--mixed-seed','2026']
                out = subprocess.run([*cmd,'--vcd',str(path)], capture_output=True, text=True,
                                     check=True, timeout=120)
                s = next(csv.DictReader(out.stdout.splitlines()))
                trace = list(samples(path.with_suffix('.vcd')))
                info = dict(option=key, workload=mixed)
                report = check(trace, cfg)
                assert report['conflicts'] <= int(s['l0_contention'])
                assert int(s['hierarchy_pending']) == 0 and len(trace) > 500
                stats.append(dict(**info, cycles=len(trace), **report))
                rows.extend(dict(**info, cycle=i, **r) for i,r in enumerate(trace))
                commands.append(dict(**info, command=cmd, stats=s))
        assert fingerprint() == meta['sources'] and sha(exe) == meta['mma']
        folder = args.output_dir
        folder.mkdir(parents=True, exist_ok=True)
        write_csv(folder/'pair0.csv', stats)
        file = Path(tmp)/'trace.csv'
        write_csv(file, rows)
        (folder/'pair0.csv.gz').write_bytes(gzip.compress(file.read_bytes(), mtime=0))
        (folder/'pair0.json').write_text(json.dumps(dict(meta=meta, runs=commands))+'\n')


if __name__ == '__main__':
    main()
