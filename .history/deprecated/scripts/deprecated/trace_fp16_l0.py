"""阶段 G 补测。用 K16 的 L0 波形区分配对突发和加法总量的影响。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

from _shared import fingerprint, run, sha, write_csv
from study_fp16_phase4g import BASE, validate


def samples(path):
    names, scopes, states = {}, [], {}
    previous = issued = 0
    root = 'SystemC.profile8.mma.'
    signals = {root+'clk': 'clk', root+'reset': 'reset'}
    signals.update({root+'hierarchy.level0.'+s: s for s in ('queued', 'paired', 'issued')})
    with path.open() as vcd:
        for line in vcd:
            line = line.strip()
            if line.startswith('$scope'):
                scopes.append(line.split()[2])
            elif line.startswith('$upscope'):
                scopes.pop()
            elif line.startswith('$var'):
                parts = line.split()
                name = '.'.join([*scopes, parts[4]])
                if name in signals:
                    names[parts[3]] = signals[name]
            elif line.startswith('#'):
                clk = states.get('clk', 0)
                if clk and not previous and not states['reset']:
                    yield dict(queued=states['queued'], paired=states['paired'],
                               issues=states['issued']-issued)
                    issued = states['issued']
                previous = clk
            elif line and line[0] in '01' and line[1:] in names:
                states[names[line[1:]]] = int(line[0])
            elif line.startswith('b'):
                value, key = line[1:].split()
                if key in names:
                    states[names[key]] = int(value, 2)
    assert len(names) == len(signals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    exe = args.build_dir.resolve()/'model/cmodel/mma_study'
    summary, traces, commands = [], [], []
    for count in (24, 32):
        for m, n in ((8, 8), (4, 8), (8, 4), (4, 4)):
            cfg = dict(BASE, adders=count, operand_group_rows=m, operand_group_columns=n)
            info = dict(adders=count, rows=m, cols=n, tiles=m*n//16)
            # 改变分组会改变读流量，单独校验 A/B 复用次数。
            r = run(exe, ('burst', 16, 512, cfg))
            validate(r)
            s = r['stats']
            assert int(s['a_read_words']) == int(s['requests'])*128*(8//n)
            assert int(s['b_read_words']) == int(s['requests'])*64*(16//m)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'k16'
                cmd = [str(exe), *(x for k, v in cfg.items() for x in
                                   ('--'+k.replace('_', '-'), str(v))), '--requests', '32', '--k', '16']
                p = subprocess.run([*cmd, '--vcd', str(path)], text=True, capture_output=True, check=True)
                trace = list(samples(path.with_suffix('.vcd')))
                assert sum(t['issues'] for t in trace) == int(next(csv.DictReader(
                    p.stdout.splitlines()))['l0_issued']) == 32*128
            commands.append(dict(**info, measure=r['command'], trace=cmd))
            traces.extend(dict(**info, cycle=i, **t) for i, t in enumerate(trace))
            summary.append(dict(**info, issue_gflops=3*int(s['measure_useful_products'])/int(s['measure_cycles']),
                                retire_gflops=s['measure_gflops'], ab_bytes=int(s['shared_read_bytes'])//int(s['requests']),
                                arbitration_wait=s['measure_l0_arbitration_wait'],
                                panel_wait=s['measure_scheduler_panel_wait']))
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'k16_groups.csv', summary)
    write_csv(out/'k16_trace.csv', traces)
    meta = dict(script=sha(Path(__file__)), sources=fingerprint(), mma=sha(exe), commands=commands)
    (out/'k16_groups.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
