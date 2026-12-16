"""阶段 H 补测。核验 K16 稳态发射、帧/预留窗口与 TMEM 时序的影响。"""
import argparse
import csv
import itertools
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import fingerprint, measure, sha, write_csv
from study_fp16_phase4h import config, validate
from trace_fp16_l0 import samples


def cases():
    for a, f, w, mapping, latency in itertools.product((24, 32), (22, 24), (4, 6),
                                                        ('lane', 'xor'), (1, 2)):
        cfg = config(5, upper=3) if a == 24 else config(2, 1, 0, 3, 32)
        yield 'front_k16', 16, 1024, dict(cfg, frames_per_dp=f, reservation_window=w,
                                        tmem_mapping=mapping, tmem_read_latency=latency,
                                        tmem_write_latency=latency)
    # 满发临界点。两拍配对额外占用帧的时间也要由调度器覆盖。
    for f, w, delay in itertools.product(range(23, 27), (4, 5, 6, 7), (1, 2)):
        yield 'boundary', 16, 1024, dict(config(5), frames_per_dp=f, reservation_window=w,
                                         pair_latency=delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    exe = args.build_dir.resolve()/'model/cmodel/mma_study'
    meta = dict(sources=fingerprint(), mma=sha(exe), script=sha(Path(__file__)),
                helpers={f: sha(Path(__file__).with_name(f + '.py')) for f in
                         ('study_fp16_phase4h', 'trace_fp16_l0')})
    summary, waves, commands = [], [], []
    for k, burst, depth, tail in itertools.product((16, 24), (1, 4), (2, 5), (0, 4)):
        cfg = config(depth, burst, tail)
        cmd = [str(exe), *(x for key, v in cfg.items() for x in
                           ('--'+key.replace('_', '-'), str(v))), '--requests', '32', '--k', str(k)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'wave'
            result = subprocess.run([*cmd, '--vcd', str(path)], capture_output=True, text=True,
                                    check=True, timeout=120)
            stats = next(csv.DictReader(result.stdout.splitlines()))
            trace = list(samples(path.with_suffix('.vcd')))
        assert sum(t['issues'] for t in trace) == int(stats['l0_issued']) == 32*128*(1+(k==24 and not tail))
        assert int(stats['l0_tail_sent']) == 32*128*(k==24 and tail>0)
        assert all(0 <= t['issues'] <= 8 for t in trace)
        if k == 16 and burst == 4 and depth == 5:
            # 前七条占满上下文后的短暂停顿也保存在波形中。仅检查中段连续发射。
            assert len(trace) > 500 and all(t['issues'] == 8 for t in trace[200:500])
        info = dict(k=k, burst=burst, l0=depth, tail=tail)
        waves.extend(dict(**info, cycle=i, **s) for i, s in enumerate(trace))
        commands.append(dict(**info, command=cmd))
    with ThreadPoolExecutor(args.jobs) as pool:
        runs = list(pool.map(lambda case: measure(exe, case), cases()))
    for r in runs:
        validate(r)
        keys = '''adders frames_per_dp reservation_window l0_fifo l1_fifo l2_fifo pair_latency tmem_mapping tmem_read_latency
                  tmem_write_latency measure_scheduler_frame_wait measure_l0_contention
                  measure_tmem_conflicts measure_gflops measure_p99_latency'''.split()
        summary.append(dict(case=r['case'], **{k: r['stats'][k] for k in keys}, **r['derived']))
    assert fingerprint() == meta['sources'] and sha(exe) == meta['mma']
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'front_k16.csv', summary)
    write_csv(out/'l0_trace.csv', waves)
    (out/'l0_checks.json').write_text(json.dumps(dict(meta=meta, waves=commands, runs=runs))+'\n')


if __name__ == '__main__':
    main()
