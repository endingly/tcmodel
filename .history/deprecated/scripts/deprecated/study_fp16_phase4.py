"""第四阶段 A。TMEM 单流水线测量和独立的单分区压力实验。"""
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

KS = (8, 16, 32, 48, 64)
BASE = ('--dp 8 --m 16 --n 8 --operand-buffers 24 --operand-group-columns 8 '
        '--l0-fifo 2 --l1-fifo 4 --l2-fifo 4 --reduction-architecture reconfigurable '
        '--final-ports 4 --reduction-queue 88 --clock-mhz 1500').split()


def cases():
    for k in KS:
        for label in ('unified', 'default', 'candidate'):
            yield label, k, 1024, {}
        for size in (128, 256, 512):
            yield 'candidate', k, size, {}
        for length in (4, 8, 16):
            yield 'chain', k, 256, dict(length=length)
        yield 'overwrite', k, 256, dict(length=16, overwrite=True)
        yield 'group4', k, 128, dict(rows=4, frames=14, latency=1)
    for banks, ports, mapping, latency in itertools.product(
            (16, 32, 64, 128), ('1rw', '1r1w'), ('lane', 'linear', 'xor'), (1, 2, 4)):
        yield 'short', 8, 128, dict(banks=banks, ports=ports, mapping=mapping, latency=latency)
    for k, pending in itertools.product((8, 16, 64), (64, 256)):
        yield 'pending', k, 128, dict(pending=pending)


def run(exe, case):
    label, k, n, params = case
    warm = n // 2
    length = params.get('length', 1)
    overwrite = params.get('overwrite', False)
    cmd = [str(exe), *BASE, '--k', k, '--warmup-requests', warm, '--measure-requests', n,
           '--operand-group-rows', params.get('rows', 8), '--frames-per-dp', params.get('frames', 16)]
    if label != 'unified':
        latency = params.get('latency', 1 if label == 'default' else 2)
        cmd += ['--memory-architecture', 'tmem', '--chain-length', length,
                '--tmem-mapping', params.get('mapping', 'lane' if label == 'default' else 'xor'),
                '--tmem-banks', params.get('banks', 32), '--tmem-ports', params.get('ports', '1r1w'),
                '--tmem-pending', params.get('pending', 128),
                '--tmem-read-latency', latency, '--tmem-write-latency', latency]
        if overwrite:
            cmd += ['--overwrite']
    cmd = list(map(str, cmd))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'retired.csv'
        out = subprocess.run(cmd + ['--timings', str(path)], check=True, capture_output=True,
                             text=True, timeout=240)
        row = next(csv.DictReader(out.stdout.splitlines()))
        with path.open() as fp:
            timings = list(csv.DictReader(fp))
    total = len(timings)
    assert total == warm + n + 64 == int(row['requests'])
    assert sorted(int(r['tag']) for r in timings) == list(range(total))
    ticks = int(timings[warm+n-1]['retired']) - int(timings[warm-1]['retired'])
    flops = sum(2*int(t['m'])*int(t['n'])*int(t['k']) for t in timings[warm:warm+n])
    assert ticks == int(row['measure_cycles']) and flops == 256*k*n == int(row['measure_flops'])
    assert math.isclose(1.5*flops/ticks, float(row['measure_gflops']), rel_tol=1e-8)
    words = 128 * total
    assert int(row['d_writes']) == words and not int(row['tmem_allocated_bytes'])
    if label != 'unified':
        assert int(row['tmem_reads']) == words - (words//length if overwrite else 0)
        assert int(row['tmem_initialized_words']) == (0 if overwrite else words//length)
        assert int(row['tmem_exported_words']) == words//length
        assert int(row['tmem_writes']) == words and not int(row['shared_write_words'])
        assert int(row['shared_read_words']) == int(row['a_read_words']) + int(row['b_read_words'])
        assert int(row['peak_tmem_bytes']) <= 262144
    return dict(case=label, command=cmd, stats=row)


def synthetic(exe, config):
    cmd = [str(exe), *map(str, config)]
    out = subprocess.run(cmd, text=True, capture_output=True, check=True, timeout=120)
    row = next(csv.DictReader(out.stdout.splitlines()))
    pipes, k, banks, ports, _ = config
    assert int(row['reads']) == int(row['writes']) == pipes*8192
    assert int(row['cycles']) >= max(k*64, pipes*8192*(2 if ports == '1rw' else 1)/banks)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    exe = args.executable.resolve()
    micro = exe.with_name('tmem_study')
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)

    def hashes():
        return dict(sources=fingerprint(), script=sha(Path(__file__)), mma=sha(exe), tmem=sha(micro))

    meta = hashes()
    configs = itertools.product((1, 2, 4, 8, 12), (8, 16, 64), (32,), ('1rw', '1r1w'),
                                ('lane', 'linear', 'xor'))
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda case: run(exe, case), cases()))
        pressure = list(pool.map(lambda c: synthetic(micro, c), configs))
    if meta != hashes():
        raise RuntimeError('实验期间源文件或程序已改变')
    meta.update(measurements=len(results), synthetic=len(pressure))
    fields = ('k measure_requests memory_architecture chain_length overwrite frames_per_dp '
              'operand_group_rows_override tmem_mapping tmem_banks tmem_ports tmem_read_latency '
              'tmem_write_latency tmem_pending measure_gflops batch_gflops measure_cycles '
              'measure_tmem_reads measure_tmem_writes measure_tmem_read_utilization '
              'measure_tmem_write_utilization measure_tmem_conflicts measure_tmem_chain_wait '
              'measure_scheduler_frame_wait measure_root_wait_c measure_shared_bytes '
              'measure_tmem_initialized_words measure_tmem_exported_words peak_tmem_bytes '
              'peak_tmem_payload peak_shared_bytes').split()
    write_csv(directory/'summary.csv', [dict(case=r['case'], **{k: r['stats'].get(k, '') for k in fields})
                                        for r in results])
    write_csv(directory/'synthetic.csv', pressure)
    (directory/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
    (directory/'results.json.gz').write_bytes(gzip.compress(json.dumps(
        dict(meta=meta, runs=results, synthetic=pressure)).encode(), mtime=0))
    print(meta)


if __name__ == '__main__':
    main()
