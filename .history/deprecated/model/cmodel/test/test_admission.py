"""验证短 K 准入策略、资源预算、窗口统计以及 VCD 可观测性。"""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

BASE = [sys.argv[1], *(
    '--dp 8 --m 16 --n 8 --operand-buffers 24 --operand-group-rows 8 --operand-group-columns 8 '
    '--frames-per-dp 20 --l0-fifo 2 --l1-fifo 1 --l2-fifo 1 --contexts 6 '
    '--reduction-architecture reconfigurable --final-ports 4 --reduction-queue 160 '
    '--writeback-queue 96 --memory-architecture tmem --tmem-mapping xor '
    '--tmem-read-latency 2 --tmem-write-latency 2').split()]
DIRECT = '--frame-admission direct_short_k --short-group-rows 16'


def study(options, n=128):
    cmd = [*BASE, *options.split(), '--warmup-requests', str(n//2), '--measure-requests', str(n)]
    output = subprocess.run(cmd, text=True, capture_output=True, timeout=120, check=True)
    data = csv.DictReader(output.stdout.splitlines())
    r = next(data)
    assert len(r) == len(data.fieldnames)
    assert int(r['local_capacity_bytes']) == int(r['output_buffer_bytes']) == 4096
    assert int(r['frame_releases']) + int(r['short_releases']) == 128*int(r['requests'])
    assert int(r['short_live']) == int(r['tmem_allocated_bytes']) == 0
    assert int(r['measure_p99_latency']) >= int(r['measure_p95_latency']) > 0
    assert len(r['per_dp_issue_rate'].split('|')) == 16
    assert sum(int(r['measure_frame_'+reason+'_wait']) for reason in ('credit', 'port', 'ack', 'group')) == int(r['measure_scheduler_frame_wait'])
    assert int(r['measure_root_stalls']) == int(r['measure_root_table_full']) + int(r['measure_root_credit_blocked'])
    return r


for k in (1, 4, 8, 9, 16, 32, 48, 64):
    row = study(f'{DIRECT} --k {k}')
    if k <= 8:
        assert int(row['frame_requests']) == int(row['scheduler_frame_wait']) == 0
        assert 0 < int(row['peak_short_per_dp']) <= 12
        assert int(row['short_grants']) == int(row['requests'])*128
    else:
        assert int(row['short_requests']) == int(row['peak_short_per_dp']) == 0
    if k in (8, 16, 32, 48, 64):
        assert float(row['measure_gflops']) >= (350 if k == 8 else 380)

for mixed in ('ordered', 'random'):
    row = study(f'{DIRECT} --mixed-k {mixed}', 1024)
    assert float(row['measure_gflops']) >= 370
    assert int(row['short_grants']) == 128*320
    assert int(row['frame_requests']) == 128*1280

assert int(study('--frame-admission group --k 8')['frame_group_wait']) > 0
assert int(study('--frame-admission streaming --k 8')['frame_group_wait']) == 0
assert int(study(DIRECT+' --k 8 --short-entries 8')['short_full']) > 0
chain = study(DIRECT+' --k 8 --chain-length 16 --overwrite')
assert int(chain['tmem_reads']) == 15*int(chain['tmem_exported_words'])
assert int(chain['tmem_initialized_words']) == 0

with tempfile.TemporaryDirectory() as directory:
    trace = Path(directory)/'trace'
    subprocess.run([*BASE, *DIRECT.split(), '--k', '8', '--requests', '3', '--vcd', str(trace)],
                   check=True, capture_output=True)
    header = trace.with_suffix('.vcd').read_text().split('$enddefinitions')[0]
    for key in ('short_requests', 'short_grants', 'short_releases', 'short_live',
                'root_table_full', 'frame_wait_reason', 'frame_acks'):
        assert key in header, key

for bad in ('--frame-admission unknown', '--short-entries 12', '--short-group-rows 16',
            DIRECT+' --short-entries 0', DIRECT+' --short-entries 25',
            DIRECT+' --short-group-rows 5', DIRECT+' --reduction-architecture hierarchical',
            DIRECT+' --reduction-queue 161'):
    assert subprocess.run([*BASE, *bad.split()], capture_output=True).returncode != 0, bad
