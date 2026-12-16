"""核验 TMEM 资源配置、覆盖模式、链式导出和命令行边界。"""
import csv
import subprocess
import sys

BASE = [sys.argv[1], '--dp', '8', '--reduction-architecture', 'reconfigurable',
        '--operand-buffers', '24', '--operand-group-rows', '8', '--operand-group-columns', '8',
        '--m', '16', '--n', '8', '--memory-architecture', 'tmem', '--tmem-mapping', 'xor',
        '--tmem-read-latency', '2', '--tmem-write-latency', '2',
        '--warmup-requests', '64', '--measure-requests', '128']


def run(*args):
    out = subprocess.run([*BASE, *args], capture_output=True, text=True, check=True)
    return next(csv.DictReader(out.stdout.splitlines()))


for k, target in [(8, 192), (16, 300), (32, 380), (48, 380), (64, 380)]:
    row = run('--k', str(k), '--l1-fifo', '4', '--l2-fifo', '4', '--reduction-queue', '88')
    assert float(row['measure_gflops']) >= target, row['measure_gflops']
    assert int(row['tmem_reads']) == int(row['tmem_writes']) == 128 * 256
    assert int(row['peak_tmem_bytes']) == 65536 and int(row['peak_tmem_payload']) == 2048
    assert int(row['tmem_allocated_bytes']) == int(row['shared_write_words']) == 0
    assert int(row['shared_read_words']) == int(row['a_read_words']) + int(row['b_read_words'])
row = run('--k', '9', '--chain-length', '16', '--overwrite', '--tmem-ports', '1rw')
assert int(row['tmem_reads']) == 240 * 128 and int(row['tmem_initialized_words']) == 0
assert int(row['tmem_exported_words']) == 16 * 128
assert int(row['tmem_chain_wait']) > 0
for args in (['--memory-architecture', 'unified'], ['--tmem-banks', '0'],
             ['--tmem-ports', 'invalid'], ['--chain-length', '4', '--mixed-k', 'ordered']):
    assert subprocess.run([*BASE, *args], capture_output=True).returncode != 0
