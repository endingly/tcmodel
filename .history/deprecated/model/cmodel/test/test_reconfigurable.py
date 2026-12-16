"""可重配置端口、带宽预算和混合请求的独立核算。"""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile


def main(exe):
    base = [exe, '--dp', '8', '--reduction-architecture', 'reconfigurable',
            '--m', '16', '--n', '8', '--operand-buffers', '24',
            '--operand-group-rows', '8', '--operand-group-columns', '8',
            '--l1-fifo', '4', '--l2-fifo', '4', '--reduction-queue', '88']

    def probe(*extra):
        raw = subprocess.check_output(base + list(map(str, extra)), text=True)
        reader = csv.DictReader(raw.splitlines())
        assert len(set(reader.fieldnames)) == len(reader.fieldnames)
        row = next(reader)
        assert row['reduction_architecture'] == 'reconfigurable'
        assert int(row['output_buffer_bytes']) == 3648
        assert int(row['local_capacity_bytes']) == 3712
        assert int(row['memory_link_depth']) == 128 and int(row['completion_depth']) == 64
        assert int(row['hierarchy_pending']) == 0
        for key in ('roots_accepted', 'final_issues', 'c_reads', 'd_writes', 'd_selected'):
            assert int(row[key]) == 128*int(row['requests'])
        return row

    for args in (['--final-ports', '0'], ['--final-ports', '5'],
                 ['--reduction-architecture', 'hierarchical', '--final-ports', '2'],
                 ['--writeback-queue', '241'], ['--mixed-k', 'bad'],
                 ['--mixed-k', 'random', '--sweep-shapes']):
        assert subprocess.run(base+args, capture_output=True).returncode, args

    for k, target in [(8, 192), (16, 300), (32, 380), (48, 380), (64, 380)]:
        row = probe('--k', k, '--warmup-requests', 64, '--measure-requests', 128)
        assert float(row['measure_gflops']) >= target, row
        assert (int(row['borrowed_l1']) > 0) == (k == 8)
        assert (int(row['borrowed_l2']) > 0) == (k <= 16)
        assert int(row['measure_useful_products']) <= 128*int(row['measure_cycles'])
        assert int(row['partial_reads']) == (k//8-1)*int(row['d_writes'])

    for p in (1, 2, 3, 4):
        row = probe('--k', 8, '--final-ports', p, '--requests', 24)
        assert int(row['l0_issued']) == 0
        assert (int(row['borrowed_l1']) > 0) == (p >= 3)
        assert (int(row['borrowed_l2']) > 0) == (p >= 2)
        assert int(row['route_tag_bits']) == 16*(p-1)

    for banks in (64, 96):
        row = probe('--k', 8, '--shared-banks', banks, '--shared-read-words', banks,
                    '--shared-write-words', banks)
        assert int(row['shared_banks']) == banks
    with tempfile.TemporaryDirectory() as d:
        file = Path(d)/'times.csv'
        for policy in ('ordered', 'random'):
            row = probe('--mixed-k', policy, '--timings', file,
                        '--warmup-requests', 5, '--measure-requests', 31)
            with file.open() as stream:
                times = list(csv.DictReader(stream))
            by_tag = sorted(times, key=lambda x: int(x['tag']))
            ks = [int(t['k']) for t in by_tag]
            assert (ks[:5] == [8, 16, 32, 48, 64]) == (policy == 'ordered')
            assert all(sorted(ks[i:i+5]) == [8, 16, 32, 48, 64] for i in range(0, 100, 5))
            cycles = int(times[35]['retired']) - int(times[4]['retired'])
            flops = sum(256*int(t['k']) for t in times[5:36])
            assert int(row['k']) == 0 and int(row['measure_flops']) == flops
            assert abs(float(row['measure_gflops']) - 1.5*flops/cycles) < 1e-6


if __name__ == '__main__':
    main(sys.argv[1])
