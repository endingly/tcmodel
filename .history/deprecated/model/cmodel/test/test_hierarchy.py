"""核验分层归约的数值流量、资源上限和持续发射。"""
import csv
import subprocess
import sys


def main(exe):
    args = [exe, '--dp', '8', '--reduction-architecture', 'hierarchical',
            '--operand-buffers', '24', '--operand-group-rows', '8', '--operand-group-columns', '8',
            '--m', '16', '--n', '8', '--k', '64']
    for extra in (['--dp', '4'], ['--dp', '16'], ['--adders', '33'], ['--frames-per-dp', '0'],
                  ['--frames-per-dp', '17'], ['--l2-fifo', '9'], ['--l1-fifo', '0'],
                  ['--l0-fifo', '3'], ['--writeback-queue', '289'], ['--local-reduction-slots', '64'],
                  ['--balanced-writeback', '1'], ['--reduction-architecture', 'bad'],
                  ['--frames-per-dp', '3'], ['--reduction-architecture', 'dynamic', '--l0-fifo', '2']):
        result = subprocess.run(args + extra, capture_output=True, text=True)
        assert result.returncode != 0, extra
    raw = subprocess.check_output(args + ['--warmup-requests', '64', '--measure-requests', '128',
                                         '--frames-per-dp', '12', '--l1-fifo', '4', '--l2-fifo', '4'],
                                  text=True)
    row = next(csv.DictReader(raw.splitlines()))
    assert row['reduction_architecture'] == 'hierarchical'
    assert int(row['local_capacity_bytes']) == 16 * (12*3+2+4+4) * 4
    assert int(row['output_buffer_bytes']) == 4 * (32 + 128 + 128 + 128 + 384 + 64)
    assert int(row['local_frame_metadata_entries']) == 12*16
    assert int(row['local_node_slot_entries']) == int(row['dependency_metadata_entries']) == 0
    assert int(row['hierarchy_pending']) == int(row['local_occupied']) == int(row['local_frames']) == 0
    outputs = int(row['requests']) * 128
    assert int(row['partial_reads']) == int(row['partial_writes']) == 7*outputs
    assert int(row['d_writes']) == int(row['c_reads']) == outputs
    assert int(row['binary_adds']) == int(row['dp_tasks']) == 8*outputs
    for i, rate in enumerate((4, 2, 1, 1)):
        assert int(row[f'l{i}_issued']) == rate*outputs
        assert int(row[f'l{i}_bypasses']) == 0
        assert int(row[f'l{i}_adders']) == (16, 8, 4, 4)[i]
    assert int(row['measure_useful_products']) == 128*16*8*64
    assert int(row['measure_cycles']) == 128*64
    assert float(row['measure_gflops']) == 384.0


if __name__ == '__main__':
    main(sys.argv[1])
