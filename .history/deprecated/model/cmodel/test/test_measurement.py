"""独立从退休时间戳核验测量窗口、频率换算和分组约束。"""
import csv
import io
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'scripts'/'deprecated'))
from study_fp16_phase1 import trace_events


def main(executable):
    """窗口包含边界之间恰好 N 次退休，不以已发射产品量替代完成量。"""
    args = [executable, '--dp', '16', '--m', '16', '--n', '8', '--k', '64',
            '--warmup-requests', '4', '--measure-requests', '8',
            '--operand-group-rows', '8', '--operand-group-columns', '8',
            '--tile-round-robin', '1', '--balanced-writeback', '1', '--early-frame-release', '1']
    with tempfile.TemporaryDirectory() as directory:
        timing = Path(directory)/'times.csv'
        p = subprocess.run([*args, '--timings', str(timing)], capture_output=True,
                           text=True, check=True)
        row = next(csv.DictReader(io.StringIO(p.stdout)))
        times = list(csv.DictReader(timing.open()))
        begin, end = int(times[3]['retired']), int(times[11]['retired'])
        assert int(row['measure_begin_cycle']) == begin
        assert int(row['measure_end_cycle']) == end
        assert int(row['measure_cycles']) == end-begin
        rate = 8*2*16*8*64/(end-begin)
        assert abs(float(row['measure_flops_per_cycle'])-rate) < 1e-7
        assert abs(float(row['measure_gflops'])-1.5*rate) < 1e-7
        assert len(times) == 4+8+64
        assert row['architecture_profile'] == 'custom'
        assert int(row['local_occupied']) == int(row['credits_in_use']) == 0
        for key in ['scheduler_frame_wait', 'scheduler_panel_wait', 'scheduler_channel_wait',
                    'operand_root_missing', 'operand_root_blocked', 'output_stalls']:
            assert 0 <= int(row['measure_'+key]) <= int(row[key])
        other = subprocess.run([*args, '--clock-mhz', '1000'], capture_output=True,
                               text=True, check=True)
        scaled = next(csv.DictReader(io.StringIO(other.stdout)))
        assert scaled['measure_cycles'] == row['measure_cycles']
        assert abs(float(scaled['measure_gflops'])-rate) < 1e-7
        prefix = Path(directory)/'trace'
        short = subprocess.run([executable, '--dp', '16', '--m', '16', '--n', '8', '--k', '64',
                                '--requests', '4', '--vcd', str(prefix),
                                '--early-frame-release', '1'],
                               capture_output=True, text=True, check=True)
        traced = next(csv.DictReader(io.StringIO(short.stdout)))
        events = trace_events(prefix.with_suffix('.vcd'))
        for key in ('frame_wait', 'panel_wait', 'channel_wait'):
            assert sum(e[key] for e in events) == int(traced['scheduler_'+key])
    invalid = [
        ['--operand-group-rows', '8'],
        ['--operand-group-rows', '3', '--operand-group-columns', '8'],
        ['--operand-group-rows', '16', '--operand-group-columns', '8',
         '--local-reduction-slots', '4'],
        ['--operand-group-rows', '16', '--operand-group-columns', '8',
         '--operand-buffers', '1'],
        ['--operand-group-rows', '8', '--operand-group-columns', '8', '--operand-reuse', '0'],
        ['--panel-round-robin', '2'], ['--balanced-writeback', '2'],
        ['--tile-round-robin', '2'], ['--early-frame-release', '2'],
        ['--clock-mhz', '0'], ['--warmup-requests', '0', '--measure-requests', '8'],
        ['--measure-requests', str(2**64-1)],
    ]
    for extra in invalid:
        p = subprocess.run([executable, '--dp', '16', '--m', '16', '--n', '8', '--k', '64',
                            *extra], capture_output=True, text=True)
        assert p.returncode != 0, extra
    primary = subprocess.run(
        [executable, '--dp', '16', '--m', '16', '--n', '8', '--k', '64',
         '--warmup-requests', '64', '--measure-requests', '128',
         '--local-reduction-slots', '96', '--operand-group-rows', '10',
         '--operand-group-columns', '8', '--early-frame-release', '1'],
        capture_output=True, text=True, check=True)
    candidate = next(csv.DictReader(io.StringIO(primary.stdout)))
    assert float(candidate['measure_gflops']) >= 350
    assert int(candidate['multipliers']) == 128 and int(candidate['adders']) == 32
    assert int(candidate['local_capacity_bytes']) == int(candidate['operand_data_bytes']) == 3072
    assert int(candidate['shared_read_words_per_cycle']) == 32
    assert int(candidate['credits_in_use']) == int(candidate['local_occupied']) == 0
    print('退休边界、频率换算、排空守恒和非法分组检查通过')


if __name__ == '__main__':
    main(sys.argv[1])
