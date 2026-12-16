"""核验固定存储基线、FP16 字打包、资源统计与逐端口时序。"""
import csv
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from test_waveform import snapshots


def word_reads(m, n, k, rows, columns, width):
    """从矩阵坐标独立计算每批次的物理字集合，不依赖模拟器的标签和队列。"""
    a = b = 0
    for row in range(0, m, rows):
        for column in range(0, n, columns):
            for group in range(0, k, width):
                a += len({(r*k+x)//2 for r in range(row, min(m, row+rows))
                          for x in range(group, min(k, group+width))})
                b += len({(x*n+c)//2 for c in range(column, min(n, column+columns))
                          for x in range(group, min(k, group+width))})
    return a, b


def invoke(executable, *arguments):
    """运行完整数值检查，并核验字流量、字节容量及有限资源。"""
    result = subprocess.run([executable, *map(str, arguments)], capture_output=True, text=True, check=True)
    reader = csv.DictReader(io.StringIO(result.stdout))
    assert len(reader.fieldnames) == len(set(reader.fieldnames)), reader.fieldnames
    rows = list(reader)
    assert rows and all(None not in row and None not in row.values() for row in rows), result.stdout
    for row in rows:
        assert row['model_version'] == 'dp-local-v8'
        m, n, k, count = (int(row[key]) for key in ['m', 'n', 'k', 'requests'])
        width, r, c = (int(row[key]) for key in ['dp_width', 'rows', 'columns'])
        assert int(row['dp_engines']) == r*c and int(row['multipliers']) == r*c*width
        assert int(row['dp_tree_adders']) == r*c*(width-1)
        assert int(row['peak_shared_bytes']) <= int(row['shared_capacity_bytes'])
        assert int(row['peak_local_bytes']) <= int(row['local_capacity_bytes'])
        assert int(row['local_occupied']) == int(row['local_reserved']) == int(row['local_frames']) == 0
        assert int(row['peak_local_occupied_sum']) <= int(row['local_slots_per_dp'])*r*c
        assert int(row['a_requested_elements']) == count*m*k*((n+c-1)//c)
        assert int(row['b_requested_elements']) == count*n*k*((m+r-1)//r)
        a, b = word_reads(m, n, k, r, c, width)
        assert int(row['a_requested_words']) == count*a
        assert int(row['b_requested_words']) == count*b
        rm, cn = int(row['operand_group_m']), int(row['operand_group_n'])
        actual_a, actual_b = word_reads(m, n, k, rm, cn, width)
        assert int(row['a_reads']) == count*m*k*((n+cn-1)//cn)
        assert int(row['b_reads']) == count*n*k*((m+rm-1)//rm)
        assert int(row['a_read_words']) == count*actual_a
        assert int(row['b_read_words']) == count*actual_b
        assert int(row['a_read_words'])+int(row['a_reused_words']) == count*a
        assert int(row['b_read_words'])+int(row['b_reused_words']) == count*b
        assert int(row['peak_operand_data_bytes']) <= int(row['operand_data_bytes'])
        assert int(row['peak_operand_panels']) <= int(row['operand_panel_count'])
        assert int(row['operand_active_bytes']) == int(row['operand_active_panels']) == 0
        assert sum(int(row['dp_issue_interval_'+str(i)]) for i in range(1,5))+int(row['dp_issue_interval_5plus']) == int(row['dp_issue_interval_samples'])
        assert int(row['operand_panels']) == count*((m+rm-1)//rm)*((n+cn-1)//cn)*((k+width-1)//width)
        assert int(row['shared_read_words']) == count*(actual_a+actual_b+m*n)
        assert int(row['shared_write_words']) == count*m*n
        assert int(row['shared_read_bytes']) == 4*int(row['shared_read_words'])
        assert int(row['shared_write_bytes']) == 4*int(row['shared_write_words'])
        assert int(row['local_read_bytes']) == 4*int(row['partial_reads'])
        assert int(row['local_write_bytes']) == 4*int(row['partial_writes'])
        assert int(row['operand_data_bytes']) == 2*width*(r+c)*int(row['operand_buffers'])
        assert int(row['c_reads']) == int(row['d_writes']) == count*m*n
        assert int(row['partial_reads']) == int(row['partial_writes'])
        assert int(row['binary_adds']) == count*m*n*((k+width-1)//width)
        assert 0 < float(row['packing_efficiency']) <= 1
        assert 0 < float(row['lane_utilization']) <= 1 and 0 < float(row['dp_utilization']) <= 1
        assert float(row['products_per_cycle']) <= r*c*width
        for peak, limit in [('peak_contexts', 'contexts'),
                            ('peak_writebacks', 'writeback_queue'), ('peak_reduction_credits', 'credit_limit')]:
            assert int(row[peak]) <= int(row[limit])
        assert int(row['credits_in_use']) == 0
        assert int(row['reservation_requests']) == int(row['reservation_grants']) == int(row['dp_tasks'])
        assert int(row['peak_reservation_window']) <= int(row['reservation_window'])
        assert int(row['reservation_window_metadata_entries']) == r*c*int(row['reservation_window'])
        assert int(row['wakeup_events']) == int(row['partial_writes'])
        assert int(row['local_free_slots']) == int(row['local_slots_per_dp'])*r*c
        assert int(row['peak_reductions']) <= int(row['reduction_queue'])
        assert int(row['peak_local_control_ready_sum']) <= int(row['dependency_metadata_entries'])
        assert int(row['peak_local_control_pending_sum']) <= int(row['local_control_pending_entries'])
        samples = count*m*n*((k+width-1)//width-1)
        assert int(row['feedback_samples']) == samples
        if samples:
            assert int(row['feedback_min']) >= int(row['local_control_latency'])+1+int(row['local_read_latency'])
            assert float(row['feedback_min']) <= float(row['feedback_mean']) <= float(row['feedback_max'])
    return rows


def wave_events(path, row):
    """逐拍核验共享 bank 的联合读写限制及授权到提交的精确延迟。"""
    frames, names = snapshots(path)
    root = next(name[:-4] for name in names if name.endswith('.clk') and '.mma.' in name)
    ports = {}
    for memory, scope in [('shared', 'shared_memory')]:
        for kind in ['read', 'write', 'commit']:
            prefix = root+'.'+scope+'.'+kind+'.port'
            ports[memory, kind] = [n[:-6] for n in names if n.startswith(prefix) and n.endswith('.valid')]
    counts = {(memory, direction): 0 for memory in ['shared'] for direction in ['read', 'write']}
    grants, commits = {}, {}
    previous = cycle = 0
    client_reads = [0]*4
    for frame in frames:
        clock = frame.get(root+'.clk', 0)
        if clock and not previous and not frame.get(root+'.reset'):
            for memory in ['shared']:
                banks = int(row[memory+'_banks'])
                per_bank = {}
                for direction in ['read', 'write']:
                    active = [p for p in ports[memory, direction] if frame.get(p+'.valid')]
                    assert len(active) <= int(row[memory+'_'+direction+'_words_per_cycle'])
                    counts[memory, direction] += len(active)
                    for p in active:
                        address = frame[p+'.address']
                        assert address % 4 == 0
                        bank = address//4 % banks
                        per_bank[bank, direction] = per_bank.get((bank, direction), 0)+1
                        client = frame[p+'.client']
                        if memory == 'shared' and direction == 'read': client_reads[client] += 1
                        if direction == 'write':
                            key = memory, client, frame[p+'.tag']
                            assert key not in grants
                            grants[key] = cycle, address, frame[p+'.value']
                for bank in range(banks):
                    nr, nw = per_bank.get((bank, 'read'), 0), per_bank.get((bank, 'write'), 0)
                    if int(row[memory+'_separate']):
                        assert nr <= int(row[memory+'_read_ports']) and nw <= int(row[memory+'_write_ports'])
                    else: assert nr+nw <= 1
                for p in ports[memory, 'commit']:
                    if frame.get(p+'.valid'):
                        key = memory, frame[p+'.client'], frame[p+'.tag']
                        assert key in grants and key not in commits
                        at, address, value = grants[key]
                        assert cycle-at == int(row[memory+'_write_latency'])
                        assert (frame[p+'.address'], frame[p+'.value']) == (address, value)
                        commits[key] = cycle
            cycle += 1
        previous = clock
    assert counts == {('shared', 'read'): int(row['shared_read_words']), ('shared', 'write'): int(row['shared_write_words'])}
    assert client_reads == [int(row['a_read_words']), int(row['b_read_words']), int(row['c_reads']), 0]
    assert grants.keys() == commits.keys()
    stores = sorted({name.split('.read.port')[0] for name in names if '.local_store_' in name and '.read.port' in name})
    assert len(stores) == int(row['dp_engines'])
    writes, committed, read_count = {}, {}, 0
    previous = cycle = 0
    for frame in frames:
        clock = frame.get(root+'.clk', 0)
        if clock and not previous and not frame.get(root+'.reset'):
            for name in names:
                if name.startswith(root+'.dp_array.lane') and name.endswith('.reservation_count'):
                    lane=name[:-len('.reservation_count')]
                    total=frame.get(name,0)
                    assert total <= int(row['reservation_window'])
                    assert frame.get(lane+'.reservation_pending',0)+frame.get(lane+'.reservation_granted',0) <= total
            assert frame.get(root+'.operands.data_bytes',0) <= int(row['operand_data_bytes'])
            assert frame.get(root+'.operands.panels',0) <= int(row['operand_panel_count'])
            for store in stores:
                assert frame.get(store+'.occupied',0) + frame.get(store+'.free',0) == int(row['local_slots_per_dp'])
                assert frame.get(store+'.reserved',0) <= int(row['local_slots_per_dp'])
                for kind in ['read','write','commit']:
                    for i in range(2):
                        port=store+'.'+kind+'.port'+str(i)
                        if not frame.get(port+'.valid'): continue
                        key=store,frame[port+'.slot'],frame[port+'.generation'],frame[port+'.frame'],frame[port+'.frame_epoch']
                        value=frame[port+'.value']
                        if kind=='write':
                            assert key not in writes
                            writes[key]=cycle,value
                        elif kind=='commit':
                            assert key in writes and key not in committed
                            at,expected=writes[key]
                            assert cycle-at==int(row['local_write_latency']) and value==expected
                            committed[key]=cycle,value
                        else:
                            assert key in committed and committed[key][0]<cycle
                            assert committed[key][1]==value
                            read_count+=1
            cycle+=1
        previous=clock
    assert len(writes)==len(committed)==int(row['partial_writes'])
    assert read_count==int(row['partial_reads'])



def main(executable):
    """扫描全部宽度与尾部 Shape，核验固定基线、参数和波形。"""
    rows = invoke(executable, '--sweep-hardware', '--sweep-shapes', '--requests', 2)
    assert len(rows) == 30
    for row in rows:
        assert row['memory_profile'] == 'shared32-v1' and row['architecture_profile'] == 'tc128-dplocal-v5'
        assert int(row['multipliers']) == 128 and int(row['credit_limit']) == 480
        assert int(row['shared_capacity_bytes']) == 65536
        assert int(row['shared_banks']) == 32 and int(row['shared_separate']) == 0
        assert int(row['local_slots_per_dp']) == 4*int(row['dp_width'])
        assert int(row['local_capacity_bytes']) == 2048
        assert int(row['operand_buffers']) == int(row['dp_width'])
        assert int(row['reservation_window']) == 4
        assert int(row['broadcast_width']) == int(row['dp_width'])
        assert row['operand_layout'] == 'xor32' and row['operand_reuse_enabled'] == '1'
    # 自动零值与显式 4W 必须有相同资源、数值和逐请求时序；2W 仍为可用的窄容量对照。
    with tempfile.TemporaryDirectory(prefix='mma-capacity-profiles-') as directory:
        for width in [4, 8, 16]:
            args = ['--dp', width, '--m', 3, '--n', 5, '--k', 17, '--requests', 4]
            baseline, timings = None, None
            for mode, options in [('default', []), ('auto', ['--local-reduction-slots', 0]),
                                  ('explicit', ['--local-reduction-slots', 4*width])]:
                path = Path(directory)/f'{width}-{mode}.csv'
                row = invoke(executable, *args, *options, '--timings', path)[0]
                records = list(csv.DictReader(path.open()))
                if baseline is None:
                    baseline, timings = row, records
                else:
                    assert row == baseline and records == timings, (width, mode)
            narrow = invoke(executable, *args, '--local-reduction-slots', 2*width)[0]
            assert narrow['architecture_profile'] == 'custom'
            assert int(narrow['local_capacity_bytes']) == 1024
    one = invoke(executable, '--m', 1, '--n', 1, '--k', 1, '--requests', 1)[0]
    slow = invoke(executable, '--m', 1, '--n', 1, '--k', 1, '--requests', 1, '--mul-latency', 3, '--add-latency', 3)[0]
    assert int(slow['batch_cycles']) == int(one['batch_cycles'])+4
    banks = invoke(executable, '--m', 4, '--n', 8, '--k', 16, '--requests', 4)[0]
    conflicts = invoke(executable, '--m', 4, '--n', 8, '--k', 16, '--requests', 4, '--shared-banks', 1)[0]
    assert conflicts['memory_profile'] == 'custom' and int(conflicts['bank_conflicts']) > 0
    assert int(conflicts['batch_cycles']) > int(banks['batch_cycles'])
    invoke(executable, '--m', 3, '--n', 5, '--k', 7, '--requests', 4, '--mul-ii', 2,
           '--dp-add-ii', 3, '--add-ii', 2, '--local-control-latency', 2, '--credit-return-width', 1,
           '--writeback-queue', 2, '--reduction-credits', 0)
    with tempfile.TemporaryDirectory(prefix='mma-study-') as directory:
        prefix, timing = Path(directory)/'mma', Path(directory)/'timings.csv'
        row = invoke(executable, '--m', 3, '--n', 5, '--k', 7, '--requests', 3,
                     '--vcd', prefix, '--timings', timing)[0]
        records = list(csv.DictReader(timing.open()))
        assert len(records) == 3
        for t in records: assert int(t['accepted']) < int(t['first_issue']) < int(t['compute_done']) < int(t['retired'])
        wave_events(prefix.with_suffix('.vcd'), row)
        invoke(executable, '--m', 1, '--n', 1, '--k', 1, '--requests', 1,
               '--vcd', Path(directory)/'internals', '--trace-compute')
    for args in [['--operand-layout','bad'], ['--operand-reuse','2'], ['--m', '0'], ['--requests', '0'], ['--dp', '5'], ['--shared-capacity', '3'],
                 ['--contexts', '0'], ['--reduction-queue', '0'], ['--dp', '4x'], ['--unknown', '1'],
                 ['--shared-banks', '0'], ['--shared-separate', '2'], ['--shared-read-words', '0'],
                 ['--broadcast-fanout', '1'], ['--broadcast-width', '17'], ['--link-depth', '0'],
                 ['--mul-ii', '0'], ['--writeback-queue', '1'], ['--reduction-credits', '999999'],
                 ['--a-banks', '32'], ['--a-read', '16'], ['--partial-capacity', '16384'],
                 ['--scratch-capacity', '65536'], ['--scratch-separate', '1'], ['--local-read-latency', '0'],
                 ['--wakeup-width','1'], ['--local-control-latency','0'], ['--credit-return-width','0'],
                 ['--local-write-latency', '0'], ['--local-pending', '0'], ['--reservation-window','0'], ['--m','1','--n','1','--k','64','--local-reduction-slots','1']]:
        result = subprocess.run([executable, *args], capture_output=True, text=True)
        assert result.returncode != 0 and '错误：' in result.stderr
    for layout in ['row-major', 'xor32']:
        for reuse in [0, 1]:
            invoke(executable, '--sweep-hardware', '--m', 7, '--n', 3, '--k', 33,
                   '--requests', 4, '--operand-layout', layout, '--operand-reuse', reuse)
    single_window = invoke(executable, '--dp', 8, '--m', 3, '--n', 5, '--k', 17,
                           '--requests', 4, '--reservation-window', 1)
    assert single_window[0]['architecture_profile'] == 'custom'
    assert int(single_window[0]['peak_reservation_window']) == 1
    print('共享 32 bank、每 DP 局部容量、2R2W、FP16 打包及逐拍提交核验通过')

if __name__ == '__main__': main(sys.argv[1])
