"""受限资源模式的命令行、波形与容量核验。"""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

BASE = ('--dp 8 --m 16 --n 8 --k 24 --operand-buffers 24 --operand-group-columns 8 '
        '--operand-group-rows 8 --reduction-architecture reconfigurable --final-ports 4 '
        '--memory-architecture tmem --frame-admission direct_short_k --short-group-rows 16 '
        '--l0-fifo 2 --reduction-queue 160 --warmup-requests 8 --measure-requests 16').split()
options = 'arithmetic-timing nominal contexts 7 short-entries 16 l0-slots 8 l1-slots 8 l2-slots 8 l1-fifo 3 l2-fifo 3 pair-ports 1rw root-layout banked write-mode tagged write-tags 128 writeback-queue 32 tmem-mma-width 16 final-borrow-policy group_demand acks-per-lane 2 frames-per-dp 22'.split()
params = dict(zip(options[::2], options[1::2]))


def study(valid=True, trace=None, deferred=False, **changes):
    defaults = {key[2:]: value for key, value in zip(BASE[::2], BASE[1::2])} | params
    if deferred:
        defaults = {key: value for key, value in defaults.items()
                    if not key.startswith(('l0-', 'l1-', 'l2-', 'pair-'))
                    and key not in ('frames-per-dp', 'final-borrow-policy')}
        defaults['reduction-architecture'] = 'deferred-cpa'
    cmd = [sys.argv[1]]
    defaults.update({key.replace('_', '-'): value for key, value in changes.items()})
    for key, value in defaults.items():
        cmd.extend(['--' + key, str(value)])
    if trace:
        cmd += ['--vcd', str(trace), '--trace-compute']
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert (result.returncode == 0) == valid, (cmd, result.stderr)
    if valid:
        rows = csv.DictReader(result.stdout.splitlines())
        assert len(set(rows.fieldnames)) == len(rows.fieldnames)
        return next(rows)


with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'bounded'
    row = study(trace=path)
    wave = path.with_suffix('.vcd').read_text()
    for field in ('live_tags', 'bank_return_wait', 'g3_borrowed', 'ack_conflicts'):
        assert field in wave, field
assert row['arithmetic_policy'] == 'fp16_tree_rne'
assert [int(row[k]) for k in ('mul_latency', 'dp_add_latency', 'add_latency')] == [1, 2, 2]
assert row['tag_grants'] == row['tag_acks'] == row['tmem_writes']
assert int(row['g3_l2_borrowed']) > 0
assert (int(row['local_capacity_bytes']), int(row['output_buffer_bytes'])) == (2048, 3072)
assert int(row['private_data_bytes']) == 15488
assert sum(int(v) for k, v in row.items() if k.endswith('_control_bits')
           and k != 'estimated_private_control_bits') == int(row['estimated_private_control_bits'])
slow = study(pair_latency=2, root_layout='cluster', arithmetic_timing='conservative')
assert int(slow['output_buffer_bytes']) == 3072 + 28 * 8
assert slow['root_banks'] == '4'
for invalid in (dict(pair_latency=3), dict(acks_per_lane=3), dict(tmem_mma_width=33),
                dict(l1_slots=0), dict(l0_slots=2), dict(l0_slots=64), dict(write_tags=127),
                dict(root_layout='unknown'), dict(arithmetic_timing='unknown')):
    study(False, **invalid)

# K=17 的每一行原有奇数半字边界。分片后 A 的每个字恰好读取一次。
packed = dict(operand_layout='k-slice', broadcast_metadata='ordered', operand_buffers=12,
              l0_slots=4, l1_slots=4, l2_slots=4)
for k in [1, 7, 8, 9, 17, 55, 56, 57, 64]:
    sample = study(k=k, **packed)
    requests = int(sample['requests'])
    assert sample['broadcast_metadata'] == 'ordered' and sample['operand_layout'] == 'k-slice'
    assert int(sample['a_read_words']) == requests * 8 * k
    assert int(sample['b_read_words']) == requests * (4 if k <= 8 else 8) * k
    assert int(sample['measure_scheduler_panel_wait']) == 0
    assert int(sample['private_data_bytes']) == 13184
    assert int(sample['broadcast_metadata_bits_per_flit']) == 16
    assert int(sample['broadcast_control_bits']) == 3072
    assert int(sample['broadcast_control_bits']) < int(row['broadcast_control_bits'])
    assert int(sample['estimated_private_control_bits']) < int(row['estimated_private_control_bits'])
for mixed in ('tail-ordered', 'tail-random'):
    sample = study(mixed_k=mixed, **packed)
    assert sample['mixed_k'] == mixed
seeded = study(mixed_k='tail-random', mixed_seed=37, **packed)
assert seeded['mixed_seed'] == '37'
study(False, mixed_seed=2**32)
study(False, broadcast_metadata='unknown')
study(False, broadcast_metadata='ordered', operand_reuse=0)

# 扩展数据只占部分和所在的阵列，C、D、TMEM 继续使用 FP32。
for mode in ('tree', 'shared', 'fixed'):
    for guard in (0, 8, 16):
        sample = study(dp_reduction=mode, guard_bits=guard, **packed)
        assert int(sample['partial_bits']) == 32 + guard
        assert int(sample['local_capacity_bytes']) == 320 * (4 + guard // 8)
        assert int(sample['output_buffer_bytes']) == 3072 + 320 * (guard // 8)
        assert int(sample['dp_total_latency']) == 8 + (mode != 'tree')
        assert sample['arithmetic_policy'] == f'fp16_{mode}_rne'
        assert int(sample['local_read_bytes']) == (4 + guard // 8) * int(sample['partial_reads'])
for w in (25, 27, 30):
    for rounding in ('rtz', 'rne'):
        sample = study(dp_reduction='raw', window_bits=w, align_rounding=rounding,
                       align_latency=2, **packed)
        assert sample['partial_bits'] == '40' and sample['product_bits'] == '29'
        assert sample['arithmetic_policy'] == 'fp16_raw_' + rounding
        assert int(sample['integer_level_3_bits']) == w + 6
        assert int(sample['align_rne_units']) == (128 if rounding == 'rne' else 0)
        assert int(sample['dp_data_register_bytes']) == 2 * (
            8*29 + 2*(8*(w+3)+11) + 2*(4*(w+4)+2*(w+5)+22+40))
study(False, dp_reduction='raw', window_bits=26)
study(False, dp_reduction='raw', align_rounding='up')
study(False, dp_reduction='shared', window_bits=27)
study(False, dp_reduction='fixed', align_rounding='rtz')
for topology, registers in [('binary', 2468), ('csa4', 2714), ('csa2', 2288)]:
    for g in (0, 1, 4, 8):
        sample = study(dp_reduction='raw', guard_bits=g, dp_topology=topology,
                       align_latency=2, **packed)
        width = 32 + g
        outputs = 2 if topology == 'binary' else 1
        assert int(sample['dp_data_register_bytes']) == registers - 2*outputs*(8-g)
        assert int(sample['dp_compressors']) == (0 if topology == 'binary' else 96)
        assert int(sample['dp_tree_adders']) == (112 if topology == 'binary' else 16)
        assert int(sample['local_capacity_bytes']) == 320*((width+7)//8)
        assert int(sample['packed_local_bits']) == 320*width
        assert int(sample['packed_output_bits']) == 1792*8 + 320*width
        assert int(sample['packed_private_data_bits']) == (
            (12480 + registers)*8 - (704+16*outputs)*(8-g))
        assert int(sample['padded_private_data_bits']) == (
            (12480 + registers)*8 - (704+16*outputs)*(0 if g else 8))
study(False, dp_topology='csa4', dp_reduction='raw', dp_add_latency=1)
study(False, dp_topology='csa2', dp_reduction='shared')
study(False, dp_topology='csa2', dp_reduction='raw', window_bits=30)
study(False, dp_topology='bad')
# 比较相同 FIFO 下两种物理分配。二拍配对每减少一路还省一对操作数。
for delay in (1, 2):
    cfg = dict(packed, dp_reduction='raw', dp_topology='csa2', guard_bits=4, align_latency=2,
               l1_fifo=1, l2_fifo=1, pair_latency=delay)
    full, half = (study(adders=n, **cfg) for n in (32, 24))
    assert [int(half[f'l{i}_adders']) for i in range(4)] == [8, 8, 4, 4]
    assert int(half['l0_issued']) == 256 * int(half['requests'])
    assert int(half['l0_bypasses']) == 128 * int(half['requests'])
    assert int(half['measure_l0_issued']) <= 8 * int(half['measure_cycles'])
    assert int(half['l0_arbitration_wait']) > 0
    words = 8 * (6 + 2*(delay-1))
    assert int(full['packed_private_data_bits']) - int(half['packed_private_data_bits']) == words*36
    assert int(full['private_data_bytes']) - int(half['private_data_bytes']) == words*5
study(False, adders=28)
study(False, dp_reduction='raw', guard_bits=9)
study(False, guard_bits=1)
study(False, dp_reduction='tree', align_latency=1)
study(False, dp_reduction='shared', align_latency=0)
study(False, dp_reduction='unknown')
study(False, guard_bits=16, l0_slots=16, l1_slots=16, l2_slots=16)
study(False, guard_bits=16, reduction_queue=208)

# 阶段 H。独立末项绕过 L0 物理发射，同一 DP 的顺序队列覆盖所有在途结果。
for burst, depth in ((1, 4), (4, 0), (4, 1), (4, 4)):
    cfg = dict(packed, dp_reduction='raw', dp_topology='csa2', guard_bits=4,
               align_latency=2, reservation_window=6, frames_per_dp=24, tmem_mapping='xor',
               tmem_read_latency=2, tmem_write_latency=2, adders=24, l0_fifo=5, l0_burst=burst, l0_tail_fifo=depth)
    for k in (8, 16, 24, 40, 56, 64):
        sample = study(k=k, **cfg)
        words = 128 * int(sample['requests'])
        groups = k // 8
        tails = words if groups > 1 and groups % 2 else 0
        assert int(sample['l0_tail_sent']) == int(sample['l0_tail_enqueued']) == (tails if depth else 0)
        assert int(sample['l0_issued']) == words * (groups // 2) + (0 if depth else tails)
        assert int(sample['l0_bypasses']) == (0 if depth else tails)
        assert int(sample['local_capacity_bytes']) == 16 * (23 + depth) * 5
        assert int(sample['peak_l0_tail']) <= depth
        assert int(sample['peak_l0_order']) <= int(sample['l0_order_depth']) == (5 + depth if depth else 0)
        if k == 16 and burst == 4:
            assert int(sample['measure_l0_issued']) == 8 * int(sample['measure_cycles'])
        if k == 24 and depth == 1:
            assert int(sample['l0_tail_full']) > 0
for invalid in (dict(l0_burst=2), dict(l0_tail_fifo=1), dict(adders=24, l0_burst=0),
                dict(adders=24, l0_burst=5), dict(adders=24, l0_tail_fifo=9)):
    study(False, **invalid)

# 阶段 I。L0 槽号与物理部分和分开计，检查额外出口和顺序位的成本。
common = dict(packed, dp_reduction='raw', dp_topology='csa2', guard_bits=4, align_latency=2,
              reservation_window=6, frames_per_dp=24, tmem_mapping='xor', tmem_read_latency=2,
              tmem_write_latency=2, adders=24, l0_fifo=5, l0_burst=4, l0_tail_fifo=4,
              l1_fifo=4, l2_fifo=2)
for share in (0, 1, 2):
    for extra in (0, 1, 4):
        row = study(**common, l0_tail_share=share, l0_output_extra=extra, l0_priority=1)
        assert int(row['l0_1r1w']) == (share == 2)
        assert int(row['local_capacity_bytes']) == (23 if share else 27)*16*5
        assert int(row['output_buffer_bytes']) == 3232 + 8*extra*5
        assert int(row['peak_l0_physical']) <= 4
        assert int(row['peak_l0_order']) <= int(row['l0_order_depth']) == 9 + extra
        assert int(row['peak_l0_output']) <= 2 + extra
        assert int(row['l0_policy_control_bits']) == (136 if share else 8)
        assert int(row['l0_extra_control_bits']) == 2256 + 16*extra
        assert int(row['l0_output_control_bits']) == {0: 0, 1: 264, 4: 1032}[extra]
        assert int(row['l0_reuse_reads']) == int(row['l0_reuse_writes']) == (
            128*int(row['requests']) if share else 0)
        assert (int(row['l0_dual_access']) > 0) == (share == 2)
        if share == 1:
            assert int(row['l0_port_wait']) > 0
for invalid in (dict(l0_output_extra=5), dict(l0_priority=4), dict(l0_tail_share=3),
                dict(l0_tail_share=2, pair_latency=2), dict(l0_tail_share=1, l0_tail_fifo=5),
                dict(l0_priority=1, l0_tail_fifo=0), dict(l0_tail_share=2, pair_ports='1r1w')):
    study(False, **(common | invalid))

# 阶段 J。两个仲裁器共用一份 7 槽顺序列表，纯观测不增加调度状态。
baseline = study(**common)
for policy in range(7):
    row = study(**common, group_order=policy, front_profile=1)
    cost = 24 if policy else 0
    assert int(row['group_order_control_bits']) == cost
    assert int(row['estimated_private_control_bits']) == int(baseline['estimated_private_control_bits']) + cost
    if not policy:
        assert all(row[k] == v for k, v in baseline.items() if k != 'front_profile')
study(False, group_order=7)
study(False, front_profile=2)
study(False, group_order=1, panel_round_robin=1)

# 五档有序流。第二个请求的第二组和第四个请求的首组竞争，
# 组年龄把后续组排在已接收的命令之后。槽号复用后再检查就绪首组的次序。
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'front.csv'
    for policy in (0, 2, 5):
        cfg = dict(common, l1_fifo=1, l2_fifo=1, l0_output_extra=4)
        study(**cfg, group_order=policy, front_profile=1, mixed_k='ordered', timings=path)
        with path.open() as f:
            times = {int(row['sequence']): {k: int(v) for k, v in row.items()}
                     for row in csv.DictReader(f)}
        assert len(times) == 8 + 16 + 64
        assert times[3]['admitted'] < times[1]['last_dispatch']
        assert (times[3]['dispatch'] < times[1]['last_dispatch']) == (policy != 2)
        if policy:
            for i, t in times.items():
                for j in range(i):
                    older = times[j]
                    ready = older['seen'] + 1 if older['k'] <= 8 else older['admitted']
                    if ready <= t['dispatch']:
                        assert older['dispatch'] < t['dispatch']
        else:
            assert times[7]['admitted'] <= times[8]['dispatch'] < times[7]['dispatch']

# 阶段 K。乘法开始逐拍计位，DP 总延迟另含一拍入口寄存。
for mode, guard, width, stages in [('raw', 4, 33, [232, 280, 144, 78, 45, 38, 36]),
                                   ('fixed', 0, 84, [232, 680, 340, 172, 88, 34, 32])]:
    for cycles in (1, 2):
        cfg = dict(common, dp_topology=mode+'-csa', dp_reduction=mode, guard_bits=guard,
                   align_latency=1, csa_cycles=cycles)
        row = study(**cfg)
        expected = stages if cycles == 2 else stages[:2] + stages[3:] + [0]
        assert [int(row[f'dp_stage_{i}_bits']) for i in range(1, 8)] == expected
        assert int(row['dp_data_register_bytes']) == 2 * sum(expected)
        assert int(row['dp_total_latency']) == 6 + cycles
        assert int(row['dp_csa_bits']) == int(row['dp_cpa_bits']) == width
        assert int(row['dp_compressors']) == 112 and int(row['dp_max_compressor_layers']) == 4 // cycles
        assert int(row['partial_bits']) == 32 + guard and row['final_cpa_lanes'] == '0'

# 延迟 CPA 只在全 K 的最后一次更新后发射。每路状态和每路出口分别计费。
deferred = dict(deferred=True, operand_layout='k-slice', broadcast_metadata='ordered',
                operand_buffers=12, reservation_window=6, tmem_mapping='xor', tmem_read_latency=2,
                tmem_write_latency=2, group_order=5, align_latency=1)
for k, ports, latency, cycles in [(8, 1, 2, 1), (16, 2, 5, 2), (24, 4, 2, 1), (55, 2, 4, 2)]:
    row = study(**deferred, k=k, final_ports=ports, feedback_latency=latency, csa_cycles=cycles,
                feedback_forward=int(latency > 2))
    lanes = 4 * ports
    outputs = 128 * int(row['requests'])
    groups = (k + 7) // 8
    assert row['arithmetic_policy'] == 'fp16_deferred_rne' and row['dp_topology'] == 'fixed-csa'
    assert int(row['dp_total_latency']) == 3 + cycles
    assert int(row['dp_data_register_bytes']) == 2 * (232 + 704 + 352*(cycles-1) + 178)
    assert int(row['dp_csa_bits']) == int(row['final_cpa_bits']) == 87
    assert int(row['csa_updates']) == int(row['dp_tasks']) == groups * outputs
    assert int(row['csa_merges']) == (groups - 1) * outputs
    assert int(row['cpa_issued']) == int(row['final_issues']) == outputs
    assert int(row['measure_cpa_issued']) <= lanes * int(row['measure_cycles'])
    if k == 8:
        assert int(row['cpa_stalls']) > 0
    if k == 16:
        assert int(row['csa_forwarded']) > 0 and int(row['feedback_stalls']) > 0
    assert all(row[key] == '0' for key in ('dp_cpa_bits', 'dp_tree_adders', 'pair_stores',
                                             'pair_fifo_control_bits', 'l0_adders', 'l1_adders', 'l2_adders'))
    assert int(row['final_cpa_lanes']) == int(row['adders']) == lanes
    assert int(row['packed_local_bits']) == 16 * 10 * 178
    assert int(row['peak_local_bytes']) <= int(row['local_capacity_bytes']) == 16 * 10 * 23
    assert int(row['packed_output_bits']) == 16*2*178 + (4*lanes + 160)*36 + 1792*8
    assert int(row['output_buffer_bytes']) == 16*2*23 + (4*lanes + 160)*5 + 1792
    assert int(row['feedback_register_bits']) == 16 * (latency + 1) * 178
    assert int(row['finalizer_register_bits']) == lanes * (91 + 38 + 36)
    assert int(row['packed_adder_register_bits']) == lanes * 2 * 36
    assert int(row['padded_private_data_bits']) - int(row['packed_private_data_bits']) == (
        6*16*(10 + 2 + 1 + latency + 1) + 4*(4*lanes + 160 + 2*lanes + lanes))
    assert sum(int(v) for key, v in row.items() if key.endswith('_control_bits')
               and key != 'estimated_private_control_bits') == int(row['estimated_private_control_bits'])

# 物理状态槽与帧号解耦只增加控制，不扩充数据存储。
fixed = study(**deferred, k=16)
pooled = study(**deferred, k=16, state_slots=8, frames_per_dp=24)
assert fixed['state_slots'] == pooled['state_slots'] == '8'
assert fixed['packed_private_data_bits'] == pooled['packed_private_data_bits']
assert int(pooled['frame_descriptor_bits']) == int(fixed['frame_descriptor_bits']) + 4
assert int(pooled['frame_control_bits']) == 16 * (24 * int(pooled['frame_descriptor_bits']) + 8 + 5)
# 两项 FIFO 和两级反馈各多一位帧号，反馈还需额外传三位槽号。
assert int(pooled['feedback_control_bits']) - int(fixed['feedback_control_bits']) == 16 * (2 + 2 * 4)
assert pooled['local_frame_metadata_entries'] == '384' and pooled['local_cell_metadata_entries'] == '128'
assert fixed['state_stalls'] == fixed['measure_state_stalls'] == '0'
assert int(pooled['measure_cycles']) < int(fixed['measure_cycles'])
for invalid in (dict(l0_fifo=2), dict(pair_latency=1), dict(adders=16), dict(final_ports=3),
                dict(guard_bits=0), dict(dp_reduction='fixed'), dict(dp_topology='raw-csa'),
                dict(feedback_latency=1), dict(feedback_latency=6), dict(feedback_forward=2),
                dict(csa_cycles=0), dict(csa_cycles=3), dict(frames_per_dp=10),
                dict(state_slots=9), dict(state_slots=2)):
    study(False, **(deferred | invalid))
for invalid in (dict(feedback_latency=2), dict(feedback_forward=0), dict(state_slots=8),
                dict(csa_cycles=1), dict(dp_topology='fixed-csa', dp_reduction='raw')):
    study(False, **invalid)

# 阶段 L。用寄存级波形验证控制副本、紧凑行与压缩后两行，含 K 尾组。
def csa_events(path, layout):
    tick = 0
    signals, scopes, events = {}, [], []
    copies = negative = False
    with path.open() as stream:
        for line in stream:
            if line.startswith('$scope'):
                scopes.append(line.split()[2])
            elif line.startswith('$upscope'):
                scopes.pop()
            elif line.startswith('$var') and 'engine_0' in scopes:
                symbol, name = line.split()[3:5]
                if scopes[-1].startswith('stage_1_multiply') and name.startswith('value_'):
                    signals[symbol] = ('product', name)
                if scopes[-1].startswith('stage_2_align') and name.startswith('upper_'):
                    signals[symbol] = ('aligned', name)
                if scopes[-1] == 'pair' and scopes[-2].startswith('stage_3_reduce'):
                    signals[symbol] = ('pair', name)
            elif line.startswith('#'):
                tick = int(line[1:])
            elif line.startswith('b'):
                field, symbol = line[1:].split()
                if symbol not in signals:
                    continue
                kind, name = signals[symbol]
                value = int(field, 2)
                if kind == 'product':
                    replica, value = divmod(value, 1 << 29)
                    assert replica == (value >> 23 if layout == 'replicated' else 0)
                    copies |= bool(replica)
                elif kind == 'aligned':
                    if layout != 'full':
                        assert value < 1 << 17
                    value &= 0x1ffff
                    negative |= bool(value >> 16)
                events.append((tick, kind, name, value))
    assert copies == (layout == 'replicated') and negative
    assert any(kind == 'pair' and value for _, kind, _, value in events)
    return events


with tempfile.TemporaryDirectory() as tmp:
    waves = []
    for layout, first, second, sinks in [('full', 232, 704, 80), ('compact', 232, 656, 80),
                                         ('replicated', 280, 656, 40)]:
        path = Path(tmp) / layout
        row = study(**deferred, k=17, frames_per_dp=24, state_slots=8, trace=path,
                    csa_layout=layout, warmup_requests=1, measure_requests=2)
        assert row['csa_layout'] == layout and int(row['dp_replica_bits']) == first - 232
        assert int(row['dp_shift_max_selects']) == int(row['dp_sign_max_xors']) == sinks
        assert int(row['dp_stage_1_bits']) == first and int(row['dp_stage_2_bits']) == second
        assert int(row['dp_data_register_bytes']) == 2 * (first + second + 178)
        waves.append(csa_events(path.with_suffix('.vcd'), layout))
    assert waves[0] == waves[1] == waves[2]

study(False, **deferred, csa_layout='invalid')
study(False, csa_layout='compact')
study(False, dp_topology='raw-csa', dp_reduction='raw', align_latency=1, csa_layout='replicated')

# M 的 84 位分列切点另带 4 个分类位，87 位延迟路径只扩展切点后的重复高列。
for layout, cut in [('h31_l32', 726), ('h15_l24', 798)]:
    row = study(**deferred, k=17, frames_per_dp=24, state_slots=8, csa_layout=layout)
    assert row['csa_layout'] == layout
    assert [int(row[f'dp_stage_{i}_bits']) for i in range(1, 4)] == [408, cut+4, 178]
    assert int(row['dp_data_register_bytes']) == 2 * (408 + cut + 4 + 178)
    assert int(row['dp_compressors']) == 15 * 16 and int(row['dp_max_compressor_layers']) == 5
    assert int(row['dp_total_latency']) == 4
    study(False, **deferred, csa_layout=layout, csa_cycles=2)
    study(False, dp_topology='raw-csa', dp_reduction='raw', align_latency=1, csa_layout=layout)
