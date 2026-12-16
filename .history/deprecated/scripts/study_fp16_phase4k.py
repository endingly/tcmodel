"""阶段 K。独立 DP8 与跨组延迟进位的单流水性能实验。"""
import argparse
import csv
import gzip
import itertools
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import fingerprint, sha, write_csv
from common.measurement import RANDOM, SEEDS, STANDARD, measure

# 固定阶段 J 的 I5 和 ref325 对照，保留命令参数顺序，便于逐条核对归档。
_REFERENCE = dict(
    dp='8', m='16', n='8', operand_buffers=12, operand_group_columns='8',
    reduction_architecture='reconfigurable', final_ports='4', clock_mhz='1500',
    memory_architecture='tmem', tmem_banks='32', tmem_ports='1r1w', tmem_mapping='xor',
    tmem_read_latency='2', tmem_write_latency='2', max_cycles='300000', contexts=7,
    frames_per_dp=24, l0_fifo=2, l1_fifo=2, l2_fifo=2, operand_group_rows=8,
    frame_admission='direct_short_k', reduction_queue=160, writeback_queue=32,
    short_entries=16, short_group_rows=16, chain_length=1, arithmetic_timing='nominal',
    l0_slots=4, l1_slots=4, l2_slots=4, pair_ports='1rw', root_layout='banked',
    write_mode='tagged', write_tags=128, tmem_mma_width=16, final_borrow_policy='group_demand',
    acks_per_lane=2, operand_layout='k-slice', broadcast_metadata='ordered', reservation_window=6,
    dp_reduction='raw', window_bits=27, align_rounding='rtz', guard_bits=4,
    dp_topology='csa2', align_latency=2)
A = dict(_REFERENCE, l0_fifo=5, l1_fifo=1, l2_fifo=1, adders=24, l0_burst=4, l0_tail_fifo=4,
         l0_priority=0, l0_tail_share=0, l0_output_extra=4, group_order=5)
B = dict(_REFERENCE, adders=32, l0_burst=1, l0_tail_fifo=0, group_order=5)
C = dict(A, dp_topology='raw-csa', align_latency=1, csa_cycles=1)
D = dict(C, dp_topology='fixed-csa', dp_reduction='fixed', guard_bits=0)
for key in ('window_bits', 'align_rounding'):
    del D[key]
E = {k: v for k, v in D.items() if not k.startswith(('l0_', 'l1_', 'l2_', 'pair_'))
     and k not in ('adders', 'final_borrow_policy', 'dp_reduction', 'dp_topology', 'guard_bits')}
E.update(reduction_architecture='deferred-cpa', frames_per_dp=8, final_ports=4,
         feedback_latency=2, feedback_forward=0, max_cycles=1000000)
F = dict(E, frames_per_dp=24, state_slots=8)
OPTIONS = dict(A=A, B=B, C=C, D=D, E=E, F=F)
ORDERED = ('ordered', 'all-ordered', 'tail-ordered')
PROBES = (8, 16, 24, 40, 64, *RANDOM)
COUNTERS = ('csa_merges', 'csa_updates', 'csa_forwarded', 'state_stalls', 'feedback_stalls',
            'cpa_stalls', 'cpa_issued')

# 改动前以阶段 J 归档中同一 SHA-256 的程序记录默认 DP8 的拍数与完整时序 CSV 指纹。
OLD_MMA = 'f66887d2608f42574066ae7a7adc9f22594f61379ccbc9102dfc08338dd682e8'
DEFAULT = {
    8: (1738, 309, 79, '5ddd48b7b5c526f473406d9e85c363110067fa312d1a86e65bb108f246c23fd8'),
    16: (3117, 579, 165, '03b08b180e8a7f3737bc1b370a14e579bf198da2c35b7264316da36056574cf5'),
    64: (9269, 1668, 416, 'b127d0364a938d8f68ae83f184a6e4f51b7a7ed52cf67656299864b6127978f7'),
}


def defaults(exe):
    for k, expected in DEFAULT.items():
        args = [str(exe), '--dp', '8', '--m', '16', '--n', '8', '--k', str(k),
                '--warmup-requests', '8', '--measure-requests', '16', '--clock-mhz', '1500']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'timings.csv'
            out = subprocess.run([*args, '--timings', str(path)], capture_output=True, text=True,
                                 check=True, timeout=120)
            s = next(csv.DictReader(out.stdout.splitlines()))
            digest = sha(path)
        assert s['architecture_profile'] == 'tc128-dplocal-v5' and s['dp_topology'] == 'binary'
        assert s['dp_total_latency'] == '5' and s['partial_bits'] == '32'
        assert (int(s['batch_cycles']), int(s['measure_cycles']),
                int(s['measure_p99_latency']), digest) == expected
        yield dict(command=args, stats=s, timings_sha256=digest)


def cases():
    # 先测短窗。每类敏感性实验同时保留完全同窗的对照组。
    for name, cfg in OPTIONS.items():
        for k in range(1, 65):
            yield name, 'full_k', k, 64, cfg
        for k in (8, 17, 40, 56, 64):
            yield name, 'chain', k, 256, dict(cfg, chain_length=16)
    for name in ('C', 'D', 'E', 'F'):
        for cycles, k in itertools.product((1, 2), PROBES):
            yield name, 'csa', k, 128, dict(OPTIONS[name], csa_cycles=cycles)
    for name, cfg in [('E', E), ('F', F)]:
        for latency, forward, k in itertools.product((2, 3, 4, 5), (0, 1), PROBES[1:]):
            if (latency, forward) != (2, 0):  # 同窗基线已在 csa 组测量
                yield name, 'feedback', k, 128, dict(cfg, feedback_latency=latency,
                                                     feedback_forward=forward)
        for ports, k in itertools.product((1, 2), PROBES):
            yield name, 'ports', k, 128, dict(cfg, final_ports=ports)
    for slots, k in itertools.product((4, 6), PROBES[1:]):
        yield 'F', 'slots', k, 128, dict(F, state_slots=slots)
    for name, cfg in OPTIONS.items():
        for k in STANDARD:
            yield name, 'candidate', k, 1024, dict(cfg, front_profile=int(isinstance(k, str)))
        for seed, k in itertools.product(SEEDS[1:], RANDOM):
            yield name, 'candidate', k, 1024, dict(cfg, mixed_seed=seed, front_profile=1)
    for name, cfg in OPTIONS.items():
        for k in ORDERED:
            yield name, 'windows', k, 4096, dict(cfg, front_profile=0)


def run(exe, case):
    name, label, k, n, cfg = case
    try:
        r = measure(exe, ('candidate' if label == 'windows' else label, k, n, cfg))
        r.update(option=name, case=label)
        s = r['stats']
        assert int(s['group_order']) == 5 and int(s['front_profile']) == cfg.get('front_profile', 0)
        assert int(s['partial_bits']) == (32 if name == 'D' else 36)
        base = dict(A=10, B=10, C=7, D=7, E=4, F=4)[name]
        assert int(s['dp_total_latency']) == base + cfg.get('csa_cycles', 1) - 1
        if r['timings']:
            w = r['timings'][n//2:n+n//2]
            lat = sorted(t['retired']-t['accepted'] for t in w)
            assert lat[(99*n-1)//100] == int(s['measure_p99_latency'])
        return r
    except Exception as error:
        raise RuntimeError(case) from error


def hashes(exe):
    return dict(sources=fingerprint(), mma=sha(exe), script=sha(Path(__file__)), old_mma=OLD_MMA,
                helpers={name: sha(Path(__file__).parent/'common'/name)
                         for name in ('__init__.py', 'experiment.py', 'measurement.py')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--smoke', action='store_true', help='仅执行各项短测，不生成归档')
    args = parser.parse_args()
    exe = args.build_dir.resolve()/'model/cmodel/mma_study'
    out = args.output_dir
    meta, original = hashes(exe), list(defaults(exe))
    fields = '''group_order front_profile reduction_architecture dp_topology csa_cycles dp_total_latency
                dp_data_register_bytes dp_csa_bits dp_cpa_bits partial_bits adders final_ports_per_cluster
                final_cpa_lanes final_cpa_bits feedback_latency feedback_forward frames_per_dp state_slots
                local_word_bits deferred_fifo feedback_register_bits finalizer_register_bits
                chain_length mixed_seed measure_requests measure_cycles measure_gflops
                measure_mean_latency measure_p95_latency measure_p99_latency measure_dp_stalls
                measure_frame_credit_wait measure_short_full measure_output_stalls
                measure_root_stalls measure_tmem_response_stalls
                measure_scheduler_frame_wait measure_scheduler_panel_wait measure_scheduler_channel_wait
                measure_l0_input_blocked measure_l0_output_blocked measure_tmem_conflicts
                measure_root_bank_full measure_root_response_conflicts measure_ack_conflicts
                local_capacity_bytes output_buffer_bytes packed_private_data_bits private_data_bytes
                estimated_private_control_bits'''.split() + ['measure_'+k for k in COUNTERS]
    tasks = list(cases())
    if args.smoke:
        probes = {}
        for name, label, k, _, cfg in tasks:
            key = (name, label, cfg.get('csa_cycles'), cfg['final_ports'], cfg.get('state_slots'),
                   cfg.get('feedback_latency'), cfg.get('feedback_forward'))
            if label == 'candidate' and k != 'ordered':
                continue
            probes.setdefault(key, (name, label, k, 32 if label == 'chain' else 16, cfg))
        tasks = list(probes.values())
    runs, rows, latency = [], [], []
    with ThreadPoolExecutor(args.jobs) as pool:
        for i, r in enumerate(pool.map(lambda t: run(exe, t), tasks)):
            info = dict(id=i, option=r['option'], case=r['case'], workload=r['workload'])
            rows.append(dict(**info, **{k: r['stats'][k] for k in fields}, **r['derived']))
            latency.extend(dict(**info, **d) for d in r['details'])
            runs.append(r)
            if (i+1) % 20 == 0 or i+1 == len(tasks):
                print(i+1, len(tasks), r['option'], r['case'], flush=True)
    if args.smoke:
        return
    assert meta == hashes(exe)
    meta['measurements'] = len(runs)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'summary.csv', rows)
    write_csv(out/'latency.csv', latency)
    (out/'provenance.json').write_text(json.dumps(meta, indent=2)+'\n')
    raw = dict(meta=meta, defaults=original, runs=runs)
    (out/'results.json.gz').write_bytes(gzip.compress(json.dumps(raw).encode(), compresslevel=6, mtime=0))


if __name__ == '__main__':
    main()
