"""阶段 B.5 单流水线容量、端口及延迟对照实验。"""
import argparse
import gzip
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _shared import fingerprint, run, sha, write_csv
from study_fp16_phase4b import BASE

A = {key[2:].replace('-', '_'): value for key, value in zip(BASE[::2], BASE[1::2])}
A.update(contexts=6, frames_per_dp=20, l0_fifo=2, l1_fifo=1, l2_fifo=1, operand_group_rows=8,
         frame_admission='direct_short_k', reduction_queue=160, writeback_queue=96,
         short_entries=12, short_group_rows=16, chain_length=1)
B = dict(A, arithmetic_timing='nominal')
C = dict(B, l0_slots=8, l1_slots=8, l2_slots=8, l1_fifo=3, l2_fifo=3)
D = dict(C, pair_ports='1rw')
E = dict(D, root_layout='banked')
F = dict(E, write_mode='tagged', write_tags=128, writeback_queue=32)
G = dict(F, tmem_mma_width=16)
H = dict(G, final_borrow_policy='group_demand')
I = dict(H, contexts=7, short_entries=16)
PICK = dict(I, frames_per_dp=22, acks_per_lane=2)
STANDARD = (*range(8, 65, 8), 'ordered', 'random')


def cases():
    steps = dict(A=A, B=B, C=C, D=D, cluster=dict(D, root_layout='cluster'), E=E,
                 F=F, G=G, H=H, I=I, candidate_short=PICK)
    for label, cfg in steps.items():
        for k in (8, 16, 24, 40, 64, 'ordered', 'random'):
            yield label, k, 128, cfg
    depths = [(n, n, n) for n in (4, 6, 8, 10, 12)] + [(8, 6, 4), (12, 8, 6)]
    for (a, b, c), ports, latency, k in itertools.product(depths, ('1rw', '1r1w'), (1, 2), (40, 64)):
        yield 'pair', k, 128, dict(PICK, l0_slots=a, l1_slots=b, l2_slots=c,
                                   pair_ports=ports, pair_latency=latency)
    for banks, width, q, r, w in itertools.product((16, 32), (8, 16, 32), (32, 64, 128),
                                                   (1, 2, 4), (1, 2, 4)):
        if width <= banks:
            yield 'tmem', 8, 128, dict(PICK, tmem_banks=banks, tmem_mma_width=width,
                                      tmem_pending=q, tmem_read_latency=r, tmem_write_latency=w)
    for label, cfg in [('legacy', A), ('nominal', B), ('conservative', dict(PICK, arithmetic_timing='conservative')),
                       ('optimistic', dict(PICK, arithmetic_timing='optimistic'))]:
        for k in STANDARD:
            yield label, k, 1024, cfg
    for frames, acks in itertools.product((20, 22, 24), (1, 2)):
        yield 'ack', 16, 1024, dict(I, frames_per_dp=frames, acks_per_lane=acks)
    for k in (8, 16, 24, 64, 'ordered', 'random'):
        yield 'no_g3', k, 1024, dict(PICK, final_borrow_policy='legacy')
    for k in (8, 64):
        yield 'chain', k, 1024, dict(PICK, chain_length=16)
    for k in (*range(1, 65), 'ordered', 'random', 'all-ordered', 'all-random'):
        yield 'candidate', k, 1024, PICK
    for k in (*STANDARD, 'all-ordered', 'all-random', 55, 57):
        yield 'compact_pair', k, 1024, dict(PICK, l0_slots=4, l1_slots=4, l2_slots=4)
        yield 'compact_tmem', k, 1024, dict(PICK, tmem_banks=16, tmem_pending=64)
    for frames in (24, 26, 28):
        yield 'slow_frame', 16, 1024, dict(PICK, frames_per_dp=frames, arithmetic_timing='conservative')
    for k in (55, 56, 57):
        yield 'layout_probe', k, 1024, dict(PICK, operand_layout='row-major')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('executable', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    exe = args.executable.resolve()
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)

    def hashes():
        return dict(sources=fingerprint(), script=sha(Path(__file__)), mma=sha(exe),
                    helpers={s: sha(Path(__file__).with_name('study_fp16_phase' + s + '.py'))
                             for s in ('4', '4b')})

    meta = hashes()
    results = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for result in pool.map(lambda case: run(exe, case), cases()):
            results.append(result)
            if len(results) % 25 == 0:
                print(len(results), result['case'], result['workload'], flush=True)
    if meta != hashes():
        raise RuntimeError('实验期间源文件或程序已改变')
    meta.update(measurements=len(results))
    fields = ('''contexts frames_per_dp short_entries_per_dp operand_layout mul_latency dp_add_latency add_latency
        l0_slots l1_slots l2_slots pair_ports pair_latency root_layout write_mode write_tags acks_per_lane
        final_borrow_policy tmem_banks tmem_mma_width tmem_pending tmem_read_latency tmem_write_latency
        chain_length measure_requests measure_cycles measure_gflops batch_gflops measure_useful_products
        measure_dp_tasks measure_mean_latency measure_p95_latency measure_p99_latency
        measure_frame_credit_wait measure_scheduler_frame_wait measure_scheduler_panel_wait
        measure_bank_conflicts measure_root_table_full measure_root_credit_blocked measure_root_bank_full
        measure_root_read_conflicts measure_root_response_conflicts measure_root_select_conflicts
        measure_pair_wait_cycles measure_ack_conflicts measure_tag_wait measure_write_fifo_full
        measure_g3_l2_borrowed measure_tmem_conflicts measure_tmem_read_utilization
        measure_tmem_write_utilization measure_tmem_chain_wait peak_write_tags peak_write_fifo
        peak_root_bank peak_local_data_words l0_peak_cells_per_dp l1_peak_cells_per_dp l2_peak_cells_per_dp
        peak_tmem_pending peak_tmem_bytes local_capacity_bytes output_buffer_bytes private_data_bytes
        estimated_private_control_bits''').split()
    summary, details, resources = [], [], []
    for i, result in enumerate(results):
        info = dict(id=i, case=result['case'], workload=result['workload'])
        s = result['stats']
        cycles = int(s['measure_cycles'])
        summary.append(dict(**info, **{k: s[k] for k in fields},
                            issue_gflops=3*int(s['measure_useful_products'])/cycles,
                            dp_utilization=int(s['measure_dp_tasks'])/(16*cycles)))
        details.extend(dict(**info, **d) for d in result['details'])
        keys = list(s)
        budget = keys[keys.index('dp_join_bytes'):keys.index('ab_client_control_bound_bits')+1]
        resources.append(dict(**info, **{k: s[k] for k in budget + [
            'local_capacity_bytes', 'output_buffer_bytes', 'operand_data_bytes',
            'broadcast_node_data_bytes', 'broadcast_channel_data_bytes',
            'dp_data_register_bytes', 'adder_data_register_bytes']}))
    write_csv(directory / 'summary.csv', summary)
    write_csv(directory / 'latency.csv', details)
    write_csv(directory / 'resources.csv', resources)
    (directory / 'provenance.json').write_text(json.dumps(meta, indent=2) + '\n')
    (directory / 'results.json.gz').write_bytes(gzip.compress(json.dumps(
        dict(meta=meta, runs=results)).encode(), mtime=0))
    print(meta)


if __name__ == '__main__':
    main()
