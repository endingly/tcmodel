"""Check direct bank competition separately from queuing and other partitions."""
import csv
import subprocess
import sys


def run(*args, reject=False, policy='tile', width='4'):
    cmd = [sys.argv[1], '--dp', 'fp16-k16', '--root-layout', 'k16-banked',
           '--reduction-queue', '64', '--warmup-requests', '16', '--measure-requests', '32',
           '--chain-length', '8', '--chain-interleave', width, '--chain-policy', policy, *args]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if reject:
        assert r.returncode
        return
    assert r.returncode == 0, r.stderr
    s = next(csv.DictReader(r.stdout.splitlines()))
    assert int(s['tmem_reads']) + int(s['d_forward_hits']) == int(s['tmem_writes']) == 112*128
    assert int(s['measure_tmem_conflicts']) == int(s['measure_tmem_mma_wait']) + int(s['measure_tmem_peer_wait'])
    assert int(s['tile_releases']) == 112*14 and int(s['chain_overlap']) > 0
    assert int(s['tmem_allocated_bytes']) == 0
    return s


for mode in ('1rw', '1r1w'):
    base = run('--tmem-ports', mode)
    far = run('--tmem-ports', mode, '--peer-words', '32', '--peer-partition', '1')
    near = run('--tmem-ports', mode, '--peer-words', '32')
    for key in ('measure_cycles', 'measure_useful_products', 'measure_tmem_mma_wait', 'measure_p99_latency'):
        assert base[key] == far[key]
    assert int(far['measure_peer_reads']) and int(far['measure_peer_writes'])
    assert int(far['measure_tmem_mma_lost']) == int(far['measure_tmem_peer_lost']) == 0
    assert int(near['measure_tmem_peer_lost']) > 0
    ticks = int(near['measure_cycles'])
    reads = int(near['measure_tmem_reads']) + int(near['measure_peer_reads'])
    writes = int(near['measure_tmem_writes']) + int(near['measure_peer_writes'])
    assert max(reads, writes) <= ticks*32
    if mode == '1rw':
        assert reads + writes <= ticks*32 and int(near['measure_tmem_mma_lost']) > 0

# A C response and a cache hit can target the same bank. Only one C write is legal.
forward = run(policy='tile-forward', width='1')
assert int(forward['d_forward_hits']) > 0 and int(forward['d_forward_fallback']) > 0
run('--peer-partition', '4', reject=True)
run('--peer-lanes', '0', reject=True)
run('--peer-start','4','--peer-lanes','4',reject=True)
run('--reduction-queue', '240', policy='tile-forward', reject=True)

# Split the same 128 entries. With return contention every DP issue slot is still accounted for.
for policy in ('fifo', 'staged', 'window', 'banked'):
    for chain in ('tile', 'tile-forward'):
        row = run('--c-return', policy, '--tmem-ports', '1rw', '--peer-words', '8',
                  '--peer-start', '27', policy=chain, width='1' if chain == 'tile-forward' else '4')
        assert row['c_return'] == policy and int(row['root_c_returns_per_bank']) == 1
        assert int(row['c_response_fifo_depth']) + int(row['c_return_slots']) == 128
        assert int(row['c_return_buffered']) == (0 if policy == 'fifo' else int(row['tmem_reads']))
        assert row['c_return_commits'] == row['tmem_reads']
        cycles = int(row['measure_cycles'])
        assert int(row['measure_c_return_commits']) <= 8*cycles
        reasons = ('tasks', 'stalls', 'no_join', 'incomplete', 'no_grant', 'event_blocked')
        assert sum(int(row['measure_dp_' + k]) for k in reasons) == 8*cycles
        if policy == 'window' and chain == 'tile':
            assert int(row['c_return_bypasses']) > 0
run('--c-return', 'window', '--tmem-mma-width', '8', reject=True)
run('--c-return', 'banked', '--root-layout', 'banked', reject=True)
run('--c-return', 'unknown', reject=True)
