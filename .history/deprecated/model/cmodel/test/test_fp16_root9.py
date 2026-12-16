"""Check preset overrides, backpressure, per-bank accounting and invalid combinations."""
import csv
import subprocess
import sys


def run(*options, reject=False, profile='fp16-root9'):
    cmd = [sys.argv[1], '--dp', profile, '--warmup-requests', '32', '--measure-requests', '64',
           '--peer-words', '8', '--peer-start', '27', *options]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if reject:
        assert result.returncode != 0 and '错误' in result.stderr, cmd
        return
    assert result.returncode == 0, result.stderr
    s = next(csv.DictReader(result.stdout.splitlines()))
    assert int(s['tmem_allocated_bytes']) == 0
    assert s['c_return_commits'] == s['tmem_reads'] == s['tmem_writes'] == s['tag_acks']
    assert int(s['root_stalls']) == int(s['root_bank_full']) + int(s['root_write_conflicts'])
    if s['fixed_cpa'] == '1':
        assert s['root_write_conflicts'] == '0'
    return s


shared = ['--tmem-ports', '1rw']
a = run(*shared)
assert (a['root_banks'], a['root_depth'], a['c_return'], a['chain_policy'],
        a['fixed_cpa'], a['root_c_returns_per_bank']) == ('8', '9', 'fifo', 'tile', '1', '2')
assert int(a['root_c_second_writes']) > 0
assert int(a['measure_dp_tasks']) == 8*int(a['measure_cycles'])
b = run(*shared, '--chain-policy', 'tile', '--root-layout', 'k16-banked', '--fixed-cpa', '1',
        '--root-c-writes', '2', '--reduction-queue', '72', profile='fp16-k16')
assert a == b
old = run(*shared, profile='fp16-k16')
assert old['fixed_cpa'] == old['root_c_second_writes'] == '0'
assert old['root_c_returns_per_bank'] == '1' and old['chain_policy'] == 'command'
for policy in ('fifo', 'staged', 'window', 'banked'):
    for ports in ('1', '2'):
        s = run(*shared, '--c-return', policy, '--root-c-writes', ports, '--tmem-arb', 'direction')
        assert int(s['c_return_buffered']) == (0 if policy == 'fifo' else int(s['tmem_reads']))
        assert (int(s['root_c_second_writes']) > 0) == (ports == '2')
for args in (['--fixed-cpa', '2'], ['--cpa-ports', '1'], ['--root-c-writes', '0'],
             ['--root-c-writes', '3'], ['--root-layout', 'banked'], ['--tmem-xor-shift', '5'],
             ['--tmem-arb', 'direction'], ['--tmem-arb', 'other'],
             ['--tmem-mapping', 'lane', '--tmem-xor-shift', '1']):
    run(*args, reject=True)


# Compare the active default with explicit config. Separate column offsets and burst timing.
assert (a['tmem_mapping'], a['tmem_xor_shift'], a['tmem_arb']) == ('xor', '2', 'source')
assert a == run(*shared, '--tmem-mapping', 'xor', '--tmem-xor-shift', '2', '--tmem-arb', 'source',
                '--peer-write-column', '8', '--peer-jitter-seed', '0')
assert run(*shared, '--tmem-mapping', 'lane')['tmem_mapping'] == 'lane'
burst = (*shared, '--peer-write-column', '1', '--peer-jitter-seed', '42')
sample = run(*burst)
assert sample == run(*burst)
assert sample['peer_write_column'] == '1' and sample['peer_jitter_seed'] == '42'
assert sample['measure_peer_reads'] != '0' and sample['measure_peer_writes'] != '0'
for args in (['--peer-write-column', '0'], ['--peer-write-column', '32'],
             ['--peer-jitter-seed', '4294967296'], ['--peer-words', '17', '--peer-jitter-seed', '1'],
             ['--tmem-mapping', 'lane', '--tmem-xor-shift', '2']):
    run(*args, reject=True)
