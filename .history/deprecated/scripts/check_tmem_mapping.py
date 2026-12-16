"""Reproduce the root9 confirmation and vary TMEM column offsets and two-cycle bursts."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from common.measurement import run
from study_fp16_root9 import measure


def jobs():
    # With 32 banks and XOR(2), the original write offset 8 hits the same bank as the read.
    for ports in ('1rw', '1r1w'):
        for shift in (2, 3):
            for arb in (('source', 'direction') if ports == '1rw' else ('source',)):
                for col, seed in ((8, 0), (1, 0), (1, 2026)):
                    for start in range(32):
                        yield ports, shift, arb, col, seed, 8, start, 0, 256
                # Long runs on interleaved chains, including off-peak and overload.
                for rate in (6, 8, 12):
                    for seed in (42, 1729):
                        for start in (0, 15, 27):
                            yield ports, shift, arb, 1, seed, rate, start, 4, 1024


def audit(exe, job):
    ports, shift, arb, col, seed, rate, start, width, count = job
    cfg = dict(dp='fp16-root9', m=16, n=8, front_profile=1, clock_mhz=1500,
               chain_length=8 if width else 1, tmem_ports=ports, tmem_xor_shift=shift,
               tmem_arb=arb, peer_write_column=col, peer_jitter_seed=seed,
               peer_words=rate, peer_start=start)
    if width:
        cfg['chain_interleave'] = width
    s = run(exe, ('audit', 16, count, cfg))['stats']
    for key in ('tmem_ports', 'tmem_xor_shift', 'tmem_arb', 'peer_write_column',
                'peer_jitter_seed', 'peer_words', 'peer_start'):
        assert s[key] == str(cfg[key]), (job, key)
    assert s['tmem_mapping'] == 'xor' and s['tmem_banks'] == '32'
    assert s['fixed_cpa'] == '1' and s['root_depth'] == '9' and s['root_c_returns_per_bank'] == '2'
    assert s['tmem_reads'] == s['c_return_commits'] == s['tmem_writes'] == s['tag_acks']
    keys = ('cycles dp_tasks dp_no_join dp_incomplete dp_no_grant dp_event_blocked dp_stalls '
            'tmem_reads tmem_writes peer_reads peer_writes tmem_mma_wait tmem_peer_wait '
            'tmem_mma_lost tmem_peer_lost root_bank_full root_write_conflicts '
            'root_response_conflicts root_c_second_writes')
    v = {key: int(s['measure_' + key]) for key in keys.split()}
    ticks = v['cycles']
    assert sum(x for key, x in v.items() if key.startswith('dp_')) == 8*ticks
    assert int(s['measure_useful_products']) == 16*v['dp_tasks']
    assert v['root_write_conflicts'] == 0
    totals = []
    for suffix in ('reads', 'writes'):
        mma, peer = v['tmem_' + suffix], v['peer_' + suffix]
        assert 0 < mma <= 16*ticks and 0 < peer <= 32*ticks
        totals.append(mma + peer)
    assert max(totals) <= 32*ticks and (ports == '1r1w' or sum(totals) <= 32*ticks)
    return dict(ports=ports, shift=shift, arb=arb, column=col, seed=seed, rate=rate, start=start,
                interleave=width, n=count, issue=round(48*v['dp_tasks']/ticks, 6),
                retire=s['measure_gflops'], p99=s['measure_p99_latency'], **v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT/'out/tmem_mapping_audit/extra')
    parser.add_argument('--jobs', type=int, default=12)
    args = parser.parse_args()
    exe, out = args.exe.resolve(), args.out
    out.mkdir(parents=True, exist_ok=True)
    ref = ROOT/'docs/experiments/fp16_pipeline/root9/confirmation.csv'
    replay = [('replay', 0, i, q, dict(tmem_arb=a, tmem_xor_shift=x))
              for a in ('source', 'direction') for x in (2, 3)
              for q in (6, 12) for i in (0, 15, 27)]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda j: measure(exe, j, False)[0], replay))
        write_csv(out/'confirmation.csv', rows)
        assert (out/'confirmation.csv').read_bytes() == ref.read_bytes()
        samples = []
        for row in pool.map(lambda j: audit(exe, j), jobs()):
            samples.append(row)
            if len(samples) % 100 == 0:
                print(len(samples), flush=True)
    results = out/'offsets.csv'
    write_csv(results, samples)
    sources = [ROOT/'scripts'/p for p in ('check_tmem_mapping.py', 'study_fp16_root9.py',
                                         'common/experiment.py', 'common/measurement.py')]
    manifest = dict(cases=len(samples), confirmation_cases=len(rows), source_sha256=fingerprint(*sources),
                    binary_sha256=sha(exe), results_sha256=sha(results), confirmation_sha256=sha(ref),
                    shape=[16, 8, 16], clock_mhz=1500, warmup='n/2', tail=64)
    (out/'offsets.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(len(samples), 'verified')


if __name__ == '__main__':
    main()
