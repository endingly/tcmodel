"""Check the recorded timing, register and numerical evidence without running synthesis."""
import csv
from pathlib import Path

data = Path(__file__).resolve().parents[3] / 'docs/experiments/dp16_lza'


def read(name):
    with (data / f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


flops = {'base': 335, 'A': 304, 'C': 132, 'old7': 297, 'old6': 208, 'direct_no_lza': 125}
latency = {'base': 10, 'A': 9, 'C': 8, 'old7': 9, 'old6': 8, 'direct_no_lza': 8}
mapped = read('synth')
assert len(mapped) == 10
for r in mapped:
    name = r['mode']
    ff = flops[name]
    assert sum(int(r[x+'_ff']) for x in ('s4', 'cpa', 'predict', 'norm', 'root')) == ff
    assert int(r['tail_ff']) == ff and int(r['tail_ff_x8']) == 8*ff
    assert int(r['saved_ff_x8']) == 8*(335-ff)
    if r['pgk'] == 'flat':
        assert int(r['with_control_x8']) == 8*ff + 14*(latency[name]-6)
    assert float(r['slack_ps']) == min(float(r[x]) for x in r if x.endswith('_ps')
                                         and x != 'slack_ps' and r[x])

groups = {}
for r in read('cycles'):
    key = tuple(r[x] for x in ('m', 'n', 'k', 'load', 'pressure'))
    group = groups.setdefault(key, {})
    name = r['mode']
    assert name not in group
    group[name] = r
    m, n, k, load, pressure = map(int, key)
    assert int(r['batches']) == m*n*k//128
    assert int(r['last_result']) - int(r['last']) == int(r['latency']) == latency[name]
    if not pressure and (m, n) == (16, 16):
        assert int(r['last'])-int(r['first'])+1 == int(r['batches'])
        assert int(r['ack_cycles']) == int(r['last_result'])+7
        assert int(r['intervals']) == int(r['batches'])-5
assert len(groups) == 20
for g in groups.values():
    assert set(g) == set(flops)
    for a, b in [('A', 'old7'), ('C', 'old6'), ('C', 'direct_no_lza')]:
        assert all(g[a][key] == g[b][key] for key in g[a] if key not in ('mode', 'transitions'))

pred = read('predictions')
assert sum(int(r['count']) for r in pred) == 102067
for r in pred:
    if r['sign'] in ('0', '1'):
        assert -1 <= int(r['real'])-int(r['predicted']) == int(r['correction']) <= int(r['sign'])
proof = read('proof')
assert sum(int(r['pairs']) for r in proof) == 1 << 170
print('PASS: 10 maps, 120 pipeline runs, 102067 root vectors and 2^170 weighted pairs')
