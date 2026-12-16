"""阶段 J。核对历史统计、观测透明性、逐请求等待守恒和配对尾部。"""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

from _shared import RANDOM, SEEDS, sha, write_csv

NO_CYCLE = (1 << 64) - 1


def segments(t):
    start = t['seen'] + 1
    budget, ready = t['budget'], t['admitted']
    if t['k'] <= 8:
        assert budget == ready == NO_CYCLE and not t['pending_wait'] and not t['credit_wait']
        budget = ready = start
    else:
        assert start <= budget < ready
    assert t['accepted'] < t['seen'] and ready <= t['dispatch'] < t['collected'] < t['roots']
    assert t['roots'] < t['first_issue'] < t['compute_done'] < t['retired']
    assert t['dispatch'] <= t['last_dispatch'] < t['compute_done']
    d = dict(to_eligible=start-t['accepted'], pending=t['pending_wait'], credit=t['credit_wait'],
             unchecked=budget-start-t['pending_wait']-t['credit_wait'], frame_fill=ready-budget,
             locked=t['lock_wait'], panel=t['panel_wait'], channel=t['channel_wait'],
             lost=t['dispatch']-ready-t['lock_wait']-t['panel_wait']-t['channel_wait'],
             collect=t['collected']-t['dispatch'], emit=t['roots']-t['collected'],
             broadcast=t['first_issue']-t['roots'])
    assert min(d.values()) >= 0 and sum(d.values()) == t['first_issue']-t['accepted']
    return dict(**d, to_first=sum(d.values()), issue_done=t['compute_done']-t['first_issue'],
                done_retire=t['retired']-t['compute_done'], total=t['retired']-t['accepted'],
                dispatch_span=t['last_dispatch']-t['dispatch'])


def key(r):
    return r['option'], r['case'], r['workload'], int(r['stats']['mixed_seed'])


def check_same(old, new):
    assert all(new['stats'][k] == v for k, v in old['stats'].items() if k != 'front_profile'), key(new)
    assert not old['timings'] or len(old['timings']) == len(new['timings'])
    for a, b in zip(old['timings'], new['timings']):
        assert a == {k: b[k] for k in a}, key(new)


def history(index, source):
    count = 0
    for data, table in [('results', 'summary'), ('depth', 'depth')]:
        runs = json.loads(gzip.decompress((source/(data+'.json.gz')).read_bytes()))['runs']
        with (source/(table+'.csv')).open() as f:
            for row in csv.DictReader(f):
                if row['option'] not in ('511_q6', 'H', 'ref32'):
                    continue
                old = runs[int(row['id'])]
                name = 'I0' if row['option'] == '511_q6' else row['option']+'0'
                label = 'candidate' if old['case'] == 'seeds' else old['case']
                item = name, label, old['workload'], int(row['mixed_seed'])
                if item in index:
                    check_same(old, index[item])
                    count += 1
    assert count == 98 + 2*29
    return count


def aggregates(index, names):
    for name in names:
        for workload in RANDOM:
            runs = [index[name, 'candidate', workload, seed] for seed in SEEDS]
            p99 = [int(r['stats']['measure_p99_latency']) for r in runs]
            rates = [float(r['stats']['measure_gflops']) for r in runs]
            yield dict(option=name, workload=workload, retire=mean(rates), minimum=min(rates),
                       issue=mean(r['derived']['issue_gflops'] for r in runs),
                       mean_p99=mean(p99), worst_p99=max(p99),
                       maximum=max(d['maximum'] for r in runs for d in r['details']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    out = args.directory
    source = Path(__file__).resolve().parents[2]/'docs/experiments/fp16_phase4i'
    data = json.loads(gzip.decompress((out/'results.json.gz').read_bytes()))
    runs = data['runs']
    index = {key(r): r for r in runs}
    assert len(index) == len(runs) == data['meta']['measurements']
    matched = history(index, source)
    names = list(dict.fromkeys(r['option'] for r in runs))
    profiles, pairs, checks, requests = [], [], 0, 0
    for (name, label, k, seed), r in index.items():
        if label == 'unprofiled':
            check_same(r, index[name, 'candidate', k, seed])
            checks += 1
        elif int(r['stats']['front_profile']):
            ts = r['timings']
            assert len(ts) == int(r['stats']['requests'])
            assert all(t['sequence'] == t['tag'] for t in ts)
            for t in ts:
                segments(t)
            requests += len(ts)
    assert checks == 6
    for k in ('ordered', 'all-ordered', 'tail-ordered'):
        baseline = index['I0', 'candidate', k, 2026]['timings'][512:1536]
        def slowest(window):
            return sorted(window, key=lambda t: (t['accepted']-t['retired'], t['sequence']))[:11]
        targets = slowest(baseline)
        for name in names:
            r = index[name, 'candidate', k, 2026]
            ts = r['timings']
            by_id = {t['sequence']: t for t in ts}
            window = ts[512:1536]
            own = slowest(window)
            assert segments(own[-1])['total'] == int(r['stats']['measure_p99_latency'])
            same = [by_id[t['sequence']] for t in targets]
            assert all(a['k'] == b['k'] for a, b in zip(targets, same))
            for rank, t in enumerate(same, 1):
                pairs.append(dict(option=name, workload=k, baseline_rank=rank,
                                  sequence=t['sequence'], k=t['k'], **segments(t)))
            for scope, rows in [('window', window), ('slowest', own), ('paired_I0', same)]:
                values = [segments(t) for t in rows]
                profiles.append(dict(option=name, workload=k, scope=scope, count=len(rows),
                                     **{f: mean(x[f] for x in values) for f in values[0]}))
    write_csv(out/'seeds.csv', list(aggregates(index, names)))
    write_csv(out/'front.csv', profiles)
    write_csv(out/'paired.csv', pairs)
    report = dict(checker=sha(Path(__file__)), historical_runs=matched, profile_pairs=checks,
                  profiled_requests=requests, archive=sha(out/'results.json.gz'))
    (out/'checks.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    main()
