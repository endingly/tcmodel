"""Compare real arithmetic and memory timing with the earlier FP16 delay-only sweep."""
import csv
from pathlib import Path
import subprocess
import sys

archive = Path(__file__).resolve().parents[1]/'docs/experiments/accumulate/schedule.csv'
jobs = [r for r in csv.DictReader(archive.read_text().splitlines()) if r['latency'] == '12']
data = ''.join('{m} {n} {steps} {mode} {delay}\n'.format(**job) for job in jobs)
out = subprocess.check_output([sys.argv[1], '4'], input=data, text=True)
rows = list(csv.DictReader(out.splitlines()))
if len(jobs) != 120 or sum(int(j['steps']) for j in jobs) != len(rows):
    raise AssertionError('incomplete stream trace')
i = 0
for j in jobs:
    first = rows[i]
    i += int(j['steps'])
    last = rows[i-1]
    for field in ('first', 'last', 'ack', 'response', 'gaps'):
        value = (first if field == 'first' else last)[field]
        if j[field] != value:
            raise AssertionError((j, field, value))
print('120 real SM streams match the 12-cycle schedule')
