"""Check the monitor actually ran for every enabled pipe of every batch."""
import csv
from itertools import product
import subprocess
import sys

cases = list(product((64, 128), (8, 64, 128, 192, 256), (1, 8),
                     (('continuous', 0), ('overwrite', 0), ('hold', 400),
                      ('late', 170), ('burst', 720), ('write', 0))))
data = ''.join(f'{m} {n} {steps} {mode} {delay}\n' for m, n, steps, (mode, delay) in cases)
result = subprocess.run([sys.argv[1], '4'], input=data, text=True, capture_output=True)
if result.returncode:
    raise RuntimeError(result.stderr)
rows = list(csv.DictReader(result.stdout.splitlines()))
if len(rows) != sum(steps for _, _, steps, _ in cases):
    raise ValueError('missing stream steps')
heads = sum((m//4)*steps for m, _, steps, _ in cases)
batches = sum((m//4)*(n//2)*steps for m, n, steps, _ in cases)
if f'S0_CHECK {heads} {batches} {batches}' not in result.stderr.splitlines():
    raise ValueError(result.stderr)
anchor = [row for row in rows if row['m'] == '128' and row['n'] == '256'
          and row['steps'] == '8' and row['mode'] == 'continuous']
if (anchor[0]['first'], anchor[-1]['last'], anchor[-1]['ack']) != ('40', '1063', '1080'):
    raise ValueError(anchor)
print(f'{len(cases)} streams, {heads} heads, {batches} S1 batches, {128*batches} products')
