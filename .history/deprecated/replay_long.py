"""Re-run the previous eight-pipeline control/long case from a separate build."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('build', type=Path, help='CMake binary directory for this snapshot')
build = parser.parse_args().build.resolve()
exe = build / 'model/cmodel/tcgen05_chain_head_study'
table = root / 'docs/experiments/ab_transport/sweep.csv'
with table.open(newline='') as f:
    expected, = (row for row in csv.DictReader(f) if
                 (row['group'], row['name'], row['mode']) == ('control', 'long', 'cast'))

trace = build / 'old-long.trace'
output = build / 'old-long.csv'
with output.open('wb') as f:
    subprocess.run([exe, '128', '256', '1', '32', 'auto', 'none', '0', 'mainline', '0',
                    trace, 'none', '2,3,3,16,4,4', 'cast'], stdout=f, check=True)
with output.open(newline='') as f:
    actual, = csv.DictReader(f)
diff = [key for key in actual if actual[key] != expected.get(key)]
if len(actual) != 297 or diff:
    raise SystemExit(f'Unexpected output ({len(actual)} fields), differences: {diff}')
digest = sha256(trace.read_bytes()).hexdigest()
if digest != expected['trace_sha256']:
    raise SystemExit(f'Unexpected trace SHA256 {digest}')
print(f"PASS ({len(actual)} fields) window={expected['cycles']} whole={actual['cycles_all']} sha256={digest}")
