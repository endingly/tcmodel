"""Compare the UE4M3 virtual-grid probe with its archived coverage."""
import argparse
import csv
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument('binary', type=Path)
p.add_argument('--save', action='store_true')
args = p.parse_args()
data = subprocess.check_output([args.binary], text=True)
rows = list(csv.DictReader(data.splitlines()))
if [int(r['points']) for r in rows] != [16384, 11, 16320, 4096] or any(int(r['diff']) for r in rows):
    raise AssertionError('incomplete UE4M3 coverage')
path = Path(__file__).resolve().parents[1] / 'docs/experiments/ue4_math/grid.csv'
if args.save:
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(data)
elif data != path.read_text():
    raise AssertionError('UE4M3 coverage drift')
print(data, end='')
