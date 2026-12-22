"""Replay D.2-A and compare the calendar and TMEM contention with D.1."""

import argparse
import csv
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'docs/experiments'
DEST = ROOT / 'ue4_sm'


def baseline(name):
    return (ROOT / 'r78_sm' / (name + '.csv')).read_text().splitlines()


def replay(binary):
    peaks = baseline('peaks')
    intervals = baseline('interval')
    stress = baseline('stress')
    warp = baseline('warp')
    tables = {
        'timing': ['pattern,' + peaks[0] + ',' + intervals[0].split(',', 2)[2]],
        'stress': stress[:1],
        'warp': warp[:1],
        'coverage': [baseline('coverage')[0]],
        'invalid': ['side,tick,partition_fires'],
    }
    for arg in ('0', '1', '2', '3', '4', '8', 'invalid-a', 'invalid-b'):
        pending = None
        output = subprocess.check_output([binary, arg], text=True)
        for key, *row in csv.reader(output.splitlines()):
            data = ','.join(row)
            if key == 'peak':
                if pending or arg != '4':
                    raise ValueError(row)
                pending = data
                continue
            if key == 'interval':
                if not pending:
                    raise ValueError(row)
                i = len(tables['timing']) - 1
                if (
                    row[0] != ('4', '84', '4884')[i // 3]
                    or pending != peaks[1 + i % 3]
                    or ','.join(row[1:]) != intervals[1 + i % 3]
                ):
                    raise AssertionError(('D.1 calendar drift', pending, row))
                tables['timing'].append(','.join([row[0], pending, *row[3:]]))
                pending = None
                continue
            if key in ('depth', 'stress') and row[0] != arg:
                raise AssertionError((arg, row))
            if key == 'invalid' and arg != 'invalid-' + row[0]:
                raise AssertionError((arg, row))
            tables['coverage' if key == 'depth' else key].append(data)
        if pending:
            raise ValueError('missing interval')
    if tables['stress'] != stress or tables['warp'] != warp:
        raise AssertionError('D.1 backpressure or contention drift')
    for name, expected in dict(timing=9, stress=7, warp=2, coverage=6, invalid=2).items():
        rows = tables[name]
        if len(rows) != expected + 1 or any(r.count(',') != rows[0].count(',') for r in rows):
            raise AssertionError(('incomplete', name))
    return tables


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('binary', type=Path)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    for name, rows in replay(args.binary).items():
        content = '\n'.join(rows) + '\n'
        path = DEST / (name + '.csv')
        if args.save:
            DEST.mkdir(exist_ok=True, parents=True)
            path.write_text(content)
        elif path.read_text() != content:
            raise AssertionError('drift: ' + str(path))
        print(content, end='')
