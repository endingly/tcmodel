"""Replay real SM K64 block16 UE8M0 jobs and check against the dual-block calendar."""
import argparse
import csv
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1] / 'docs/experiments'
DEST = ROOT / 'r78_sm'
TABLES = {
    'depth': ('coverage', 'depth,jobs,final_words,step_words', 6),
    'peak': ('peaks', 'steps,odd,first,last,ack,conflicts_per_partition', 3),
    'interval': ('interval', 'steps,odd,steady_period,full_cycles,sf_packets,c_returns,response', 3),
    'stress': ('stress', 'depth,n,steps,windows,max_issue_skew,max_retire_skew,held,ack,response', 7),
    'warp': ('warp', 'direction,ack,response,mma_lost,credit_wait,sf_conflicts', 2),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary', type=Path)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    rows = {key: [header] for key, (_, header, _) in TABLES.items()}
    for depth in (0, 1, 2, 3, 4, 8):
        output = subprocess.check_output([args.binary, str(depth)], text=True)
        for key, *values in csv.reader(output.splitlines()):
            if key not in TABLES or len(values) != len(rows[key][0].split(',')):
                raise ValueError((key, values))
            if (int(values[0]) if key in ('depth', 'stress') else 4) != depth:
                raise AssertionError(('depth', depth, values))
            rows[key].append(','.join(values))
    if rows['peak'] != (ROOT / 'mx64/peaks.csv').read_text().splitlines():
        raise AssertionError('unexpected change from MX64 timing')
    for key, (name, _, expected) in TABLES.items():
        if len(rows[key]) != expected + 1:
            raise AssertionError(('incomplete', name))
        data = '\n'.join(rows[key]) + '\n'
        path = DEST / (name + '.csv')
        if args.save:
            DEST.mkdir(exist_ok=True, parents=True)
            path.write_text(data)
        elif data != path.read_text():
            raise AssertionError('drift: ' + str(path))
        print(data, end='')


if __name__ == '__main__':
    main()
