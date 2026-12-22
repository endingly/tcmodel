"""Replay the A0/A1 scale sideband; raw rows are per partition, not per SM."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess

ARCHIVE = Path(__file__).resolve().parents[1]/'docs/experiments/scale_shadow'


def cases(quick):
    for policy in (0, 1):
        for odd in (0, 1):
            for n in ([8, 40, 256] if quick else range(8, 257, 8)):
                yield policy, n, 4, 4, odd, 'main'
            for count in ([8] if quick else [1, 2, 8, 16, 21]):
                yield policy, 256, count, 4, odd, 'main'
        for fmt, mode in [(1, 'overwrite'), (2, 'nv2'), (3, 'skew'), (4, 'hold')]:
            yield policy, 256, 8, fmt, 0, mode
        for n, mode in product((8, 40), ('late', 'hold')):
            yield policy, n, 8, 1, 0, mode
        for mode in ('cold', 'tail'):
            yield policy, 256, 4, 4, 0, mode
        for mode in ('warp_r', 'warp_w', 'late', 'overlap', 'join'):
            if not quick or policy:
                yield policy, 256, 8, 1, 0, mode
        if not quick:
            for n, fmt in product((40, 128, 192), (1, 2, 3, 4)):
                yield policy, n, 8, fmt, 1, 'skew'
            for fmt in (1, 2, 3):
                yield policy, 256, 21, fmt, 0, 'main'


def run(binary, jobs):
    data = ''.join(' '.join(map(str, job))+'\n' for job in jobs)
    result = subprocess.run([binary], input=data, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError((result.stderr, result.stdout[-600:], jobs))
    lines = result.stdout.splitlines()
    rows = list(csv.DictReader(lines))
    if len(rows) != 4*len(jobs):
        raise AssertionError('incomplete jobs')
    for j, job in enumerate(jobs):
        policy, n, steps, fmt, odd, mode = job
        for p, row in enumerate(rows[4*j:4*j+4]):
            if [row[k] for k in ('policy','n','steps','format','odd','mode','part')] != [
                    'A'+str(policy), str(n), str(steps), str(fmt), str(odd), mode, str(p)]:
                raise AssertionError((job, row))
            if n == 256 and mode == 'main':
                # A0 waits six cycles on either side. A1 starts with two prefetched steps.
                lost = (5+odd)*max(0, steps-2) if policy else (17+odd)*(steps-1)
                if int(row['first']) != 40 or int(row['ack']) != 58+128*steps+lost:
                    raise AssertionError(('calendar drift', row))
                if steps >= 3 and int(row['span']) != (steps-2)*(133+odd+(0 if policy else 12)):
                    raise AssertionError(('service period', row))
            if mode == 'overlap' and policy and int(row['overlap']) != 5:
                raise AssertionError('no overwrite with SF read')
            if mode in ('late', 'hold') and n in (8, 40) and int(row['windows']) != 2:
                raise AssertionError(('window did not reopen',row))
            if mode == 'warp_w' and not int(row['mma_lost']):
                raise AssertionError('missing warp contention')
            if mode == 'skew' and p == 2 and not int(row['all_stalls']):
                raise AssertionError('ack stall not exercised')
    return lines


def baseline(binary):
    data = ''.join(f'128 256 {steps} continuous 0\n' for steps in (1, 2, 4, 8, 16, 21))
    log = subprocess.check_output([binary, '4'], input=data, text=True)
    rows = list(csv.DictReader(log.splitlines()))
    for r in rows:
        i = int(r['step'])
        if int(r['first']) != 40+128*i or int(r['ack']) != 186+128*i or int(r['gaps']):
            raise AssertionError(('unscaled drift', r))
    if len(rows) != 52:
        raise AssertionError('incomplete baseline')
    return log.splitlines()


def archive(filename, lines, save, quick):
    path = ARCHIVE/filename
    if save:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('\n'.join(lines)+'\n')
    else:
        reference = path.read_text().splitlines()
        if quick:
            selected = {tuple(line.split(',')[:7]) for line in lines[1:]}
            reference = [reference[0]]+[r for r in reference[1:] if tuple(r.split(',')[:7]) in selected]
        if reference != lines:
            raise AssertionError(f'drift: {path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary', type=Path)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--save', action='store_true')
    mode.add_argument('--quick', action='store_true')
    args = p.parse_args()
    jobs = sorted(cases(args.quick))
    if len(set(jobs)) != len(jobs):
        raise AssertionError('duplicate job')
    with ThreadPoolExecutor(args.jobs) as pool:
        chunks = [jobs[i:i+8] for i in range(0, len(jobs), 8)]
        groups = list(pool.map(lambda part: run(args.binary, part), chunks))
    lines = [groups[0][0]]+[r for part in groups for r in part[1:]]
    archive('partitions.csv', lines, args.save, args.quick)
    if args.baseline:
        archive('unscaled.csv', baseline(args.baseline), args.save, False)
    rows = list(csv.DictReader(lines))
    print(len(jobs), 'streams,', len(rows), 'partition traces,',
          sum(int(r['checks']) for r in rows), 'scale checks,',
          sum(int(r['returns']) for r in rows), 'C returns')


if __name__ == '__main__':
    main()
