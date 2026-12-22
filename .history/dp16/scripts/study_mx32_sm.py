"""Record/check hardware-window sweeps from the real (not proxy) MX32 / MX64 frontend."""
import argparse
from pathlib import Path
import subprocess

DEST = Path(__file__).resolve().parents[1]/'docs/experiments/mx32'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary', type=Path)
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--mx64', action='store_true', help='check dual block32 results')
    args = parser.parse_args()
    dest = DEST.with_name('mx64') if args.mx64 else DEST
    coverage = ['depth,jobs,final_words,step_words']
    peaks = ['steps,odd,first,last,ack,conflicts_per_partition']
    for depth in (0, 1, 2, 3, 4, 8):
        out = subprocess.check_output([args.binary, str(depth)], text=True)
        for line in out.splitlines():
            kind, row = line.split(',', 1)
            if kind == 'peak' and depth == 4:
                peaks.append(row)
            elif kind == 'depth' and int(row.split(',')[0]) == depth:
                coverage.append(row)
            else:
                raise ValueError(line)
    if len(coverage) != 7 or len(peaks) != 4:
        raise AssertionError('incomplete run')
    for name, rows in [('coverage', coverage), ('peaks', peaks)]:
        path = dest/(name+'.csv')
        data = '\n'.join(rows)+'\n'
        if args.save:
            dest.mkdir(exist_ok=True,parents=True)
            path.write_text(data)
        elif data != path.read_text():
            raise AssertionError('drift: '+str(path))
        print(data,end='')


if __name__ == '__main__':
    main()
