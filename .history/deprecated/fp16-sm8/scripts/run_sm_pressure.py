"""Replay the FP16 SM pressure and operand-fill comparisons in deterministic order."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="path to sm_study")
    parser.add_argument("-j", type=int, default=6)
    args = parser.parse_args()

    def run(mode):
        output = subprocess.check_output(
            [args.binary.resolve(), "--pressure", str(mode)], text=True
        )
        lines = output.splitlines()
        counts = [128] * 8 + [768, 384] + [128] * 4 + [64, 64, 17, 17, 384, 64, 26, 17, 17]
        if len(lines) != counts[mode] + 1:
            raise ValueError(f"mode {mode} emitted {len(lines)-1} rows")
        return lines

    header = None
    with ThreadPoolExecutor(max_workers=args.j) as pool:
        for mode, lines in enumerate(pool.map(run, range(23))):
            if header is None:
                header = lines[0]
                print("mode," + header)
            if header != lines[0]:
                raise ValueError("inconsistent pressure schema")
            for row in lines[1:]:
                if row.count(",") != header.count(","):
                    raise ValueError(f"mode {mode} malformed row")
                print(f"{mode},{row}")


if __name__ == "__main__":
    main()
