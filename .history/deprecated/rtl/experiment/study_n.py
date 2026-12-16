"""Study exact local carry propagation with the same fixed lane, clock and wire loads as stage M."""

import argparse
from dataclasses import replace
from pathlib import Path

from generate import Design
from local_sum import Local
from study import CASES as BASES
from study import measure, run

BASE = BASES["h31_l32"]
SINGLE = Design(invert=True)
CASES = {"h31_l32": (BASE, None)}
for bits in (3, 4, 5, 7, 11):
    CASES[f"seg{bits}"] = (BASE, Local(bits))
    CASES[f"sparse{bits}"] = (Design(invert=True, early=31, low=32), Local(bits))
    CASES[f"late{bits}"] = (BASE, Local(bits, 2))
CASES["full"] = (SINGLE, Local(21))
CASES["prefix"] = (SINGLE, Local(21, adder="prefix"))
CASES["late_prefix"] = (SINGLE, Local(21, stage=2, adder="prefix"))

# Move only fine and middle shifts into S2. Sweep the S3/S4 cut independently.
RETIMED = Local(21, stage=2, adder="alternating", align_cut=3, csa_cut=12)
for stride in (8, 16, 32):
    for cut in (12, 13):
        CASES[f"retime{stride}_{cut}"] = (
            Design(segment=stride, invert=True),
            replace(RETIMED, csa_cut=cut),
        )

for stride in (16, 32):
    for rep in (4, 8, 9, 10, 11, 12) if stride == 16 else (4, 8, 12):
        CASES[f"split{stride}_{rep}"] = (
            Design(segment=stride, invert=True),
            replace(RETIMED, replicate=rep, split=True),
        )

for rep in (8, 9, 10, 11):
    split = CASES[f"split16_{rep}"][1]
    CASES[f"pair16_{rep}"] = (SINGLE, replace(split, adder="pair"))
    CASES[f"neg16_{rep}"] = (SINGLE, replace(split, adder="negative"))


def sample(task):
    design, local = CASES[task[0]]
    rows = measure(task, design=design, local=local)
    if task[0] == "h31_l32" and (
        rows[0]["sha256"] != "a8794d6c32191acadd0361e3355d909ea46a8899c16d1476a503ef7974fceec2"
        or rows[0]["area_um2"] != 26903.240
    ):
        raise ValueError("Stage M control changed")
    for row in rows:
        row["saved_vs_m_pct"] = round(100 * (1 - row["area_um2"] / 26903.240), 3)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("liberty", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--cases", nargs="+", choices=CASES)
    args = p.parse_args()
    run(args.liberty.resolve(), args.out.resolve(), args.jobs, args.cases or CASES, [1.5, 2], sample)
