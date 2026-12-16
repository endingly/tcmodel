"""Phase P. Fix S1 at 2x wire load without adding a cycle."""

import argparse
import hashlib
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

from generate import build
from lane_p import BALANCED, HOT, SIZED, Tuning, tune
from study import run, timing
from study_n import CASES as BASES

WINNER = Tuning(copies=HOT, sizes=BALANCED, drive_sum=True)
CASES = {
    "neg16_8": Tuning(),
    "input_x2": Tuning(drive_in=True),
    "copy4": Tuning(copies=HOT),
    "decompose": Tuning(first_fa=77),
    "defer": Tuning(first_fa=77, defer=True),
    "size16": Tuning(sizes=SIZED, drive_sum=True),
    "balance4": replace(WINNER, sizes=BALANCED[:4]),
    "balance9": replace(WINNER, sizes=BALANCED[:9]),
    "balance16": replace(WINNER, drive_sum=False),
    "balance16_x2": WINNER,
}


def measure_tuned(task, top, cfg, stages, **params):
    name, root, areas, libs = task
    work = root / name
    work.mkdir(exist_ok=True)
    code, lane = tune(top, cfg)
    # Embed a changed lane in the hashed simulation and STA file. An unchanged
    # lane is loaded by the standard test harness, which checks its hash.
    netlist = code + (lane if "lane_p mul0" in code else "")
    (work / "dp8.v").write_text(netlist)
    digest = hashlib.sha256(netlist.encode()).hexdigest()
    cells = re.compile(r"^\s*(\w+_X\d+)\s+(\S+) ", re.MULTILINE)
    lane_area = 8 * sum(areas[k] for k, _ in cells.findall(lane))
    regs = Counter()
    total = lane_area
    ff_area = 0
    for k, inst in cells.findall(code):
        total += areas[k]
        if k.startswith("DFF_"):
            regs[inst.split("_")[0]] += 1
            ff_area += areas[k]
    assert regs["input"] == 256 and sum(regs.values()) == 256 + regs["replica"] + regs["rmask"] + sum(
        regs[f"r{i}"] for i in stages
    )
    data = dict(
        case=name,
        **params,
        area_um2=round(total, 3),
        lane_um2=round(lane_area, 3),
        dff_um2=round(ff_area, 3),
        ff=sum(regs.values()),
        extra_inputs=regs["replica"],
        **{f"r{j + 1}_bits": regs[f"r{i}"] for j, i in enumerate(stages)},
        sha256=digest,
    )
    rows = [
        dict(**data, scale=scale, **timing(work, lib, scale, stages)) for scale, lib in libs.items()
    ]
    print(name, data["area_um2"], [r["setup_ps"] for r in rows], flush=True)
    return rows


def sample(task):
    top = build(*BASES["neg16_8"])
    if (
        hashlib.sha256(top.encode()).hexdigest()
        != "fbc448f46587f7435b9b95ebd824da8ef0b8caf415c9b4717c39b9b6f38eaf65"
    ):
        raise ValueError("Stage N control changed")
    cfg = CASES[task[0]]
    return measure_tuned(task, top, cfg, (0, 8, 13, 22), resized=len(cfg.sizes), sum_x2=cfg.drive_sum)


def scan(cases, sample_fn):
    p = argparse.ArgumentParser()
    p.add_argument("liberty", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--cases", nargs="+", choices=cases)
    args = p.parse_args()
    run(args.liberty.resolve(), args.out.resolve(), args.jobs, args.cases or cases, [1.5, 2], sample_fn)


if __name__ == "__main__":
    scan(CASES, sample)
