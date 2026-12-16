"""Compare DP8 physical cell counts and OpenSTA paths using the supplied lane and plan."""

import argparse
import csv
import hashlib
import re
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from backend import REF
from generate import Design, build

LIB_SHA = "2efd0b32eb580e4e60e72fc0575bb3bc69aac907c91d908442e4ae6d7fe55895"
BASE_SHA = "d92f345bcee8bb5deb7c3e7396300c725cdc684991ef59a433c36c1dae8f9280"
LANE = REF / "simpled72_0.v"
LANE_SHA = "e7f9364cbb65c7c223d7c1dd14cfd52d182f8b0eb1d114b06623b6322e75cdc0"
CASES = {
    "plain21": Design(),
    "seg8": Design(8),
    "seg32": Design(32),
    "route16": Design(invert=True),
    "fuse": Design(parity_at=5),
    "cut4": Design(early=4),
    "cut_all": Design(early=42),
    "route_fuse": Design(invert=True, parity_at=5),
    "route_cut4": Design(invert=True, early=4),
    "all4": Design(invert=True, parity_at=5, early=4),
    "mid4": Design(invert=True, parity_at=3, early=4),
    "pre4": Design(invert=True, parity_at=1, early=4),
    "pre_only": Design(parity_at=1),
    "pre_route": Design(invert=True, parity_at=1),
}
# High and low endpoints are separate because bit 0 and bit 83 have different loads.
for high, low in [(15, 24), (24, 24), (30, 32), (31, 32), (31, 33), (32, 32), (42, 42)]:
    CASES[f"h{high}_l{low}"] = Design(invert=True, parity_at=1, early=high, low=low)


def check_inputs(lib):
    for p, digest in [(lib, LIB_SHA), (LANE, LANE_SHA)]:
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{p} checksum mismatch")


def timing(work, lib, scale, stages=(0, 8, 13, 22), *, top="dp8"):
    lines = [
        f"read_liberty {{{lib}}}",
        f"read_verilog {{{LANE}}}",
        f"read_verilog {top}.v",
        f"link_design {top}",
        "create_clock -name core -period 0.666666667 [get_ports clk]",
        "set_clock_transition 0.050 [get_clocks core]",
        "set_clock_uncertainty -setup 0.05 [get_clocks core]",
    ]
    for stage in stages:
        lines += [
            f'puts "STAGE {stage}"',
            (
                f"report_checks -to [get_cells r{stage}_*] "
                "-path_delay max -digits 6 -fields {slew capacitance input_pin} -no_line_splits"
            ),
        ]
    lines += [
        'puts "GLOBAL"',
        "report_checks -path_delay max -digits 6",
        "report_checks -path_delay min -digits 6",
        "report_check_types -max_transition -min_pulse_width -all_violators -digits 6",
        "exit",
    ]
    script = work / f"sta_{scale}.tcl"
    script.write_text("\n".join(lines) + "\n")
    log = subprocess.check_output(
        ["sta", "-no_init", "-exit", script], cwd=work, stderr=subprocess.STDOUT, text=True
    )
    script.with_suffix(".log").write_text(log)
    slack = [round(float(v) * 1000, 3) for v in re.findall(r"([-\d.]+)\s+slack \(", log)]
    if (
        len(slack) != len(stages) + 2
        or "Warning:" in log
        or "Error:" in log
        or log.count("VIOLATED") != log.count("slack (VIOLATED)")
    ):
        raise ValueError(script)
    assert min(slack[:-2]) == slack[-2]
    keys = [f"s{i + 1}_ps" for i in range(len(stages))] + ["setup_ps", "hold_ps"]
    return dict(zip(keys, slack, strict=True))


def measure(task, *, design=None, local=None):
    name, root, areas, libs = task
    cfg = design or CASES[name]
    work = root / name
    work.mkdir(exist_ok=True)
    local_cells = Counter()
    code = build(cfg, local, local_cells=local_cells)
    (work / "dp8.v").write_text(code)
    digest = hashlib.sha256(code.encode()).hexdigest()
    if name == "plain21" and digest != BASE_SHA:
        raise ValueError("plain21.v differs from dp8_area_study.zip")
    totals = Counter()
    regs = Counter()
    cells = re.compile(r"^\s*(\w+_X\d+)\s+(\S+) ", re.MULTILINE)
    totals["lane"] = sum(8 * areas[k] for k, _ in cells.findall(LANE.read_text()))
    for cell, inst in cells.findall(code):
        if cell == "DFF_X1":
            key = "dff"
            regs[inst.split("_")[0]] += 1
        else:
            level = int(inst[1:].split("_")[0]) if inst.startswith("g") else 0
            key = "align_sign" if level < 8 else "csa" if level < 14 else "cpa"
        totals[key] += areas[cell]
    area = round(sum(totals.values()), 3)
    if name == "plain21":
        assert area == 29242.444 and regs["r8"] == 923
    params = asdict(cfg)
    if cfg.low is None:
        params["low"] = cfg.early
    row = dict(
        case=name,
        **params,
        area_um2=area,
        saved_pct=round(100 * (1 - area / 29242.444), 3),
        r2_bits=regs["r8"],
        ff=sum(regs.values()),
        **{k + "_um2": round(v, 3) for k, v in totals.items()},
    )
    if design is not None:
        # Local CPAs have logic levels 0 or 1. Report them separately from the shifter.
        local_area = sum(areas[cell] * count for cell, count in local_cells.items())
        row.update(
            local_bits=local.bits if local else 0,
            local_stage=local.stage if local else 0,
            adder=local.adder if local else "none",
            align_cut=local.align_cut if local else 8,
            csa_cut=local.csa_cut if local else 13,
            replicate=local.replicate if local else 0,
            split=local.split if local else False,
            r1_bits=regs["r0"],
            r3_bits=regs["r13"],
            local_um2=round(local_area, 3),
            align_sign_um2=round(totals["align_sign"] - local_area, 3),
        )
        assert regs["input"] == 256 and regs["r22"] == 84
    rows = [
        dict(**row, scale=scale, **timing(work, lib, scale), sha256=digest)
        for scale, lib in libs.items()
    ]
    print(name, area, [r["setup_ps"] for r in rows], flush=True)
    return rows


def run(lib, out, jobs, names, scales, measure_fn=measure):
    out.mkdir(exist_ok=True, parents=True)
    check_inputs(lib)
    text = lib.read_text()
    areas = {
        k: float(v)
        for k, v in re.findall(r"\n  cell \((\w+)\) \{.*?\n\s*area\s*:\s*([\d.]+)", text, re.DOTALL)
    }
    libs = {1: lib}
    for factor in scales:
        # Same wire-load sensitivity sweep as wires.py in the source archive.
        def scale(m, factor=factor):
            return m[1] + re.sub(
                r"(fanout_length\(\s*\d+,\s*|slope\s*:\s*)([\d.]+)",
                lambda a: a[1] + str(float(a[2]) * factor),
                m[2],
            )

        data, n = re.subn(r'(wire_load\("5K_hvratio_1_1"\)\s*\{)([^}]+)', scale, text)
        assert n == 1
        libs[factor] = out / f"wire_{factor}.lib"
        libs[factor].write_text(data)
    with ProcessPoolExecutor(jobs) as pool:
        rows = [
            row
            for batch in pool.map(measure_fn, [(n, out, areas, libs) for n in names])
            for row in batch
        ]
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("liberty", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--nominal", action="store_true")
    p.add_argument("--cases", nargs="+", choices=CASES)
    args = p.parse_args()
    run(
        args.liberty.resolve(),
        args.out.resolve(),
        args.jobs,
        args.cases or CASES,
        [] if args.nominal else [1.5, 2],
    )
