"""Measure DP16 to the registered Sum/Carry boundary. No feedback or final CPA."""

import hashlib
import re
from collections import Counter

from dp16 import Tree
from study import timing
from study_p import scan

CASES = {
    "pair": Tree("pair", (3, 1, 2)),
    "native": Tree(),
    "cut2": Tree(layers=(2, 4)),
    "cut4": Tree(layers=(4, 2)),
    "dual": Tree("dual", (3, 5)),
    "dual4": Tree("dual", (4, 4)),
    "dual5": Tree("dual", (5, 3)),
    "dual_extra": Tree("dual", (2, 3, 3)),
    "carry": Tree("carry"),
    "carry8": Tree("carry", segment=8),
    "carry32": Tree("carry", segment=32),
    **{f"carry_r{r}": Tree("carry", replicas=r) for r in (6, 8, 11, 12, 13, 14, 16, 20)},
    "pair_prefix": Tree("carry", prefix="pair"),
    **{f"x2_r{r}": Tree("carry", replicas=r, drive=10)
       for r in (12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 28)},
    "alt_prefix": Tree("carry", prefix="alternating"),
}


def sample(task):
    name, root, areas, libs = task
    cfg = CASES[name]
    work = root / name
    work.mkdir(exist_ok=True)
    code, lane = cfg.netlist()
    netlist = code + lane
    (work / "dp16.v").write_text(netlist)
    digest = hashlib.sha256(netlist.encode()).hexdigest()
    cells = re.compile(r"^\s*(\w+_X\d+)\s+(\S+) ", re.MULTILINE)
    lane_area = 16 * sum(areas[k] for k, _ in cells.findall(lane))
    assert code.count("lane_p mul") == 16
    regs = Counter()
    total = lane_area
    ff_area = 0
    for k, inst in cells.findall(code):
        total += areas[k]
        if k.startswith("DFF_"):
            regs[inst.split("_")[0]] += 1
            ff_area += areas[k]
    depth = len(cfg.layers) + 2
    stages = range(1, depth + 1)
    assert regs["input"] == 512 and regs["replica"] == 64
    assert sum(regs.values()) == 576 + sum(regs[f"r{i}"] for i in stages)
    data = dict(
        case=name, latency=depth, layers="/".join(map(str,cfg.layers)),
        area_um2=round(total, 3), lane_um2=round(lane_area, 3),
        dff_um2=round(ff_area, 3), ff=sum(regs.values()),
        **{f"r{i}_bits": regs[f"r{i}"] for i in range(1, 6)}, sha256=digest,
    )
    rows = [dict(**data, scale=scale, **timing(work, lib, scale, stages, top="dp16"))
            for scale, lib in libs.items()]
    for row in rows:
        row.setdefault("s5_ps", "")
    print(name, data["area_um2"], [r["setup_ps"] for r in rows], flush=True)
    return rows


if __name__ == "__main__":
    scan(CASES, sample)
