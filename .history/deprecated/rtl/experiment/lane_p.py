"""Stage P experiments on the fixed lane's input loads and last Dadda compressors."""

import re
from dataclasses import dataclass

from study import LANE


@dataclass(frozen=True)
class Tuning:
    copies: tuple[str, ...] = ()
    first_fa: int = 0
    defer: bool = False
    drive_sum: bool = False
    drive_in: bool = False
    sizes: tuple[tuple[int, int], ...] = ()


# Last-arriving pin in the 2x load report, per final Dadda compressor.
LATE = {i: "B" if i in (81, 82, 83, 84, 85, 87) else "CI" for i in range(77, 88)}
HOT = ("a7", "b8", "a4", "a2")
# Ordered, reproducible drive choices at the fixed LANE_SHA. Candidate screens
# used one-lane STA, ranked lexicographically by the 14 worst endpoint slacks.
SIZED = tuple(
    {
        677: 2,
        1028: 2,
        888: 2,
        1138: 2,
        755: 8,
        817: 2,
        1055: 2,
        996: 2,
        1150: 2,
        678: 4,
        759: 2,
        1154: 2,
        953: 2,
        1001: 4,
        1002: 2,
        1084: 2,
    }.items()
)
BALANCED = tuple(
    {
        1028: 2,
        817: 2,
        1083: 2,
        888: 2,
        1197: 2,
        918: 4,
        1001: 4,
        892: 4,
        831: 4,
        1090: 2,
        728: 2,
        753: 2,
        953: 2,
        792: 2,
        814: 2,
        1107: 2,
    }.items()
)


def tune(top, cfg, lanes=8):
    lane = LANE.read_text()
    if cfg.drive_in:
        top = top.replace("DFF_X1 input_", "DFF_X2 input_")
    if cfg.drive_sum:
        top = top.replace("XOR2_X1 g13_", "XOR2_X2 g13_")
    for number, size in cfg.sizes:
        lane, count = re.subn(rf"_X[0-9]+ _{number:04d}_ ", f"_X{size} _{number:04d}_ ", lane)
        assert count == 1
    if not (cfg.copies or cfg.first_fa or cfg.sizes):
        return top, lane

    # Keep the identical input boundary. Only selected bits get an extra input FF.
    ports = []
    extra = []
    for pin in cfg.copies:
        x, idx = pin[0], int(pin[1:])
        pattern = rf"\({x}\[{idx}\]\)"
        count = len(re.findall(pattern, lane))
        assert count >= 2
        lane = re.sub(pattern, f"(copy_{pin})", lane, count=count // 2)
        ports.append(("input", "copy_" + pin))
        for i in range(lanes):
            name = f"copy_{pin}_{i}"
            extra.extend(
                [
                    f"wire {name};",
                    f"DFF_X1 replica_{pin}_{i} (.CK(clk), .D({x}[{i * 16 + idx}]), .Q({name}));",
                ]
            )

    if cfg.first_fa:
        for num in range(cfg.first_fa, 88):
            pattern = rf"  FA_X1 \\mul\.a{num}  \([^)]+\).*?\n  \);"
            match = re.search(pattern, lane, re.DOTALL)
            assert match
            pins = dict(re.findall(r"\.(\w+)\(([^)]+)\)", match[0]))
            late = pins.pop(LATE[num])
            x, y = (pins[k] for k in ("A", "B", "CI") if k in pins)
            p, g, co = (f"d{num}_{k}" for k in ("p", "g", "co"))
            lines = [
                f"wire {p},{g},{co};",
                f"  XOR2_X1 dp{num} (.A({x}), .B({y}), .Z({p}));",
                f"  AND2_X1 dg{num} (.A1({x}), .A2({y}), .ZN({g}));",
                f"  AOI21_X1 dc{num} (.B1({p}), .B2({late}), .A({g}), .ZN({co}));",
                f"  INV_X1 di{num} (.A({co}), .ZN({pins['CO']}));",
            ]
            if cfg.defer:
                lines.extend([f"assign {pins['S']}= {p};", f"assign late{num} = {late};"])
                ports.append(("output", f"late{num}"))
                for i in range(lanes):
                    bit = i * 22 + num - 70
                    q = re.search(rf"\.D\(v\[{bit}\]\), .Q\((qr0_\d+)\)", top)[1]
                    top = top.replace(f".Q({q})", f".Q({q}_p)")
                    extra.extend(
                        [
                            f"wire {q}_p, {q}_c, late{num}_{i};",
                            f"DFF_X1 r0_late{num}_{i} (.CK(clk), .D(late{num}_{i}), .Q({q}_c));",
                            f"XOR2_X1 ds{num}_{i} (.A({q}_p), .B({q}_c), .Z({q}));",
                        ]
                    )
            else:
                lines.append(f"  XOR2_X1 ds{num} (.A({p}), .B({late}), .Z({pins['S']}));")
            lane = lane[: match.start()] + "\n".join(lines) + lane[match.end() :]
    lane = lane.replace(
        "module lane(a, b, u, v, sh, neg);",
        "module lane_p(a, b, u, v, sh, neg"
        + "".join(f", {p}" for _, p in ports)
        + ");\n"
        + "\n".join(f"  {direction} {name};" for direction, name in ports),
    )
    for i in range(lanes):
        extra_ports = "".join(f".{p}({p}_{i}), " for _, p in ports)
        top = top.replace(f"lane mul{i} (", f"lane_p mul{i} ({extra_ports}")
    boundary = f"wire [{16 * lanes - 1}:0] wa"
    return top.replace(boundary, "\n".join(extra) + "\n" + boundary), lane
