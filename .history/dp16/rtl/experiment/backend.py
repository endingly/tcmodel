"""Fixed logic from dp8_area_study.zip (assemble, opt, tree and design)."""

from functools import cache
from pathlib import Path

REF = Path(__file__).resolve().parents[4] / "rtl/experiment/reference"
ZERO = "1'b0"


def front(lanes=8):
    code = [
        "module dp8(input clk,input [127:0] a,b,output [83:0] y);",
        "wire [127:0] wa,wb; wire [47:0] sh; wire [7:0] neg; wire [175:0] u,v;",
    ]
    if lanes == 16:
        code = [
            "module dp16(input clk,input [255:0] a,b,output [84:0] s,c);",
            "wire [255:0] wa,wb; wire [95:0] sh; wire [15:0] neg; wire [351:0] u,v;",
        ]
    for sig in ("a", "b"):
        for j in range(16 * lanes):
            code.append(f"DFF_X1 input_{sig}{j} (.CK(clk), .D({sig}[{j}]), .Q(w{sig}[{j}]));")
    for i in range(lanes):
        pp = ", ".join(f".{p}({p}[{22 * i + 21}:{22 * i}])" for p in "uv")
        code.append(
            f"lane mul{i} (.a(wa[{16 * i + 15}:{16 * i}]), .b(wb[{16 * i + 15}:{16 * i}]), "
            f".sh(sh[{6 * i + 5}:{6 * i}]), .neg(neg[{i}]), {pp});"
        )
    code.append(f"wire [{4 * lanes - 1}:0] oh;")
    for i in range(lanes):
        x, y = f"sh[{6 * i}]", f"sh[{6 * i + 1}]"
        code.extend(
            [
                f"wire nx{i},ny{i};",
                f"INV_X1 ix{i} (.A({x}),.ZN(nx{i}));",
                f"INV_X1 iy{i} (.A({y}),.ZN(ny{i}));",
            ]
        )
        for j in range(4):
            r = 4 * i + j
            code.append(
                f"AND2_X1 sel{r} (.A1({x if j & 1 else 'nx' + str(i)}), "
                f".A2({y if j & 2 else 'ny' + str(i)}), .ZN(oh[{r}]));"
            )
    return code


def reduce_tail(compress, rows, correction):
    # Original order 13056274, then 024135. C is already shifted by one.
    nine = [rows[int(j)] for j in "13056274"] + [correction]
    six = [row for i in (0, 3, 6) for row in compress(10, nine[i : i + 3])]
    four = compress(11, six[::2]) + compress(11, six[1::2])
    pair = compress(12, [four[2], four[3], four[1]])
    return compress(13, [pair[1], four[0], pair[0]])


def robust_3(gate, a, b):
    """Recreate the original plan, including polarity and pin permutations."""
    plan = {"f": {}, "k": {}, "s": {}}
    for line in (REF / "robust_3.txt").read_text().splitlines():
        t, i, n = line.split()
        plan[t][int(i)] = int(n)

    @cache
    def node(op, *args):
        depth = 1 + max(t for t, _ in args)
        return depth, gate(depth, op, *(x for _, x in args))

    def leaf(op, i):
        return node(op, (13, a[i]), (13, b[i]))

    @cache
    def prefix(lo, hi, prop, inv):
        if lo == hi:
            return leaf(("nor2" if inv else "or2") if prop else ("nand2" if inv else "and2"), hi)
        idx = lo * 84 + hi
        k = plan["k"][idx]
        # Preserve the generator's recursion order for bit-identical plain21.
        if prop:
            op = "nand2" if inv else "nor2"
            args = [prefix(lo, k - 1, True, not inv), prefix(k, hi, True, not inv)]
        else:
            op = "a21oi" if inv else "o21ai"
            args = [
                prefix(k, hi, True, not inv),
                prefix(lo, k - 1, False, not inv),
                prefix(k, hi, False, not inv),
            ]
        if idx + 84 * 84 * (2 * prop + int(inv)) in plan["s"]:
            args[0], args[1] = args[1], args[0]
        return node(op, *args)

    out = [leaf("xor2", 0)[1]]
    for i in range(1, 84):
        inv = plan["f"][i]
        out.append(node("xnor2" if inv else "xor2", leaf("xor2", i), prefix(0, i - 1, False, inv))[1])
    return out
