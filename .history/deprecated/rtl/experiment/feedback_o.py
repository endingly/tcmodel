"""Finite arithmetic slice of a 4-slot deferred feedback bank, no forwarding."""

from backend import ZERO
from generate import instance


def append_bank(code, fresh):
    # External issuer supplies independent one-hot read/write masks with A and B.
    # A zero read mask means first group. A zero write mask means last group.
    assert len(fresh) == 174
    code[0] = (
        "module dp8(input clk,input [127:0] a,b,input [7:0] masks,"
        "output [173:0] group_rows, output [173:0] y);"
    )

    def wire():
        x = f"fnet{len(code)}"
        code.append(f"wire {x};")
        return x

    def ff(stage, d, q=None):
        q = q or wire()
        code.append(instance("ff", f"r{stage}_bank{len(code)}", ["clk", d, q]))
        return q

    def gate(op, *args):
        result = wire()
        code.append(instance(op, f"bank{len(code)}", [*args, result]))
        return result

    def spread(x, count):
        if count <= 6:
            return [x] * count
        return [q for i in range(6) for q in spread(gate("buf", x), (count + i) // 6)]

    # Pipeline the mask alongside the product all the way from the input FF.
    masks = [f"masks[{j}]" for j in range(8)]
    for stage in ("mask", 0, 8, 13):
        masks = [ff(stage, d) for d in masks]
    read = [spread(x, 174) for x in masks[:4]]
    first = ff(22, gate("nor4", *masks[:4]))
    bypass = spread(first, 174)
    write = [spread(ff(30, ff(22, x)), 174) for x in masks[4:]]

    slots = [[wire() for _ in range(174)] for _ in range(4)]
    prev = []
    for j in range(174):
        lo, hi = [
            gate("aoi22", slots[k][j], read[k][j], slots[k + 1][j], read[k + 1][j]) for k in (0, 2)
        ]
        prev.append(ff(22, gate("nand2", lo, hi)))
        code.append(f"assign group_rows[{j}] = {fresh[j]};")

    def compress(a, b, c):
        sums, carry = [], [ZERO]
        for x, y, z in zip(a, b, c, strict=True):
            s, k = wire(), wire()
            code.append(instance("fa", f"merge{len(code)}", [x, y, z, s, k]))
            sums.append(s)
            carry.append(k)
        return sums, carry[:87]

    # The order matches merge_csa87(snapshot, current) in dp_pipeline.cpp.
    a, b = compress(prev[:87], prev[87:], fresh[:87])
    s, c = compress(a, b, fresh[87:])
    for j, result in enumerate(s + c):
        updated = ff(30, gate("mux2", result, fresh[j], bypass[j]))
        code.append(f"assign y[{j}] = {updated};")
        for i in range(4):
            ff(31, gate("mux2", slots[i][j], updated, write[i][j]), slots[i][j])
