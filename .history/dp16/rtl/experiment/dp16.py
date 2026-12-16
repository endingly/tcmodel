"""Finite FP16 DP16. Emit the registered 85-bit carry-save boundary used by cmodel."""

import sys
from pathlib import Path
sys.path.insert(1, str(Path(__file__).resolve().parents[4] / "rtl/experiment"))

from collections import Counter
from dataclasses import dataclass

from backend import ZERO, front, reduce_tail
from generate import Design, build, instance
from lane_p import BALANCED, HOT, Tuning, tune
from local_sum import Local


@dataclass(frozen=True)
class Tree:
    kind: str = "native"
    # Number of compression layers between successive register banks after fine shift.
    layers: tuple = (3, 3)
    replicas: int = 10
    prefix: str = "negative"
    segment: int = 16
    drive: int = 0  # Use DFF_X2 for replicated controls driving at least this many pins.

    def correction(self, add, lo, hi):
        if self.kind == "pair":
            return [row + [ZERO] * 81 for row in (lo, hi)]
        # Both halves are unsigned popcounts. Carry into bit 4 matters for 16 negatives.
        bits = []
        carry = ZERO
        for i, (x, y) in enumerate(zip(lo, hi, strict=True)):
            s, carry = add(3 + i, x, y, carry)
            bits.append(s)
        bits.append(carry)
        if self.kind == "dual":
            bits.insert(0, ZERO)  # two complemented rows per product
        return bits + [ZERO] * (85 - len(bits))

    def finish(self, ops, gate, add, rows, correction):
        rows = [x + [x[-1]] for x in rows]

        def compress(level, triple):
            columns = [add(level, *b) for b in zip(*triple, strict=True)]
            return [[s for s, _ in columns], [ZERO] + [c for _, c in columns[:-1]]]

        if self.kind == "pair":
            low, high = (reduce_tail(compress, rows[i*8:i*8+8], correction[i]) for i in range(2))
            merged = compress(14, low + high[:1])
            rows = compress(15, merged + high[1:])
        else:
            rows.append(correction)
            for level in range(10, 10 + sum(self.layers)):
                assert len(rows) > 2
                if self.kind == "carry":
                    # Sums traverse only two compressors in S3. Compress the earlier
                    # carries on the third layer and register both late sums directly.
                    if level == 11:
                        rows = [rows[j] for j in (0,2,4, 6,8,10, 1,3,5, 7,9,11)]
                    if level == 12:
                        rows = [rows[j] for j in (1,3,4, 5,7,6, 0,2)]
                used = 3 * (len(rows) // 3)
                rows = [r for i in range(0, used, 3) for r in compress(level, rows[i:i+3])] + rows[used:]
        assert len(rows) == 2 and all(len(row) == 85 for row in rows)
        cuts = [0, 3, *(9 + sum(self.layers[:i+1]) for i in range(len(self.layers)))]
        return emit(ops, rows, cuts, self.drive)

    def netlist(self):
        local = None if self.kind == "dual" else Local(
            21, stage=2, adder=self.prefix, align_cut=3, replicate=self.replicas
        )
        top = build(Design(invert=True, segment=self.segment), local, k16=self)
        code, lane = tune(top, Tuning(copies=HOT, sizes=BALANCED), lanes=16)
        return code, lane


def emit(ops, rows, cuts, drive):
    # Propagate aliases and share identical high-column cells. Replica nets stay distinct.
    aliases, cells, seen = {}, [], {}
    for level, op, args, outputs in sorted(ops, key=lambda v: v[0]):
        args = tuple(aliases.get(x, x) for x in args)
        if op == "alias":
            aliases[outputs[0]] = args[0]
            continue
        if level >= 10:
            key = level, op, args
            if key in seen:
                aliases.update(zip(outputs, seen[key], strict=True))
                continue
            seen[key] = outputs
        cells.append((level, op, args, outputs))

    out = [aliases.get(x, x) for row in rows for x in row]
    last = {x: cuts[-1] + 1 for x in out if x != ZERO}
    loads = Counter()
    birth = {}
    for level, _, args, outputs in cells:
        loads.update(args)
        for x in args:
            if x != ZERO:
                last[x] = max(level, last.get(x, 0))
        for y in outputs:
            birth[y] = level
    net = {x: x for x in last if x not in birth}
    net[ZERO] = ZERO
    code = front(16)
    prev = -1
    for stage, cut in enumerate(cuts, 1):
        for j, (level, op, args, outputs) in enumerate(cells):
            if prev < level <= cut:
                if op == "replica":
                    net[outputs[0]] = net[args[0]]
                    continue
                code.append("wire " + ", ".join(outputs) + ";")
                code.append(instance(op, f"g{level}_{j}", [net[x] for x in args] + list(outputs)))
                net.update({x: x for x in outputs})
        live = [x for x, end in last.items() if birth.get(x, 0) <= cut < end]
        for j, x in enumerate(live):
            r = f"r{stage}_{j}"
            code.append("wire q" + r + ";")
            ff = instance("ff", r, ["clk", net[x], "q" + r])
            if drive and x.startswith("control_") and loads[x] >= drive:
                ff = ff.replace("DFF_X1", "DFF_X2")
            code.append(ff)
            net[x] = "q" + r
        prev = cut
    for i, x in enumerate(out):
        code.append(f"assign {'sc'[i//85]}[{i%85}] = {net[x]};")
    return "\n".join(code + ["endmodule", ""])
