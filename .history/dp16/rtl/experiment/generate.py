"""Structural Nangate45 variants of the plain21 network in dp8_area_study.zip."""

from dataclasses import dataclass

from backend import ZERO, front, reduce_tail, robust_3


@dataclass(frozen=True)
class Design:
    segment: int = 16  # Coarse routing stride, in bits.
    invert: bool = False
    parity_at: int = 0  # 0 disables fusion. 1/3/5 start parity before that router.
    early: int = 0  # Columns at the high end moved from S3 to S2.
    low: int | None = None  # Default to a symmetric cut.


PINS = {
    "aoi22": "A1 A2 B1 B2 ZN",
    "a21oi": "B1 B2 A ZN",
    "o21ai": "B1 B2 A ZN",
    "ff": "CK D Q",
    "fa": "A B CI S CO",
    "ha": "A B S CO",
    "inv": "A ZN",
    "buf": "A Z",
    "xor2": "A B Z",
    "xnor2": "A B ZN",
    "mux2": "A B S Z",
    "and3": "A1 A2 A3 ZN",
    "nand3": "A1 A2 A3 ZN",
    "nand4": "A1 A2 A3 A4 ZN",
    "nor4": "A1 A2 A3 A4 ZN",
}


def cell_name(op):
    return {"ff": "DFF", "a21oi": "AOI21", "o21ai": "OAI21"}.get(op, op.upper()) + "_X1"


def instance(op, name, signals):
    ports = zip(PINS.get(op, "A1 A2 ZN").split(), signals, strict=True)
    return f"{cell_name(op)} {name} (" + ", ".join(f".{p}({s})" for p, s in ports) + ");"


def build(cfg, local=None, *, local_cells=None, feedback=False, k16=None):
    ops = []

    def gate(level, op, *args):
        names = tuple(f"n{len(ops)}{k}" for k in ("sc" if op in ("ha", "fa") else "x"))
        ops.append((level, op, args, names))
        return names if len(names) > 1 else names[0]

    def add(level, *args):
        bits = [x for x in args if x != ZERO]
        if len(bits) < 2:
            return (bits or [ZERO])[0], ZERO
        return gate(level, "fa" if len(bits) == 3 else "ha", *bits)

    width_bits = 87 if feedback else 84
    full = local is not None and local.full
    limit = 80 if local else 79
    lanes = 16 if k16 else 8
    neg = [f"neg[{i}]" for i in range(lanes)]

    def count8(neg):
        a, b = add(1, *neg[:3])
        c, d = add(1, *neg[3:6])
        e, f = add(1, *neg[6:])
        q0, k = add(2, a, c, e)
        u, v = add(2, b, d, f)
        q1, w = add(3, u, k)
        q2, q3 = add(4, v, w)
        return [q0, q1, q2, q3]

    correction = count8(neg[:8])
    if k16:
        correction = k16.correction(add, correction, count8(neg[8:]))
    else:
        correction = (correction + [ZERO] * 80 if full else
                      [ZERO] + correction + [ZERO] * 79)

    def spread(level, x, n, branch=6):
        if n <= branch:
            return [x] * n
        groups = min(branch, (n + branch - 1) // branch)
        return [
            net
            for i in range(groups)
            for net in spread(level, gate(level, "buf", x), (n + i) // groups, branch)
        ]

    replicas = k16.replicas if k16 else local.replicate if local else 0

    def distribute(level, x, n, branch=6):
        if not replicas or level < 5:
            return spread(level, x, n, branch)
        # Independent live nets force physical copies of the control DFF at cut 3.
        nets = []
        for _ in range(0, n, replicas):
            alias = f"control_{len(ops)}"
            ops.append((3, "replica", (x,), (alias,)))
            nets.extend([alias] * min(n - len(nets), replicas))
        return nets

    def route(level, terms, invert):
        if not terms:
            return ZERO
        if len(terms) == 1:
            return gate(level, "nand2" if invert else "and2", *terms[0])
        products = [gate(level, "aoi22", *a, *b) for a, b in zip(terms[::2], terms[1::2])]
        if len(terms) % 2:
            products.append(gate(level, "nand2", *terms[-1]))
        if len(products) == 1:
            return products[0] if invert else gate(level, "inv", products[0])
        return gate(level, ("and" if invert else "nand") + str(len(products)), *products)

    # Only the last two decoders vary. The low two shift bits are predecoded in S1.
    mid = {8: 3, 16: 4, 32: 5}[cfg.segment]
    rows = []
    pairs = {0, 2, 3, 5, 6} if cfg.parity_at else set()
    for lane in range(lanes):
        cache = {}
        first = None
        raw = [[f"{op}[{22 * lane + j}]" for j in range(21)] for op in "uv"]
        start = len(ops)
        inputs = local.rows(gate, add, *raw) if local else raw
        if local_cells is not None:
            local_cells.update(cell_name(op) for _, op, _, _ in ops[start:])
        for row, data in enumerate(inputs):
            parity = lane in pairs and row == 1
            for level, lo, hi in [(1, 0, 2), (3, 2, mid), (5, mid, 6)]:
                if parity and level == cfg.parity_at:
                    data = [
                        y if x == ZERO else x if y == ZERO else gate(max(1, level - 1), "xor2", x, y)
                        for x, y in zip(first, data, strict=True)
                    ]
                elif not row and level == cfg.parity_at:
                    first = data
                offsets = [j << lo for j in range(1 << (hi - lo))]
                width = min(limit, len(data) + max(offsets))
                if not lo:
                    sels = [f"oh[{4 * lane + j}]" for j in range(4)]
                elif lo in cache:
                    sels = cache[lo]
                else:
                    decode = 3 if replicas and level == 5 else level
                    controls = [f"sh[{6 * lane + h}]" for h in range(lo, hi)]
                    inv = [gate(decode, "inv", x) for x in controls]
                    if len(controls) == 1:
                        sels = inv + controls
                    else:
                        sels = [
                            gate(
                                decode,
                                "and" + str(hi - lo),
                                *(x if (j >> h) & 1 else inv[h] for h, x in enumerate(controls)),
                            )
                            for j in range(len(offsets))
                        ]
                    cache[lo] = sels
                # Sparse carry columns consume no select fanout until they can be reached.
                fan = []
                for sel, d in zip(sels, offsets):
                    live = [i for i, x in enumerate(data) if x != ZERO and i + d < width]
                    fan.append(dict(zip(live, distribute(level, sel, len(live), 8), strict=True)))
                data = [
                    route(
                        level,
                        [
                            (data[j - d], fan[r][j - d])
                            for r, d in enumerate(offsets)
                            if j - d in fan[r]
                        ],
                        cfg.invert and level == 5,
                    )
                    for j in range(width)
                ]
            if parity:
                data += [ZERO] * (84 - len(data))
            else:
                signs = distribute(7, neg[lane], 84)
                data = [
                    y if x == ZERO else gate(7, "xnor2" if cfg.invert else "xor2", x, y)
                    for x, y in zip(data, signs)
                ] + signs[len(data) : 80]
                for j, x in enumerate(signs[-4:]):
                    alias = f"alias{lane}k{row}b{j}"
                    ops.append((7, "alias", (x,), (alias,)))
                    data.append(alias)
            rows.append(data)

    if k16:
        return k16.finish(ops, gate, add, rows, correction)

    def compress(level, triple, pair=None):
        result = []
        for j, bits in enumerate(zip(*triple)):
            low = cfg.early if cfg.low is None else cfg.low
            stage = 8 if level == 9 and (j < low or j >= 84 - cfg.early) else level
            if pair is not None and j < limit:
                x, p, t = (bits[i] for i in pair)
                # p is parity of the uncomplemented pair, invariant to their common sign.
                # When p=1 carry follows t, otherwise both bits equal x.
                s = gate(stage, "xnor2" if cfg.invert else "xor2", p, t)
                co = gate(stage, "mux2", *((t, x) if cfg.invert else (x, t)), p)
                result.append((s, co))
            elif pair is not None:
                # Both high bits of the pair equal its sign.
                result.append((bits[pair[2]], bits[pair[0]]))
            else:
                result.append(add(stage, *bits))
        return [[s for s, c in result], [ZERO] + [c for s, c in result[:-1]]]

    for level in () if full else (8, 9):
        nxt = []
        for i in range(0, len(rows) - 2, 3):
            pair = None
            if cfg.parity_at and level == 8:
                pair = (0, 1, 2) if i % 2 == 0 else (1, 2, 0)
            nxt.extend(compress(level, rows[i : i + 3], pair))
        rows = nxt + rows[len(rows) // 3 * 3 :]
    if feedback:
        # Extend before the tail. M has stable sign columns at the 11->8 cut.
        # A single aligned product already has its final sign at column 80.
        rows = [row + [row[-1]] * (width_bits - len(row)) for row in rows]
        correction += [ZERO] * (width_bits - len(correction))
    a, b = reduce_tail(compress, rows, correction)
    if feedback:
        return emit(ops, a + b, local, feedback=True)
    out = robust_3(gate, a, b)
    return emit(ops, out, local)


def emit(ops, out, local=None, *, feedback=False):
    # Keep the reference's replicated high sign columns for V. Merge repeated
    # compressors and split the last FA exactly as in small.py and mapfa.py.
    gates, reps, seen = [], {}, {}
    for level, op, args, outputs in sorted(ops, key=lambda x: x[0]):
        args = tuple(reps.get(x, x) for x in args)
        if op == "alias" and "k1" not in outputs[0]:
            reps[outputs[0]] = args[0]
            continue
        if level >= 7 and op in ("ha", "fa"):
            key = (level, op, args)
            if key in seen:
                reps.update(zip(outputs, seen[key]))
                continue
            seen[key] = outputs
        keep_fa = feedback and local and local.csa_cut == 12 and not local.split
        if level == 13 and op == "fa" and not keep_fa:
            a, b, c = args
            s, k = outputs

            def final(kind, *ins, target=None):
                net = target or f"e{len(gates)}"
                gates.append((13, kind, ins, (net,)))
                return net

            # Cross the S3/S4 cut with p, gen and c. Sum and carry finish in S4.
            split = local and local.split
            if split:
                p = f"pre{len(gates)}"
                gates.append((12, "xor2", (a, b), (p,)))
                gen = f"pre{len(gates)}"
                gates.append((12, "and2", (a, b), (gen,)))
            else:
                p = final("xor2", a, b)
            final("xor2", p, c, target=s)
            if not split:
                gen = final("and2", a, b)
            final("inv", final("a21oi", p, c, gen), target=k)
        else:
            gates.append((level, op, args, outputs))

    # Every live bit crossing a cut gets one DFF. This also handles carry bits
    # whose column crosses the boundary between early and late regions.
    if feedback:
        out = [reps.get(x, x) for x in out]
    last, birth = {x: 23 for x in out if x != ZERO}, {}
    for level, op, args, outputs in gates:
        for x in args:
            if x != ZERO:
                last[x] = max(level, last.get(x, 0))
        for y in outputs:
            birth[y] = level
    code = front()
    net = {x: x for x in last if x not in birth}
    net[ZERO] = ZERO
    old = -1
    cuts = (0, local.align_cut, local.csa_cut, 22) if local else (0, 8, 13, 22)
    if feedback:
        cuts = (*cuts[:3], 13)
    for reg, cut in zip((0, 8, 13, 22), cuts):
        for i, (level, op, args, outputs) in enumerate(gates):
            if old < level <= cut:
                if op in ("alias", "replica"):
                    net[outputs[0]] = net[args[0]]
                    continue
                code.append("wire " + ", ".join(outputs) + ";")
                code.append(instance(op, f"g{level}_{i}", [net[x] for x in args] + list(outputs)))
                net.update({x: x for x in outputs})
        live = [x for x, m in last.items() if birth.get(x, 0) <= cut < m]
        for j, x in enumerate(live):
            r = f"r{reg}_{j}"
            q = f"y[{out.index(x)}]" if cut == 22 else "q" + r
            if cut != 22:
                code.append("wire " + q + ";")
            code.append(instance("ff", r, ["clk", net[x], q]))
            net[x] = q
        old = cut
    if feedback:
        from feedback_o import append_bank

        append_bank(code, [net[x] for x in out])
    return "\n".join(code + ["endmodule", ""])
