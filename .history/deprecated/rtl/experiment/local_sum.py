"""Local carry propagation on the two unsigned outputs of the fixed Dadda lane."""

from dataclasses import dataclass

from backend import ZERO


@dataclass(frozen=True)
class Local:
    bits: int
    stage: int = 1
    adder: str = "ripple"
    align_cut: int = 8
    csa_cut: int = 13
    replicate: int = 0
    split: bool = False

    def __post_init__(self):
        if self.adder not in {"ripple", "prefix", "alternating", "pair", "negative"}:
            raise ValueError(self.adder)
        if self.stage not in (1, 2) or not 2 <= self.bits <= 21:
            raise ValueError("invalid local stage or block size")
        if not self.full and self.adder != "ripple":
            raise ValueError("only ripple blocks in the segmented sweep")
        if self.replicate and self.align_cut != 3:
            raise ValueError("control replicas require a cut after the middle router")
        if self.split and self.csa_cut != 12:
            raise ValueError("the split FA requires a cut after level 12")

    @property
    def full(self):
        return self.bits == 21

    def rows(self, gate, add, u, v):
        # V[0] is tied low by simpled72_0. V already has its correct weight.
        v[0] = ZERO
        level = self.stage - 1
        sums, carries = [], [ZERO] * 22
        for lo in range(0, 21, self.bits):
            hi = min(21, lo + self.bits)
            pairs = [(u[j], v[j]) for j in range(lo, hi)]
            carry = ZERO
            if self.adder != "ripple":
                if lo == 0:
                    sums.append(u[0])
                    pairs = pairs[1:]
                if self.adder in ("pair", "negative"):
                    partial, carry = paired_prefix(gate, level, pairs, self.adder == "negative")
                else:
                    partial, carry = prefix_sum(gate, level, pairs, self.adder == "alternating")
                sums.extend(partial)
            else:
                for x, y in pairs:
                    s, carry = add(level, x, y, carry)
                    sums.append(s)
            carries[hi] = carry
        if self.full:
            return [sums + [carries[21]]]
        return [sums + [ZERO], carries]


def prefix_sum(gate, level, pairs, alternate):
    """Parallel prefix with distance doubling. Drop unused group propagates."""

    def g(op, *args):
        return gate(level, op, *args)

    p = [g("xor2", x, y) for x, y in pairs]
    prop = [g("or2", x, y) for x, y in pairs] if alternate else p.copy()
    gen = [g("and2", x, y) for x, y in pairs]
    inverted = False
    d = 1
    while d < len(gen):
        for j in reversed(range(d, len(gen))):
            merged = g("o21ai" if inverted else "a21oi", prop[j], gen[j - d], gen[j])
            gen[j] = merged if alternate else g("inv", merged)
            if j >= 2 * d:
                op = ("nor2" if inverted else "nand2") if alternate else "and2"
                prop[j] = g(op, prop[j], prop[j - d])
        if alternate:
            for j in range(d):
                gen[j] = g("inv", gen[j])
            inverted = not inverted
        d *= 2
    sums = [p[0]] + [g("xnor2" if inverted else "xor2", x, c) for x, c in zip(p[1:], gen)]
    return sums, g("inv", gen[-1]) if inverted else gen[-1]


def paired_prefix(gate, level, pairs, negative):
    """20 active digits. Only compute every other carry in the doubling tree."""
    assert len(pairs) == 20

    def g(op, *args):
        return gate(level, op, *args)

    p = [g("xor2", x, y) for x, y in pairs]
    prop = [g("nor2" if negative else "or2", x, y) if i else ZERO for i, (x, y) in enumerate(pairs)]
    gen = [g("nand2" if negative else "and2", x, y) for x, y in pairs]
    # Pair generation and each subsequent round flip polarity.
    group = [g("o21ai" if negative else "a21oi", prop[i], gen[i - 1], gen[i]) for i in range(1, 20, 2)]
    through = [ZERO] + [
        g("nor2" if negative else "nand2", prop[i], prop[i - 1]) for i in range(3, 20, 2)
    ]
    for d in (1, 2, 4, 8):
        inverted = (d in (1, 4)) != negative
        for j in reversed(range(d, 10)):
            group[j] = g("o21ai" if inverted else "a21oi", through[j], group[j - d], group[j])
            if j >= 2 * d:
                through[j] = g("nor2" if inverted else "nand2", through[j], through[j - d])
        for j in range(d):
            group[j] = g("inv", group[j])

    same, other = ("xnor2", "xor2") if negative else ("xor2", "xnor2")
    sums = [p[0], g(same, p[1], gen[0])]
    for i in range(2, 20, 2):
        prev = group[i // 2 - 1]
        carry = g("a21oi" if negative else "o21ai", g("inv", prop[i]), prev, g("inv", gen[i]))
        sums.extend([g(other, p[i], prev), g(same, p[i + 1], carry)])
    return sums, group[-1] if negative else g("inv", group[-1])
