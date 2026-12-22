"""D.2 alternative full-rate UE4M3 branches for the D12n cell graph."""


def compress(g, rows, limit=2):
    # Work modulo the original width. Identical high columns of a triple can
    # physically share the same counter; carry starts one position later.
    while len(rows) > limit:
        result = []
        stop = len(rows) // 3 * 3
        for j in range(0, stop, 3):
            cache = {}
            s, c = [], [None]
            for pins in zip(*rows[j : j + 3]):
                if pins not in cache:
                    cache[pins] = g.counter(*pins)
                bit, carry = cache[pins]
                s.append(bit)
                c.append(carry)
            result.extend([s, c[:-1]])
        rows = result + rows[stop:]
    return rows


def multiply(r, a, b, width, signed):
    rows = []
    for j, enable in enumerate(b):
        pp = [None] * j + [r.land(enable, x) for x in a]
        rows.append(pp + [pp[-1] if signed else None] * (width - len(pp)))
    return compress(r.g, rows)


class Ue4:
    def __init__(self, r, sf, slots, ec, ce, variant):
        assert variant in ('A', 'B') and r.borrow
        self.r = r
        ff = r.ff
        self.on5 = r.s5.descriptor[12]
        self.on6 = ff(6, self.on5)
        self.on7 = ff(7, self.on6)
        # Legal UE4M3 bytes have bit 7 clear (checked upstream).
        self.nan = r.delay(r.lor(*(r.land(*v[:7]) for v in sf)), 2, 5)
        factors, shifts, self.zero = [], [], []
        for a, b in zip(sf[::2], sf[1::2]):
            self.zero.append(r.delay(r.inv(r.land(r.lor(*a[:7]), r.lor(*b[:7]))), 2, 5))
            ma, mb = ff(2, [x[:3] + [r.lor(*x[3:7])] for x in (a, b)])
            ea, eb = ff(
                2, [r.select(r.lor(*x[3:7]), r.addc(x[3:7], -1), [None] * 4) for x in (a, b)]
            )
            shifts.append(r.delay(r.g.cpa(ea + [None], eb + [None]), 3, 5))
            partial = ff(3, multiply(r, ma, mb, 8, False))
            factors.append(r.delay(r.g.cpa(*partial), 4, 5))

        # S6: field g=max(1,field_C); anchors biased by 320.
        first = r.inv(r.ge(ec, r.number(130, 10)))
        low = r.select(r.ge(ec, r.number(104, 10)), ce, r.number(274, 10))
        high = r.select(r.ge(ec, r.number(182, 10)), r.addc(ec, 118), r.number(300, 10))
        ab, ac, first6 = ff(
            6, [r.select(first, low, r.number(300, 10)), r.select(first, ce, high), first]
        )
        self.levels = [r.select(first6, ac, ab)] * 2 + [ab] * 2 + [r.select(first6, ab, ac)] * 2
        common = ff(6, self.clip(130, ec, 26, True))
        self.co = ff(6, self.clip(130, ec, 52, False))

        # S6..8: four separate signed products. A resolves each 20-bit
        # product locally. B keeps both rows modulo 2^78 through alignment.
        rows = []
        for x, f, s in zip(slots, factors, shifts):
            if variant == 'A':
                pair = ff(6, multiply(r, x, f, 20, True))
                product = r.g.cpa(*pair)
                offset = r.g.cpa(ff(6, s) + [None], common + [None])
                part = ff(7, r.left_signed(product, offset[:3])[:27])
                rows.append(r.left_signed(part, ff(7, offset[3:]), 3))
            else:
                pair = multiply(r, x, f, 78, True)
                for row in pair:
                    part = ff(6, r.left_signed(row, s[:2]))
                    rows.append(r.left_signed(part, ff(6, s[2:]), 2))
        if variant == 'B':
            rows = ff(7, compress(r.g, rows, 3))
            rows = [r.left_signed(v, ff(7, common)) for v in compress(r.g, rows)]
        self.rows = compress(r.g, rows)

    def clip(self, origin, ec, maximum, reverse):
        r = self.r
        width = maximum.bit_length()
        a, b = r.number(origin, 10), ec
        if not reverse:
            a, b = b, a
        diff, nonnegative = r.minus(a, b)
        sat = (
            r.inv(r.ge(ec, r.number(origin - maximum, 10)))
            if reverse
            else r.ge(ec, r.number(origin + maximum, 10))
        )
        return r.select(
            sat, r.number(maximum, width), [r.land(nonnegative, v) for v in diff[:width]]
        )

    def flags(self, invalid, flags):
        r = self.r
        selected = [
            r.mux(r.land(self.on5, zero), neg, nz)
            for zero, nz, neg in zip(self.zero, flags[::2], flags[1::2])
        ]
        return r.mux(self.on5, self.nan, invalid), selected
