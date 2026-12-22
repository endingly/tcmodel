"""ASAP7 bit graph for four UE8M0 blocks. C and S5 arrive at the same edge."""

from itertools import combinations

from accumulate import Arithmetic
from finalize import increment
from ue4_hw import Ue4


class Rank78(Arithmetic):
    def __init__(self, g, s5, pair, variant, ue4=None):
        super().__init__(g)
        self.variant = variant
        self.ue4 = ue4
        self.s5 = s5
        self.fast = not variant.endswith('raw')
        self.borrow = variant == 'D12n'
        self.parallel = variant.endswith('p') or self.borrow
        self.early = variant.endswith('e') or self.parallel
        self.share_align = variant.startswith('D')
        self.tuned = variant.endswith('t') or self.early
        self.dual = self.tuned and (variant.startswith('B') or variant.startswith('D12'))
        self.share_cpa = variant.startswith(('B', 'D'))
        self.share_pack = not variant.startswith('A')
        self.extra = int(variant[1:3]) - 12
        self.memo = {}
        self.labels = (
            ['s2', 's3', 's4', 's5', 's6', 's7', 'distance', 'align', 'add']
            + ['hold' + chr(97 + i) for i in range(self.extra)]
            + ['lead', 'dst']
        )
        desc = s5.descriptor
        enabled = self.land(
            desc[8],
            desc[9],
            desc[10],
            desc[11],
            True if ue4 else self.inv(desc[12]),
            desc[13],
            self.inv(desc[14]),
        )
        self.on = {5: enabled}
        for n in range(6, 12 + self.extra):
            self.on[n] = self.ff(n, self.on[n - 1])
        # Reuse the valid/run path, but do not confuse this with dual-block selection.
        pair.active5 = self.lor(pair.active5, enabled)
        self.front(s5, pair.raw)

    def ff(self, n, x):
        if isinstance(x, (tuple, list)):
            return [self.ff(n, y) for y in x]
        if x is None or x is True:
            return x
        if (n, x) not in self.memo:
            self.memo[n, x] = self.g.reg(self.labels[n - 2], x)
        return self.memo[n, x]

    def delay(self, x, first, last):
        for n in range(first, last + 1):
            x = self.ff(n, x)
        return x

    def choose(self, sel, rows):
        assert len(sel) == len(rows)
        return [self.g.choose(list(zip(col, sel))) for col in zip(*rows)]

    def ge(self, x, y):
        # Unsigned compare by a balanced generate/equality tree.
        terms = [(self.land(a, self.inv(b)), self.inv(self.xor(a, b))) for a, b in zip(x, y)]
        if self.tuned:
            # Low bit includes equality; AO21 joins independent subtrees.
            terms[0] = self.lor(x[0], self.inv(y[0])), None

            def combine(lo, prop, hi, eq):
                if all(isinstance(t, str) for t in (lo, hi, eq)):
                    gen = self.g.gate('AO21x1', A1=eq, A2=lo, B=hi)
                else:
                    gen = self.lor(hi, self.land(eq, lo))
                return gen, self.land(eq, prop)

            while len(terms) > 1:
                terms = [combine(*a, *b) for a, b in zip(terms[::2], terms[1::2])] + (
                    terms[-1:] if len(terms) % 2 else []
                )
            return terms[0][0]
        while len(terms) > 1:
            pairs = zip(terms[::2], terms[1::2])
            terms = [
                (self.lor(h, self.land(e, g)), self.land(e, p)) for (g, p), (h, e) in pairs
            ] + (terms[-1:] if len(terms) % 2 else [])
        return self.lor(*terms[0])

    def ranking(self, rows):
        # Stable tie break by original block index. pred[i][j] = j precedes i.
        pred = [[None] * 4 for _ in rows]
        for i, j in combinations(range(4), 2):
            pred[j][i] = self.ge(rows[j], rows[i])
            pred[i][j] = self.inv(pred[j][i])

        def rank(i, k):
            xs = [x for x in pred[i] if x]
            return self.lor(
                *(
                    self.land(*(x if j in subset else self.inv(x) for j, x in enumerate(xs)))
                    for subset in combinations(range(3), k)
                )
            )

        return [[rank(i, k) for i in range(4)] for k in range(4)]

    def addc(self, x, k):
        return self.plus(x, self.number(k, len(x)))[0]

    def front(self, s5, raw):
        ff, inv, lor, land = self.ff, self.inv, self.lor, self.land
        src = {pos: w for w, pos in self.g.src.items()}
        sf = [[src['scales', i * 8 + k] for k in range(8)] for i in range(8)]
        invalid = self.delay(lor(*(land(*x) for x in sf)), 2, 5)
        sums = ff(2, [self.g.cpa(a + [None], b + [None]) for a, b in zip(sf[::2], sf[1::2])])
        rank = ff(3, self.ranking(sums))
        u = [self.choose(sel, ff(3, sums)) + [None] for sel in rank]
        # Exponents are biased by 320 throughout the prefix network.
        x = ff(4, [self.addc(v, 64) for v in u])
        adj = ff(4, [self.addc(v, 64 - 13 * i) for i, v in enumerate(u)])
        prefix, winners = [], []
        x4 = x
        for i in range(4):
            wins = [
                land(
                    *(
                        self.ge(v, y) if j > k else inv(self.ge(y, v))
                        for k, y in enumerate(adj[: i + 1])
                        if k != j
                    )
                )
                for j, v in enumerate(adj[: i + 1])
            ]
            winners.append(wins)
            prefix.append(adj[0] if not i else self.choose(wins, adj[: i + 1]))
        x, pre, perm = ff(5, x), ff(5, prefix), self.delay(rank, 4, 5)

        # S6 late C and 13-bit signed blocks, after CPA, never from pre-CPA halves.
        slots = [s5.rows[0][16 * i : 16 * i + 13] for i in range(4)]
        blocks = ff(6, [self.choose(sel, slots) for sel in perm])
        c = [land(s5.descriptor[20], v) for v in raw]
        field = c[23:31]
        has = lor(*field)
        ec = [lor(field[0], inv(has))] + field[1:] + [None] * 2
        if self.tuned:
            ec[0] = lor(inv(s5.descriptor[20]), raw[23], inv(self.tree(raw[24:31])))
        ce = self.addc(ec, 170)
        if self.fast:
            # Move the constant to the known side, using the offset format (field+256).
            # Each P[k] picks an adjusted exponent already generated before S5.
            before = [self.ge(ec[:8] + [True, None], ff(5, self.addc(v, 86))) for v in x4]
        else:
            before = [self.ge(ce, v) for v in x]
        count = (
            [inv(before[0])]
            + [land(before[i - 1], inv(before[i])) for i in range(1, 4)]
            + [before[-1]]
        )
        options = [ce]
        for i in range(4):
            cand = self.addc(ec, 170 - 13 * (i + 1))
            if self.fast:
                threshold = (
                    ff(
                        5,
                        self.choose(
                            winners[i], [self.addc(v, 86 + 13 * (i + 1)) for v in adj[: i + 1]]
                        ),
                    )
                    if i
                    else ff(5, self.addc(adj[0], 99))
                )
                take = self.ge(ec[:8] + [True, None], threshold)
            else:
                take = self.ge(cand, pre[i])
            options.append(self.select(take, cand, pre[i]))
        ac = self.choose(count, options)
        special = land(*field)
        neg_flags = s5.fp4_flags[::2]
        if self.ue4:
            start = len(self.g.cells)
            branch = Ue4(self, sf, slots, ec, ce, self.ue4)
            self.ue4_regs = {pins['Q'] for _, _, pins in self.g.cells[start:] if 'Q' in pins}
            invalid, neg_flags = branch.flags(invalid, s5.fp4_flags)
        self.flags6 = ff(
            6,
            [
                lor(invalid, land(special, lor(*c[:23]))),
                special,
                c[31],
                land(*neg_flags, lor(inv(s5.descriptor[20]), c[31])),
            ],
        )
        neg = c[31]
        cmag = c[:23] + [has, None]
        csigned = increment(self.g, [self.xor(v, neg) for v in cmag], neg)[0]
        if self.fast:
            after = [self.addc(v, -26) for v in pre]
            from_block = ff(
                6,
                [
                    self.select(lo, self.minus(v, p)[0][:7], self.minus(v, t)[0][:7])
                    for lo, v, p, t in zip(before, x, pre, after)
                ],
            )
            after = ff(6, after)
        ac, ce, csigned, x, pre, before = ff(6, [ac, ce, csigned, x, pre, before])
        # S7: C uses two budgets but one shift. Pre-C ranks are unchanged.
        if not self.fast:
            after = [self.addc(v, -26) for v in pre]
        base = [
            self.select(lo, p, self.select(self.ge(ac, t), ac, t))
            for lo, p, t in zip(before, pre, after)
        ]
        levels = []
        for j in range(6):
            left = before[j] if j < 4 else None
            right = inv(before[j - 2]) if j >= 2 else None
            levels.append(
                self.select(
                    left,
                    base[j] if j < 4 else ac,
                    self.select(right, base[j - 2] if j >= 2 else ac, ac),
                )
            )
        if self.ue4:
            levels = [self.select(branch.on6, new, old) for new, old in zip(branch.levels, levels)]
        self.levels7 = ff(7, levels)
        if self.fast:
            offsets = [
                self.select(lor(lo, self.ge(v, ac)), prev, self.minus(k[:7], ac[:7])[0])
                for lo, v, prev, k in zip(before, after, from_block, x)
            ]
            offsets.append(self.minus(ce[:7], ac[:7])[0])
        else:
            offsets = [self.minus(a, b)[0][:7] for a, b in zip(x + [ce], base + [ac])]
        terms = blocks + [csigned]
        if self.share_align:
            co = offsets.pop()[:6]
            if self.ue4:
                co = self.select(branch.on6, branch.co, co)
            self.cs7, self.co7 = ff(7, [terms.pop(), co])
        if self.tuned:
            # Split at the low three bits. Do not register duplicated sign-extension wires.
            rows = []
            for v, o in zip(terms, offsets):
                partial = ff(7, self.left_signed(v, o[:3])[: len(v) + 7])
                rows.append(self.left_signed(partial, ff(7, o[3:]), 3))
        else:
            moved = [self.left_signed(v, o) for v, o in zip(terms, offsets)]
            rows = ff(7, moved)
        while len(rows) > 2:
            rows = self.g.layer(rows)
        if self.ue4:
            rows = [self.select(branch.on7, new, old) for new, old in zip(branch.rows, rows)]
        if self.borrow:
            # Prepay -2 modulo 2^78; bit 0 uses a HA, every higher bit adds one.
            a, b = rows
            sums = [self.xor(x, y) for x, y in zip(a, b)]
            rows = [
                [sums[0]] + [inv(v) for v in sums[1:]],
                [None, land(a[0], b[0])] + [lor(x, y) for x, y in zip(a[1:-1], b[1:-1])],
            ]
        self.rows8 = ff(8, rows)
        if not self.share_cpa:
            self.q = ff(9, self.g.cpa(*self.rows8))
        self.metadata()

    def left_signed(self, v, d, start=0):
        x = v + [v[-1]] * (78 - len(v))
        for j, sel in enumerate(d, start):
            k = 1 << j
            x = self.select(sel, [None] * k + x[:-k], x)
        return x

    def metadata(self):
        # At S8 prepare the five extra repeat counts. A count >=32 saturates
        # for header extraction only, not for leading-exponent reconstruction.
        z, spans = [], [[None] * 5]
        for j, a in enumerate(self.levels7):
            z.append(self.addc(a, 13 * j - 183))  # highest exponent in group + 126
            if j:
                diff = self.minus(a, self.levels7[j - 1])[0]
                spans.append([self.lor(x, *diff[5:]) for x in diff[:5]])
        self.z8, self.spans8 = self.ff(8, [z, spans])

    def clamp(self, mag, anchor):
        # anchor >= leading shift iff some magnitude bit reaches bit 87
        # after a shift by anchor. Compute alongside the priority encoder.
        return self.tree(
            [self.land(v, self.ge(anchor, self.number(87 - i, 10))) for i, v in enumerate(mag)]
        )

    def share_distance(self, state):
        state['b'] = self.select(self.on[7], self.cs7, [None] + state['b'])
        delta = self.minus(self.number(62, 6), self.co7)[0]
        state['db'] = self.select(self.on[7], delta + [None] * 3, state['db'])

    def share_rows(self, state, plain_b=None):
        a, b = self.rows8
        if self.share_align:
            a, b = self.g.layer([a, b, (plain_b or state['b'])[:78]])
        if self.borrow:
            # With V[0]=0, flip only V[77:1]: subtracting that row adds V+2.
            b = [None] + [self.inv(x) for x in b[1:]]
        elif self.dual:
            # -b modulo 2^78. A shared bidirectional subtractor now forms ±(a+b).
            b = self.minus([None] * 78, b)[0]
        for key, row in zip(('a', 'b'), (a, b)):
            state[key] = self.select(self.on[8], row + [None] * 9, state[key])

    def pad(self, x, bit, d):
        # Bit 0 is sticky. Bit len(x)-1 is the first bit below the boundary.
        if self.fast:
            x, sticky = x[1:], x[0]
        lost = []
        for i, sel in enumerate(d):
            n = 1 << i
            xs = x[:n] + ([bit] if self.fast and n > len(x) else [])
            lost.append(self.land(sel, self.tree([y for y in xs if y])))
            x = self.select(sel, (x[n:] + [bit] * n)[: len(x)], x)
        if self.fast:
            return [self.lor(sticky, self.tree([v for v in lost if v]))] + x
        x[0] = self.tree(lost + [x[0]])
        return x

    def expanded(self, digits, j, spans, combined, has):
        def fill(x, bit, d):
            for i, control in enumerate(d):
                n = 1 << i
                x = self.select(control, (x[n:] + [bit] * n)[: len(x)], x)
            return x

        if not j:
            return [None] * 25 + digits[0]
        # Distance below current digit bottom >24 means sticky, not a header bit.
        low = digits[j - 2] if j >= 2 else [None] * 13
        prev = digits[j - 1]
        cur = digits[j]
        d = spans[j]
        both = combined[j]

        def gated(v, dist, threshold):
            if threshold <= 0:
                return v
            return self.land(v, self.ge(dist, self.number(threshold, len(dist))))

        sticky = [gated(cur[0], d, 25), gated(prev[0], both, 12)] + has[: max(0, j - 2)]
        sticky += [gated(prev[i], d, 12 + i) for i in range(1, 13)]
        sticky += [gated(v, both, i - 1) for i, v in enumerate(low)]
        second = fill(low[2:], prev[0], spans[j - 1])
        first = fill(second + prev, cur[0], d)
        return [self.tree([v for v in sticky if v])] + first + cur

    def header(self, q, ab_sign=None):
        # group j spans physical bits 13j-1 ... 13j+11. A replicated bit
        # belongs to the UPPER group; its copies run downwards from that bit.
        topstage = 11 + self.extra
        n = 10 if self.share_cpa else 9
        if self.dual:
            sign = ab_sign
            mag = q[:77]
        else:
            sign = q[77]
            mag = increment(self.g, [self.xor(x, sign) for x in q[:77]], sign)[0]
        mag, sign = self.delay([mag, sign], n + 1, topstage - 1)
        self.magnitude, self.signbit = mag, sign
        spans, z = self.delay([self.spans8, self.z8], 9, topstage - 1)
        digits = [([None] + mag)[i : i + 13] for i in range(0, 78, 13)]

        def group(j):
            return digits[j] if j >= 0 else [None] * 13

        has = [self.tree(d) for d in digits]
        en = [self.land(x, self.inv(self.lor(*has[i + 1 :]))) for i, x in enumerate(has)]
        if self.tuned:
            combined = [
                self.plus(x + [None], y + [None])[0]
                for x, y in zip(self.spans8, [[None] * 5] + self.spans8[:-1])
            ]
            combined = self.delay(combined, 9, topstage - 1)
        heads, shifts, exps = [], [], []
        for j, digit in enumerate(digits):
            if self.tuned:
                heads.append(self.expanded(digits, j, spans, combined, has))
            else:
                below = group(j - 2)
                sticky = self.lor(*below[:2], *has[: max(0, j - 2)])
                lower = self.pad([sticky] + below[2:], group(j - 1)[0], spans[max(0, j - 1)])
                lower = self.pad(lower + group(j - 1), digit[0], spans[j])
                heads.append(lower + digit)
            if self.early:
                valid = [
                    self.land(x, self.inv(self.tree([y for y in digit[k + 1 :] if y])))
                    for k, x in enumerate(digit)
                ]

                def code(bias, width):
                    return [
                        self.tree(
                            [x for k, x in enumerate(valid) if x and (12 - k + bias) >> i & 1]
                        )
                        for i in range(width)
                    ]

                lz = code(0, 4)
                normal = self.land(
                    self.inv(z[j][-1]),
                    self.lor(
                        *[
                            self.land(x, self.ge(z[j], self.number(12 - k, 10)))
                            for k, x in enumerate(digit)
                            if x
                        ]
                    ),
                )
            else:
                lz = self.leading_shift(digit, True)[0][:4]
            exp, ge = self.minus(z[j], lz + [None] * 6)
            if not self.early:
                normal = self.land(ge, self.inv(z[j][-1]))
            subshift = self.addc(z[j], 25)
            subshift = [self.land(x, self.inv(subshift[-1])) for x in subshift[:6]]
            normshift = code(25, 6) if self.early else self.addc(lz + [None] * 2, 25)
            shifts.append(self.select(normal, normshift, subshift))
            exps.append([self.land(x, normal) for x in exp])
        head, sh, exp, zero = (
            self.choose(en, heads),
            self.choose(en, shifts),
            self.choose(en, exps),
            self.inv(self.lor(*has)),
        )
        if self.share_pack and self.fast:
            nan, inf, inf_sign, negzero = self.delay(self.flags6, 7, topstage - 1)
            if self.early:
                # r >= 32 iff both leading shift and signed exponent budget >= 7.
                sh[5] = self.tree(
                    [
                        self.land(
                            hit,
                            self.inv(self.tree(d[6:])),
                            self.inv(e[-1]),
                            self.ge(e, self.number(7, 10)),
                        )
                        for hit, d, e in zip(en, digits, z)
                    ]
                )
            coarse = self.select(sh[5], [None] * 57 + head[:31], [None] * 25 + head + [None] * 25)
            self.packet = dict(
                mag=coarse,
                shift=sh[:5],
                keeps=[self.inv(x) for x in sh[:5]],
                exp=exp,
                zero=zero,
                sign=sign,
                nan=nan,
                inf=inf,
                inf_sign=inf_sign,
                both_neg=negzero,
            )
        else:
            self.head, self.sh, self.exp, self.zero, self.sign = self.ff(
                topstage, [head, sh, exp, zero, sign]
            )
            self.nan, self.inf, self.inf_sign, self.negzero = self.delay(self.flags6, 7, topstage)
            width = self.g.shift(self.head, self.sh, 0, 63)
            self.mag = [self.tree(width[:38])] + [None] * 62 + width[38:]
            self.packet = dict(
                mag=self.mag,
                exp=self.exp,
                zero=self.zero,
                sign=self.sign,
                nan=self.nan,
                inf=self.inf,
                inf_sign=self.inf_sign,
                both_neg=self.negzero,
            )

    def shared_finish(self, state):
        en = self.on[11 + self.extra - int(self.fast)]
        for key, val in self.packet.items():
            old = state[key]
            state[key] = (
                self.select(en, val, old) if isinstance(old, list) else self.mux(en, val, old)
            )

    def finish(self):
        m = self.mag[64:]
        up = self.land(self.mag[63], self.lor(m[0], self.mag[0]))
        frac, carry = self.plus(m[:23], self.number(1, 23))
        inc = self.select(up, frac, m[:23])
        base = self.exp
        # For a subnormal with all fraction bits set, carry adds one, not two.
        exp = self.select(
            self.land(carry, up),
            self.select(m[-1], self.addc(base, 2), self.addc(base, 1)),
            self.select(m[-1], self.addc(base, 1), base),
        )
        overflow = self.land(self.inv(self.zero), self.lor(*base[8:], self.land(*base[1:8])))
        body = self.select(
            self.lor(overflow, self.inf, self.nan),
            [None] * 22 + [self.nan] + [True] * 8,
            inc + exp[:8],
        )
        sign = self.mux(self.inf, self.inf_sign, self.mux(self.zero, self.negzero, self.sign))
        return body + [self.land(sign, self.inv(self.nan))]
