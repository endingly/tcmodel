"""S6/S7 from S5; optional MX32 exponent sideband, no new memory ports."""
from dataclasses import dataclass


@dataclass
class Root:
    payload: list
    exponent: list
    status: list
    desc: list
    valid: str


def increment(g, x, enable):
    """Increment in parallel with leading-bit detection."""
    prefix = x.copy()
    step = 1
    while step < len(x):
        for j in range(len(x)-1, step-1, -1):
            prefix[j] = g.both(prefix[j], prefix[j-step])
        step *= 2
    return [g.xor(x[0], enable)]+[g.xor(b, g.both(enable, p))
                                  for b, p in zip(x[1:], prefix)], g.both(enable, prefix[-1])


def highest(g, x):
    # One-hot highest set bit. The all-zero case has no asserted output.
    suffix = x.copy()
    step = 1
    while step < len(x):
        for j in range(len(x)-step):
            suffix[j] = g.tree([suffix[j], suffix[j+step]])
        step *= 2
    return [g.both(bit, g.inv(hi)) for bit, hi in zip(x, suffix[1:])]+[x[-1]]


def base_exponent(g, tag, top):
    # Decode the two types from the real S5 tag. The narrow bases are additive.
    def match(bits, value):
        return g.tree([x if value >> i & 1 else g.inv(x) for i, x in enumerate(bits)], 'AND2x2')

    def constant(choices):
        return [g.tree(s for s, n in choices if n >> j & 1) for j in range(10)]

    left, right = tag[:4], tag[4:8]
    f16 = g.both(match(left, 0), match(right, 0))
    bf16 = g.both(match(left, 1), match(right, 1))
    tf32 = match(left, 3)
    mixed = g.tree([g.both(match(left, i), match(right, 1-i)) for i in (0, 1)])
    low = []
    for operand in (left, right):
        low.append(constant([(match(operand, i), -d) for i, d in enumerate((10, 17, 4, 5, 2), 4)]))
    wide = constant([(f16, -48), (bf16, -317), (tf32, -318), (mixed, -205)])
    dynamic = g.tree([bf16, tf32, mixed])
    correction = [None]*4 + [g.both(t, dynamic) for t in top]+[None]
    a = [g.tree([w, n]) for w, n in zip(wide, low[0])]
    b = [g.tree([w, n]) for w, n in zip(correction, low[1])]
    return g.cpa(a, b), f16


def finalize(g, s5, anticipate, split=False, dual=False, mx=None, pair=None):
    # The previous boundary becomes internal. No scales are used by default.
    g.cells[:] = [(cell, 's5'+name[3:] if name.startswith('dst') else name, pins)
                  for cell, name, pins in g.cells]
    run = next(w for w, field in g.src.items() if field == ('run', 0))
    def reg(stage, data):
        return [g.reg(stage, wire) for wire in data]

    x, desc = s5.rows[0], s5.descriptor
    reject = g.tree([*desc[10:12], g.both(desc[8], desc[9])])
    if mx is not None:
        # Only narrow x1 UE8M0 to FP32. K64 and unsupported scale encodings stay closed.
        scaled = g.tree([g.inv(desc[8]), desc[9], desc[10], g.inv(desc[11]),
                         g.inv(desc[12]), desc[13], g.inv(desc[14])], 'AND2x2')
        reject = g.both(reject, g.inv(scaled))
    if pair is not None:
        reject = g.both(reject, g.inv(pair.active5))
    active = g.both(s5.valid, g.inv(reject))
    valid6 = g.reg('s6', g.both(active, run))
    base, f16 = base_exponent(g, desc, s5.top)
    # Only FP16 x FP16 -> FP32 with zero D shift uses the existing p28 root.
    legacy = g.tree([f16, desc[13], g.inv(desc[14]), g.inv(g.tree(desc[16:20]))], 'AND2x2')
    integer = g.both(desc[8], g.inv(desc[9]))
    nan, pos, neg, all_neg_zero, _ = s5.flags
    if mx is not None:
        corrected, sf_nan = mx
        keep = g.inv(scaled)
        base = [g.choose([(u, keep), (v, scaled)]) for u, v in zip(base, corrected)]
        nan = g.tree([nan, g.both(scaled, sf_nan)])
    invalid = g.tree([nan, g.both(pos, neg)])
    infinity = g.both(g.inv(invalid), g.tree([pos, neg]))
    is_zero = g.inv(g.tree([*x, pos, neg, nan]))
    sign = g.both(g.inv(invalid), g.tree([neg, g.both(is_zero, all_neg_zero),
                                         g.both(x[-1], g.inv(pos))]))

    # S6: Y = X xor sign. Negative numbers require Y+1.
    y = [g.xor(bit, x[-1]) for bit in x]
    magnitude, _ = increment(g, y, x[-1])
    if anticipate:
        # CLZ(Y+1) differs only for a negative power of two, i.e. X = 11..1100..00.
        # Include -1 (Y=0) by treating position -1 as the provisional leader.
        edges = [g.both(lo, g.inv(hi)) for lo, hi in zip(x, x[1:])]
        adjust = g.both(x[-1], g.inv(g.tree(edges)))
        leading = highest(g, y)
        prev = [g.inv(g.tree(y))]+leading[:-1]
    def encode(lead):
        index = [g.tree(v for i, v in enumerate(lead) if i >> j & 1) for j in range(7)]
        shift = [g.tree(v for i, v in enumerate(lead) if (84-i) >> j & 1)
                 for j in range(5 if split else 7)]
        return index+shift

    if anticipate == 'code':
        # Decide between pre-encoded indices. The power-of-two correction
        # now selects 12 wires instead of driving 85 one-hot selectors.
        encoded = [g.choose([(u, g.inv(adjust)), (v, adjust)])
                   for u, v in zip(encode(leading), encode(prev))]
    elif anticipate:
        encoded = encode([g.choose([(u, g.inv(adjust)), (v, adjust)])
                          for u, v in zip(leading, prev)])
    else:
        encoded = encode(highest(g, magnitude))
    index, shift = encoded[:7], encoded[7:]
    if split:
        # A leading bit in 53..84 / 21..52 / 0..20 requires a coarse
        # shift of 0 / 32 / 64. Compute these enables without the binary CLZ.
        if split == 'predict':
            # |X| >= 2^n iff Y has any high bit, or -X carries out of bit n-1.
            def threshold(n):
                return g.tree([g.tree(y[n:]), g.both(x[-1], g.tree(y[:n], 'AND2x2'))])
            upper, at_least_mid = threshold(53), threshold(21)
            enables = [upper, g.both(g.inv(upper), at_least_mid), g.inv(at_least_mid)]
        else:
            upper = g.tree(magnitude[53:])
            middle = g.tree(magnitude[21:53])
            enables = [upper, g.both(g.inv(upper), middle), g.inv(g.tree([upper, middle]))]
        magnitude = [g.choose([(magnitude[i-32*j], sel) for j, sel in enumerate(enables)
                               if i >= 32*j]) for i in range(85)]
    complementary = reg('s6', [g.inv(x) for x in shift]) if dual else None
    magnitude, base = reg('s6', magnitude), reg('s6', base)
    index, shift = reg('s6', index), reg('s6', shift)
    legacy, integer, sign, is_zero, infinity, invalid = reg(
        's6', [legacy, integer, sign, is_zero, infinity, invalid])
    small = reg('s6', x[:32])
    desc = reg('s6', desc)

    # S7: preserve every retained magnitude bit until C for the extended route.
    exp = g.cpa(base, index+[None]*3)
    if dual:
        mant = magnitude
        for j, (sel, keep) in enumerate(zip(shift, complementary)):
            amt = 1 << j
            mant = [g.choose([(bit, keep), (mant[i-amt] if i >= amt else None, sel)])
                    for i, bit in enumerate(mant)]
    else:
        mant = g.shift(magnitude, shift, 0, 85)
    # g.shift implements a left barrel, with high bits truncated.
    guard = mant[56]
    sticky = g.tree(mant[:56])
    up = g.tree([legacy, guard, g.tree([sticky, mant[57]])], 'AND2x2')
    # Carry on all ones is independent of sticky.
    carry = g.tree([legacy, guard, *mant[57:]], 'AND2x2')
    rounded, _ = increment(g, mant[57:], up)
    rounded[-1] = g.tree([rounded[-1], carry])
    merged = [g.both(x, g.inv(legacy)) for x in mant[:57]]+rounded
    final_exp, _ = increment(g, exp, carry)
    for i in range(32):
        merged[i] = g.choose([(small[i], integer), (merged[i], g.inv(integer))])
    # For integers only the low 32 bits are meaningful. Exceptional floats use flags.
    status = [sign, is_zero, infinity, invalid, legacy, integer]
    if pair is not None:
        keep = g.inv(pair.active6)
        def join(normal, paired):
            return [g.choose([(a,keep),(b,pair.active6)]) for a,b in zip(normal,paired)]
        merged = join(merged, pair.payload)
        final_exp = join(final_exp, pair.exponent)
        status = join(status,pair.flags)
    return Root(reg('dst', merged), reg('dst', final_exp),
                reg('dst', status),
                reg('dst', desc), g.reg('dst', g.both(valid6, run)))
