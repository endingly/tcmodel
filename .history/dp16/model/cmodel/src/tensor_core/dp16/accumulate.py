"""Unscaled S7 root + same-batch C to D. Explicit FF cuts and bit-level RNE."""
from dataclasses import dataclass


@dataclass
class Result:
    data: list
    valid: str
    stages: list


class Arithmetic:
    """Fold constant pins before mapping. None and True stand for zero and one."""
    def __init__(self, graph):
        self.g = graph

    def inv(self, a):
        if a is None:
            return True
        return None if a is True else self.g.inv(a)

    def land(self, *args):
        if None in args:
            return None
        return self.g.tree([x for x in args if x is not True], 'AND2x2') or True

    def lor(self, *args):
        return True if True in args else self.g.tree(args)

    def xor(self, a, b):
        if a == b:
            return None
        if True in (a, b):
            return self.inv(b if a is True else a)
        return self.g.xor(a, b)

    def mux(self, sel, a, b):
        if a == b or sel is True:
            return a
        if sel is None:
            return b
        if a is True:
            return self.lor(sel, b)
        if b is True:
            return self.lor(self.inv(sel), a)
        return self.g.choose([(a, sel), (b, self.inv(sel))])

    def select(self, sel, yes, no):
        assert len(yes) == len(no)
        return [self.mux(sel, a, b) for a, b in zip(yes, no)]

    @staticmethod
    def number(x, width):
        return [True if x >> i & 1 else None for i in range(width)]

    def plus(self, a, b, cin=None):
        assert len(a) == len(b)
        p = [self.xor(x, y) for x, y in zip(a, b)]
        gen = [self.land(x, y) for x, y in zip(a, b)]
        gen[0] = self.lor(gen[0], self.land(p[0], cin))
        prop = p.copy()
        step = 1
        while step < len(a):
            for i in range(len(a)-1, step-1, -1):
                if all(isinstance(x, str) for x in (prop[i], gen[i-step], gen[i])):
                    gen[i] = self.g.gate('AO21x1', A1=prop[i], A2=gen[i-step], B=gen[i])
                else:
                    gen[i] = self.lor(gen[i], self.land(prop[i], gen[i-step]))
                if i >= 2*step:
                    prop[i] = self.land(prop[i], prop[i-step])
            step *= 2
        return [self.xor(x, y) for x, y in zip(p, [cin]+gen[:-1])], gen[-1]

    def minus(self, a, b):
        return self.plus(a, [self.inv(x) for x in b], True)

    def tree(self, bits, op='OR'):
        row = list(dict.fromkeys(bits))
        if None in row or True in row:
            return (self.lor if op == 'OR' else self.land)(*row)
        while len(row) > 2:
            tmp = []
            for i in range(0, len(row), 5):
                chunk = row[i:i+5]
                if len(chunk) > 2:
                    tmp.append(self.g.gate(f'{op}{len(chunk)}x1', **dict(zip('ABCDE', chunk))))
                else:
                    tmp.append((self.lor if op == 'OR' else self.land)(*chunk))
            row = tmp
        return (self.lor if op == 'OR' else self.land)(*row)

    def jam(self, data, shift, parallel, fill=None, tap=None):
        # The high operand is exact. If the other operand loses bits,
        # jam below both possible cancellation guard positions.
        all_bits = self.tree([x for x in data if x]) if parallel else None
        lost = []
        for i, control in enumerate(shift[:7]):
            step = 1 << i
            lo = self.tree([x for x in data[:step] if x]) if parallel else self.lor(*data[:step])
            lost.append(self.land(control, lo))
            data = self.select(control, data[step:]+[fill]*step, data)
        if tap is not None:
            tap.extend(data)
        far = self.lor(*shift[7:])
        if parallel:
            low = self.tree([x for x in lost+[data[0], self.land(far, all_bits)] if x])
        else:
            low = self.lor(*lost, data[0], self.land(far, self.lor(*data)))
        return [low]+[self.land(self.inv(far), x) for x in data[1:]]

    def leading_shift(self, a, parallel):
        # Count leading zeroes. For zero the result is ignored.
        suffix = a.copy()
        step = 1
        while step < len(a):
            for j in range(len(a)-step):
                suffix[j] = self.lor(suffix[j], suffix[j+step])
            step *= 2
        lead = [self.land(v, self.inv(h)) for v, h in zip(a, suffix[1:])]+[a[-1]]
        reduce_or = self.tree if parallel else lambda xs: self.lor(*xs)
        shift = [reduce_or([x for i, x in enumerate(lead) if (len(a)-1-i) >> j & 1])
                 for j in range(7)]
        return shift, self.inv(suffix[0])


def c_source(g):
    raw = [g.source('c', i) for i in range(32)]
    for j in range(1, 33):
        k, name, pins = g.cells[-j]
        g.cells[-j] = (k, 'ctrl_c'+name, pins)
    return raw


def add_to_d(g, root, cuts, early=None, fast=False, pair=None, rank=None):
    """F+7 captures S7 and C. One new result per edge, fixed cuts per instance."""
    g.cells[:] = [(k, 's7'+n[3:] if n.startswith('dst') else n, p) for k, n, p in g.cells]
    run = next(w for w, field in g.src.items() if field == ('run', 0))
    raw = c_source(g) if pair is None else pair.raw
    parallel = fast == "parallel"
    alu = Arithmetic(g)
    land, lor, inv = alu.land, alu.lor, alu.inv
    number, select = alu.number, alu.select
    stages = []
    state = {'valid': root.valid}

    def edge(label):
        if label not in cuts and label != 'dst':
            return
        stages.append(label)
        memo = {}
        def reg(x):
            if x is None or x is True:
                return x
            if x not in memo:
                memo[x] = g.reg(label, x)
            return memo[x]
        state['valid'] = land(run, state['valid'])
        for k, v in state.items():
            state[k] = [reg(x) for x in v] if isinstance(v, list) else reg(v)

    # Decode C. A missing C is the additive -0 identity for both zero signs.
    sr, zr, ir, nr, _, integer = root.status
    desc = early.descriptor if early else root.desc
    enabled, sat = desc[20], root.desc[15]
    half = inv(lor(*desc[13:15]))
    c = [land(enabled, x) for x in raw]
    sc = lor(inv(enabled), alu.mux(half, c[15], c[31]))
    field = select(half, c[10:15]+[None]*3, c[23:31])
    frac = select(half, [None]*13+c[:10], c[:23])
    hidden, nz = lor(*field), lor(*frac)
    special = alu.mux(half, land(*field[:5]), land(*field))
    ic, nc = land(special, inv(nz)), land(special, nz)
    def advance(stage, *fields):
        memo = {}
        def store(x):
            if x is None or x is True:
                return x
            if x not in memo:
                memo[x] = g.reg(stage, x)
            return memo[x]
        return [[store(x) for x in f] if isinstance(f, list) else store(f) for f in fields]

    shift = desc[16:20]
    if early:
        c, sc, nc, ic, half, field, frac, hidden, shift = advance(
            's6', c, sc, nc, ic, half, field, frac, hidden, shift)
    if parallel and not early:
        # Select already-corrected exponents. With C disabled a zero code is
        # harmless: the common exponent is >=1 and the C magnitude is zero.
        def exponent(bits):
            return [lor(bits[0], inv(alu.tree(bits[1:])))]+bits[1:]
        ec_input = [g.choose([(h, land(enabled, inv(desc[13]))),
                              (s, land(enabled, desc[13]))])
                    for h, s in zip(exponent(raw[10:15])+[None]*3, exponent(raw[23:31]))]
    else:
        ec_input = [lor(field[0], inv(hidden))]+field[1:]
    ec = alu.minus(ec_input+[None]*2, shift+[None]*6)[0]
    if early:
        c, sc, nc, ic, half, frac, hidden, ec = advance(
            's7', c, sc, nc, ic, half, frac, hidden, ec)
    if pair is not None:
        # Recovery consumed C by exact cancellation. Suppress both alignment inputs.
        enabled_c = inv(pair.cancel7)
        ec = [land(x,enabled_c) for x in ec]
        frac = [land(x,enabled_c) for x in frac]
        hidden = land(hidden,enabled_c)
        sc = lor(sc,pair.cancel7)
    nan = lor(nr, nc, land(ir, ic, alu.xor(sr, sc)))
    inf = lor(ir, ic)
    inf_sign = alu.mux(ir, sr, sc)
    one = number(1, 10)
    bias = [True]*4+[root.desc[13] if parallel else inv(half)]*3+[None]*3
    er = select(zr, one, alu.plus(root.exponent, bias)[0])
    # Exact signed 33-bit integer total. Clamp or wrap only after addition.
    isum, _ = alu.plus(root.payload[:32]+[root.payload[31]], c+[c[31]])
    overflow = land(sat, alu.xor(isum[31], isum[32]))
    clamp = [inv(isum[32])]*31+[isum[32]]
    state.update(sr=sr, sc=sc, nan=nan, inf=inf, inf_sign=inf_sign, half=half,
                 intout=select(overflow, clamp, isum[:32]), integer=integer,
                 a=[land(inv(zr), b) for b in root.payload], b=frac+[hidden], er=er, ec=ec)
    edge('decode')

    # Signed ten-bit exponent differences cannot overflow for legal S7 roots.
    er, ec = state.pop('er'), state.pop('ec')
    rc = alu.minus(er, ec)[0]
    cr = alu.minus(ec, er)[0]
    dr = alu.minus(one, er)[0]
    dc = alu.minus(one, ec)[0]
    def distance(other_high, d, bottom):
        candidate = select(other_high, d, bottom)
        return [land(inv(candidate[-1]), x) for x in candidate[:-1]]
    anchor = select(rc[-1], ec, er)
    anchor = select(land(inv(dr[-1]), inv(dc[-1])), one, anchor)
    state.update(anchor=anchor, da=distance(dc[-1], cr, dr), db=distance(dr[-1], rc, dc))
    if rank and rank.share_align:
        rank.share_distance(state)
    edge('distance')
    state['a'] = alu.jam([None]*2+state['a'], state.pop('da'), parallel)
    plain_b = [] if rank and rank.borrow else None
    if rank and rank.share_align:
        fill=land(rank.on[8],state['b'][-1])
        state['b'] = alu.jam([None]*62+state['b'],state.pop('db'),parallel,fill,plain_b)
    else:
        state['b'] = alu.jam([None]*63+state['b'], state.pop('db'), parallel)
    if rank and rank.share_cpa:
        rank.share_rows(state,plain_b)
    edge('align')

    a, b, sr, sc = (state.pop(k) for k in ('a', 'b', 'sr', 'sc'))
    total, cout = alu.plus(a, b)
    ab, greater_equal = alu.minus(a, b)
    ba, _ = alu.minus(b, a)
    sub = alu.xor(sr, sc)
    if rank and rank.share_cpa:
        if rank.dual:
            sub = lor(sub,rank.on[9])
            state['rank_sign'] = ab[77]
            greater_equal = alu.mux(rank.on[9],inv(ab[77]),greater_equal)
        else:
            sub = land(sub, inv(rank.on[9]))
    state.update(mag=select(sub, select(greater_equal, ab, ba)+[None], total+[cout]),
                 sign=alu.mux(greater_equal, sr, sc), both_neg=land(sr, sc))
    edge('add')
    if rank:
        rank.header(state['mag'][:78] if rank.share_cpa else rank.q,state.pop('rank_sign',None))
        for label in rank.labels[9:-2]:
            edge(label)
    lz, zero = alu.leading_shift(state['mag'], parallel)
    # Clamp normalization at the target normal/subnormal boundary.
    anchor_proxy = state['anchor']
    diff, ge = alu.minus(state['anchor'], lz+[None]*3)
    if rank and rank.parallel:
        ge = rank.clamp(state['mag'],state['anchor'])
    state.update(shift=select(ge, lz, state.pop('anchor')[:7]),
                 exp=[land(ge, x) for x in diff], zero=zero)
    if fast:
        # Coarse normalization thresholds in parallel with binary leading position.
        # A low exponent clamps the left shift even for a deeply cancelled result.
        large = state['mag']
        high = lor(*large[56:], inv(lor(*anchor_proxy[5:])))
        mid = lor(*large[24:], inv(lor(*anchor_proxy[6:])))
        enables = [high, land(inv(high), mid), inv(mid)]
        state['mag'] = [g.choose([(large[i-j*32], e) for j, e in enumerate(enables) if i >= 32*j])
                        for i in range(88)]
        state['shift'] = state['shift'][:5]
        state['keeps'] = [inv(x) for x in state['shift']]
    if rank and rank.share_pack and rank.fast:
        rank.shared_finish(state)
    edge('lead')
    mag = state.pop('mag')
    keeps = state.pop('keeps', [])
    for j, sel in enumerate(state.pop('shift')):
        step = 1 << j
        if fast:
            mag = [g.choose([(x, keeps[j]), (mag[i-step] if i >= step else None, sel)])
                   for i, x in enumerate(mag)]
        else:
            mag = select(sel, [None]*step+mag[:-step], mag)
    state['mag'] = mag
    edge('norm')

    # Normalized leading bit shares the low exponent position; the addition
    # accounts for subnormal promotion, binade carry and overflow in one RNE.
    def rounded(fbits, ebits):
        mag = state['mag']
        shift = 87-fbits
        sticky = alu.tree(mag[:shift-1]+[mag[shift]]) if fast else lor(*mag[:shift-1], mag[shift])
        up = land(mag[shift-1], sticky)
        significand = mag[shift:]
        exp = state['exp']
        if fast:
            frac = significand[:fbits]
            inc, _ = alu.plus(frac, number(1, fbits))
            # All retained fraction bits set implies odd, so guard alone decides carry.
            carry = alu.tree(frac+[mag[shift-1]], 'AND')
            bigger = alu.plus(exp, number(1, 10))[0]
            twice = alu.plus(exp, number(2, 10))[0]
            e = select(carry, select(significand[-1], twice, bigger),
                       select(significand[-1], bigger, exp))
            value = select(up, inc, frac)+e
        else:
            base = significand[:fbits]+exp
            bump = [None]*fbits+[significand[-1]]+[None]*9
            value, _ = alu.plus(base, bump, up)
            e = value[fbits:]
        # With exp>=1 a nonzero result is normal. At exp=limit-2 a
        # rounding carry produces the infinity bit pattern without clamping.
        large = (land(inv(state['zero']), lor(lor(*exp[ebits:]), land(*exp[1:ebits])))
                 if fast else lor(lor(*e[ebits:]), land(*e[:ebits])))
        infinity = lor(large, state['inf'], state['nan'])
        finite = [land(inv(state['zero']), v) for v in value[:fbits+ebits]]
        limit = [None]*(fbits-1)+[state['nan']]+[True]*ebits
        body = select(infinity, limit, finite)
        sign = alu.mux(state['zero'], state['both_neg'], state['sign'])
        sign = land(inv(state['nan']), alu.mux(state['inf'], state['inf_sign'], sign))
        return body+[sign]+[None]*(31-fbits-ebits)
    if rank and rank.share_pack and not rank.fast:
        rank.shared_finish(state)
    floating = select(state['half'], rounded(10, 5), rounded(23, 8))
    result = select(state['integer'], state['intout'], floating)
    if rank and not rank.share_pack:
        result = select(rank.on[11+rank.extra],rank.finish(),result)
    state = dict(valid=state['valid'], data=result)
    edge('dst')
    return Result(state['data'], state['valid'], stages)
