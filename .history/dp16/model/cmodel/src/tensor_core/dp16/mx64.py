"""Dual block32 UE8M0 local S2..S7 datapath. Neither a second CSA tree nor two normalizers."""
from types import SimpleNamespace
from accumulate import Arithmetic, c_source
from finalize import increment


def merge(g,s5,variant):
    alu = Arithmetic(g)
    inv,land,lor,mux,select = alu.inv,alu.land,alu.lor,alu.mux,alu.select
    bits = alu.number
    def reg(stage, xs):
        return [g.reg('s'+str(stage),x) for x in xs]

    wires = {position: net for net,position in g.src.items()}
    sf = [[wires['scales',8*i+j] for j in range(8)] for i in range(4)]
    invalid = lor(*(land(*byte) for byte in sf))
    for stage in range(2,7):
        invalid = g.reg('s'+str(stage),invalid)
    # S2 add unsigned scales; S3 compare and generate both difference directions.
    a,b = [reg(2,g.cpa(x+[None],y+[None])) for x,y in ((sf[0],sf[1]),(sf[2],sf[3]))]
    ab, ge = alu.minus(a,b)
    ba,_ = alu.minus(b,a)
    gap = reg(3,select(ge,ab,ba))
    hi = reg(3,select(ge,a,b))
    lo = reg(3,select(ge,b,a))
    first = g.reg('s3',ge)
    # E = scaleA + scaleB - 256. Anchor E+13, equality offset E+150+12.
    def plus(x,k):
        return reg(5,reg(4,alu.plus(x+[None],bits(k,10))[0]))
    high_exp,low_exp = plus(hi,-243),plus(lo,-243)
    offset = plus(hi,-94)
    shift = reg(5,reg(4,[inv(v) for v in gap[:6]]))
    far,first = reg(5,reg(4,[lor(*gap[6:]),first]))

    desc=s5.descriptor
    active=land(desc[8],desc[9],inv(desc[10]),desc[11],inv(desc[12]),desc[13],inv(desc[14]))
    # S6: both signed 14-bit slots converted to 13 magnitude bits.
    def magnitude(slot):
        return increment(g,[alu.xor(x,slot[13]) for x in slot[:13]],slot[13])[0]
    x,y = s5.rows[0][:14],s5.rows[0][32:46]
    xm,ym = magnitude(x),magnitude(y)
    h,l = select(first,xm,ym),select(first,ym,xm)
    sh,sl = mux(first,x[13],y[13]),mux(first,y[13],x[13])
    nz_h,nz_l = lor(*h),lor(*l)
    aligned = g.shift(l,shift,0,76)
    aligned = select(far,[nz_l]+[None]*75,aligned)
    raw = c_source(g)
    field = raw[23:31]
    nz = lor(*field)
    ec = [lor(field[0],inv(nz))]+field[1:]+[None]*2
    amount = alu.minus(offset,ec)[0]
    candidate = land(active,far,nz_h,nz_l,desc[20],inv(land(*field)),alu.xor(sh,raw[31]))
    negzero = land(s5.fp4_flags[0],s5.fp4_flags[4])
    active6,candidate,negzero,sh,sl,nz_h,nz_l = reg(6,[active,candidate,negzero,sh,sl,nz_h,nz_l])
    split = variant == 'split'
    if split:
        # The three low shift controls arrive early. Shift the comparator copy only.
        partial = reg(6,g.shift(h,amount[:3],0,20))
    h,l,aligned,amount,c,he,le = [reg(6,z) for z in (h,l,aligned,amount,raw[:23]+[nz],high_exp,low_exp)]

    # S7: equality tests all 48 bits; a match of only the low 24 is insufficient.
    shifted = g.shift(partial,amount[3:6],3,48) if split else g.shift(h,amount[:6],0,48)
    diff = [alu.xor(u,v) for u,v in zip(shifted,[None]*12+c+[None]*12)]
    # Keep exactly shifts 0..35: at 48..63 even H!=0 can truncate to zero.
    too_far = lor(*amount[6:],land(amount[5],lor(*amount[2:5])))
    cancel = land(candidate,inv(too_far),inv(alu.tree(diff) if split else lor(*diff)))
    bypass = lor(inv(nz_h),cancel)
    a,b = [None]*63+h,aligned
    total,carry = alu.plus(a,b)
    ab,ge = alu.minus(a,b)
    ba,_ = alu.minus(b,a)
    sub = alu.xor(sh,sl)
    mag = select(sub,select(ge,ab,ba)+[None],total+[carry])
    if variant != 'serial':
        # Far substitute is nonzero when L is nonzero, and cannot equal nonzero H.
        # Detect equality in parallel with the 77-bit result instead of reducing it later.
        unequal = alu.tree([alu.xor(u,v) for u,v in zip(a,b)])
        zero = lor(inv(lor(nz_h,nz_l)),land(sub,inv(unequal)))
    else:
        zero = inv(lor(*mag))
    if split:
        sign = mux(bypass,mux(nz_l,sl,negzero),mux(zero,negzero,mux(ge,sh,sl)))
    else:
        sign = mux(zero,negzero,mux(bypass,sl,mux(ge,sh,sl)))
    return SimpleNamespace(raw=raw,active5=active,active6=active6,
                           payload=[None]*8+select(bypass,[None]*63+l+[None],mag),
                           exponent=select(bypass,le,he),cancel7=g.reg('s7',cancel),
                           flags=[sign,zero if split else land(zero,inv(land(bypass,nz_l))),None,invalid,None,None])
