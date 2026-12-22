"""Local S1 sideband -> S5 exponent and invalid bit, parallel to the 85-bit CSA."""
from accumulate import Arithmetic


def scale_path(g):
    wires = {position: net for net, position in g.src.items()}
    desc = [wires['desc', i] for i in range(8)]
    a = [wires['scales', i] for i in range(8)]
    b = [wires['scales', i+8] for i in range(8)]
    alu = Arithmetic(g)

    def reg(stage, data):
        return [g.reg(stage, bit) for bit in data]

    def offset(ty):
        sel = [alu.land(*(bit if code >> i & 1 else g.inv(bit) for i,bit in enumerate(ty)))
               for code in range(4,9)]
        return [alu.lor(*(s for s,d in zip(sel,(10,17,4,5,2)) if (-d >> j)&1))
                for j in range(10)]

    # Include classification in the measured S2 arc rather than assuming a free S1 flag.
    invalid = alu.lor(alu.land(*a), alu.land(*b))
    for stage in ('s2','s3','s4','s5'):
        invalid = g.reg(stage, invalid)
    total = reg('s2', g.cpa(a+[None], b+[None]))
    x, y = reg('s2', offset(desc[:4])), reg('s2', offset(desc[4:]))
    delta = reg('s3', alu.plus(total+[None], alu.number(-254,10))[0])
    base = reg('s3', g.cpa(x,y))
    return reg('s5',reg('s4',g.cpa(base,delta))), invalid
