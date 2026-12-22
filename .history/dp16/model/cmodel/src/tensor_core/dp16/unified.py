"""One DP16 S1→S4 circuit. All modes drive the same 34/36-row 85-bit CSA network."""
from dataclasses import dataclass


@dataclass
class Outputs:
    rows: list
    top: list
    flags: list
    fp4_flags: list
    descriptor: list
    scales: list
    valid: str


def make(g, taps, cut, grouped=True, direct_decode=False):
    # Existing type/packing code plus scale count (0/1/2/4), scale type,
    # destination type, saturation, scale-input-d and enable_input_d.
    if cut not in (1, 2, 3, 4):
        raise ValueError('S3 depth')
    code = [g.source('desc', i) for i in range(21)]
    m0, m1 = code[8:10]
    wide = g.both(g.inv(m0), g.inv(m1))
    byte = g.both(m0, g.inv(m1))
    narrow = g.both(g.inv(m0), m1)
    four = g.both(m0, m1)
    double = g.tree([byte, narrow])
    block16 = g.both(four, code[10])
    block32 = g.both(four, g.inv(code[10]))
    # Independent probe valid. A synchronous flush kills in-flight tokens.
    valid = g.source('valid', 0)
    run = g.source('run', 0)
    for stage in ('s2', 's3', 'dst'):
        valid = g.reg(stage, g.both(valid, run))
    dynamic = g.both(wide, g.tree([code[0], code[4]]))
    tf = g.both(wide, code[1])
    # In valid wide packets bit 1 selects TF32. Both low bits are set for
    # BF16×BF16 and TF32×TF32; all other wide packets use start bit 46.
    if direct_decode:
        both = g.both(code[0], code[4])
        bf = g.both(both, g.both(wide, g.inv(code[1])))
        start46 = g.both(wide, g.inv(both))
    else:
        bf = g.both(wide, g.tree([code[0], code[4], g.inv(tf)], 'AND2x2'))
        start46 = g.both(wide, g.inv(g.tree([bf, tf])))

    def latch(stage, xs):
        return [g.reg(stage, x) for x in xs]

    def forward(xs):
        for stage in ('s2', 's3', 'dst'):
            xs = latch(stage, xs)
        return xs

    def product(uv, mode, lane, bits):
        cols = [[] for _ in range(bits)]
        for wire, (which, col) in enumerate(taps[mode]):
            if lane == which:
                cols[col].append(uv[wire])
        return g.cpa(*[[c[r] if r < len(c) else None for c in cols] for r in range(2)])

    def shift_choices(sources, width, first):
        # Each source has a fixed destination column. Only its enable changes.
        return [g.choose([(word[i-start], en) for word, start, en in sources
                          if 0 <= i-start < len(word)]) for i in range(first, width)]

    def merge_flags(flags):
        return [g.tree(seq, 'OR2x2' if i < 3 else 'AND2x2')
                for i, seq in enumerate(zip(*flags))]

    def classify(meta, lane, active):
        sign, zero, inf, nan = [meta[i+lane] for i in (12, 16, 20, 22)]
        inactive = g.inv(active)
        return [g.both(nan, active), g.both(g.both(inf, g.inv(sign)), active),
                g.both(g.both(inf, sign), active), g.tree([inactive, g.both(sign, zero)]),
                g.tree([inactive, sign])]

    raw_sign = [[], []]
    keys, first, second, tiny, flags, tiny_flags = [], [], [], [], [], []
    for j in range(16):
        uv = [g.source(('uv', j), i) for i in range(60)]
        meta = [g.source(('meta', j), i) for i in range(24)]
        e = meta[:9]
        keys.append((e[4:], g.inv(g.tree([meta[16], meta[20], meta[22]]))))
        # Narrow and integer K32 issue even and odd elements in parallel.
        # For narrow K32 use E itself (base = -dA-dB), not E-2.
        hi = product(uv, 0, 0, 22)
        fine = g.shift(hi, e[:4], 0, 37)
        first_sources = [(fine, 46, start46), (fine[:31], 49, bf)]
        if j < 8:
            first_sources.append((fine, 44, tf))
        for lane in range(2):
            sub = meta[6*lane:6*lane+6]
            sm = g.shift(product(uv, 2, lane, 8), sub[:4], 0, 23)
            base = [(sm, 48, narrow), (product(uv, 1, lane, 16), 48, byte)]
            if lane == 0:
                data = shift_choices(first_sources+base, 83, 44)
                coarse = sub[4:]+[g.both(wide, x) for x in e[6:]]
                active = g.inv(four) if j < 8 else g.inv(g.tree([four, tf]))
                first.append(([None]*44+latch('s2', data), latch('s2', coarse),
                              g.both(meta[12], active)))
            else:
                data = shift_choices(base, 71, 48)
                active = double
                second.append(([None]*48+latch('s2', data), latch('s2', sub[4:]),
                               g.both(meta[13], active)))
            flags.append(classify(meta, lane, active))
            raw_sign[lane].append(meta[12+lane])

        # K64: the four 2×2 outputs at one position represent consecutive K.
        for lane in range(4):
            mag = product(uv, 3, lane, 4)
            # E in [2,6]. The two discarded columns are identically zero.
            aligned = g.shift(mag, meta[3*lane:3*lane+3], 0, 10)[2:]
            sign = meta[12+lane]
            biased = [g.xor(x, sign) for x in aligned]+[g.inv(sign)]
            tiny.append((biased, sign))
            tiny_flags.append((g.both(sign, meta[16+lane]), sign))

    top = g.maximum(keys, True, g.inv(tf))
    # Use fixed M=3 outside BF16 / TF32 / mixed wide mode.
    top = latch('s2', [g.tree([g.inv(dynamic), x]) if i < 2 else g.both(dynamic, x)
                       for i, x in enumerate(top)])
    rows = []
    for i, (mag, bucket, sign) in enumerate(first+second):
        if i < 16:
            distance, _ = g.difference(top, bucket)
        else:
            # Here M=3; the complement of two bits equals 3-bucket.
            distance = [g.inv(x) for x in bucket]
        shifted = g.right(mag, distance, 4, len(mag))
        polarity = g.reg('s2', sign)
        rows.append([g.xor(x, polarity) for x in shifted+[None]*(85-len(shifted))])

    # The ordinary rows are zero in four-product mode, including their signs.
    # Even 16-term groups always occupy slots 0,2. Odd groups either use slots
    # 1,3 or add another 16 rows in slots 0,2. No cross-slot carry is needed.
    def inject(row, start, bits, select):
        for i, x in enumerate(bits, start):
            if x is not None:
                y = g.reg('s2', g.both(select, x))
                row[i] = g.tree([row[i], y])

    for j, (word, _) in enumerate(tiny):
        group, row = divmod(j, 16)
        if group % 2:
            inject(rows[row], group*16, word, block16)
            inject(rows[row+16], (group-1)*16, word, block32)
        else:
            inject(rows[row], group*16, word, four)

    # Ordinary negative counts are shared across formats. The two 16-term
    # portions of each 32-term FP4 block use different correction rows.
    if grouped:
        # Count before format gating. All eight positions in a group share validity.
        # Four correction rows fit in the same compression depth: 36→24→16.
        for lane, signs in enumerate(raw_sign):
            for j in (0, 8):
                en = double if lane else g.inv(four if j == 0 else g.tree([four, tf]))
                counts = [g.both(v, en) for v in g.popcount(signs[j:j+8])]
                rows.append(latch('s2', counts)+[None]*(85-len(counts)))
    else:
        for terms in (first, second):
            counts = g.popcount([x[2] for x in terms])
            rows.append(latch('s2', counts)+[None]*(85-len(counts)))
    fp4_status = []
    for group in range(4):
        begin = group*16
        status = [g.tree(seq, 'AND2x2') for seq in zip(*tiny_flags[begin:begin+16])]
        fp4_status.extend(forward(status))
        count = g.popcount([s for _, s in tiny[begin:begin+16]])
        # Add 4096 per 16 terms in addition to the implicit +256 per term.
        # A block has offset 512*N, a multiple of its 13/14-bit signed modulus.
        def inject_count(row, slot, select):
            inject(rows[row], slot*16, count, select)
            bit = slot*16+12
            rows[row][bit] = g.tree([rows[row][bit], g.reg('s2', select)])
        if group % 2:
            inject_count(33, group, block16)
            inject_count(33, group-1, block32)
        else:
            inject_count(32, group, four)

    if len(rows) != (36 if grouped else 34) or any(len(r) != 85 for r in rows):
        raise ValueError('invalid compression operands')
    for _ in range(cut):
        rows = g.layer(rows)
    rows = [latch('s3', row) for row in rows]
    while len(rows) > 2:
        rows = g.layer(rows)
    return Outputs([latch('dst', row) for row in rows], latch('dst', latch('s3', top)),
                   forward(merge_flags(flags)), fp4_status, forward(code),
                   forward([g.source('scales', i) for i in range(64)]), valid)


def final_cpa(g, output):
    """S5 probe: add once across all 85 columns, retain the raw biased FP4 slots."""
    # In this extended graph the previous destination FF bank is internal.
    g.cells[:] = [(cell, 's4'+inst[3:] if inst.startswith('dst') else inst, pins)
                  for cell, inst, pins in g.cells]

    def store(bits):
        return [g.reg('dst', bit) for bit in bits]

    # For block32 combine the pair of 16-term sign predicates for each output.
    # Bits at odd slot indices are not consumed in block32 mode.
    status = output.fp4_flags.copy()
    for i in (0, 1, 4, 5):
        status[i] = g.both(status[i], g.tree([output.descriptor[10], status[i+2]]))
    run = next(w for w, source in g.src.items() if source == ('run', 0))
    return Outputs([store(g.cpa(*output.rows))], store(output.top), store(output.flags),
                   store(status), store(output.descriptor), store(output.scales),
                   g.reg('dst', g.both(output.valid, run)))
