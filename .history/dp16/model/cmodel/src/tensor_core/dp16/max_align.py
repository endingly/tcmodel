"""Per-dot BF16/TF32 maximum-exponent windows. S4 exports independent carry-save pairs."""
from dataclasses import dataclass
import align_reduce as ar


@dataclass(frozen=True)
class Layout:
    width: int
    fine: int = 0       # log2 of exponent bucket size
    bands: int = 1
    cut: int = 3        # number of CSA layers in S3

    def shape(self, ty):
        if (ty not in (1, 3) or self.bands not in (1, 2) or self.cut not in (1, 2, 3)
                or self.fine not in (0, 3, 4)):
            raise ValueError('unsupported wide reduction')
        p, d, _ = ar.FLOAT[ty]
        count = 16 if ty == 1 else 8
        payload = self.width-count.bit_length()
        pad = payload-2*p-((1 << self.fine)-1)
        if pad < 0:
            raise ValueError('insufficient room for the highest exponent group')
        return count, payload, pad, d


@dataclass(frozen=True)
class Prepared:
    tag: int
    code: int
    flags: ar.Flags
    anchors: tuple
    terms: tuple
    counts: tuple


def prepare(issue, mapping, layout):
    ty = issue.code & 15
    if issue.code != ty*17 or issue.scales or len(issue.payload) != 16:
        raise ValueError('expected unscaled matching wide inputs')
    k, _, _, _ = layout.shape(ty)
    terms, signs, zeros, infinities = [], [], [], set()
    # E[8] is implicit in the band ID on the split hardware, even for an empty band.
    anchors = [(band << 8) >> layout.fine for band in range(layout.bands)]
    nan = False
    for data, meta in issue.payload[:k]:
        u = v = 0
        last = -1
        for wire, col in mapping:
            if col == last:
                v |= ((data >> wire) & 1) << col
            else:
                u |= ((data >> wire) & 1) << col
            last = col
        mag = u + v
        sign = (meta >> 12) & 1
        zero, inf, bad = (bool(meta >> j & 1) for j in (16, 20, 22))
        nan |= bad
        if inf:
            infinities.add(sign)
        signs.append(sign)
        zeros.append(zero)
        exp = meta & 511
        if bool(mag) == (zero or inf or bad) or (mag and not 2 <= exp <= 508):
            raise ValueError('invalid finite exponent or classification')
        band = exp >> 8 if layout.bands == 2 else 0
        group = exp >> layout.fine
        if mag:
            anchors[band] = max(anchors[band], group)
        terms.append((mag << (exp % (1 << layout.fine)), group, band, sign))
    flags = ar.Flags(nan, 0 in infinities, 1 in infinities, all(signs) and all(zeros), all(signs))
    # A negative zero row is complemented too, so the same correction drives both bands.
    counts = tuple(sum(signs[i:i+8]) for i in range(0, k, 8))
    return Prepared(issue.tag, issue.code, flags, tuple(anchors), tuple(terms), counts)


def align(batch, layout):
    _, payload, pad, d = layout.shape(batch.code & 15)
    blocks = []
    mask = (1 << layout.width)-1
    for band, anchor in enumerate(batch.anchors):
        rows = []
        for mag, group, owner, sign in batch.terms:
            value = 0
            if mag and owner == band:
                distance = (anchor-group) << layout.fine
                if distance < 0:
                    raise ArithmeticError('exponent maximum')
                if distance < payload:
                    value = (mag << pad) >> distance
            if value >> payload:
                raise OverflowError('payload overflow')
            rows.append(value ^ mask if sign else value)
        rows.extend(batch.counts)
        base = (anchor << layout.fine)-pad-2*d
        blocks.append(ar.Block(layout.width, base, batch.flags, (),
                               ar.compress(rows, mask, layout.cut)))
    return ar.Batch(batch.tag, batch.code, tuple(blocks))


def finish(batch):
    blocks = []
    for block in batch.blocks:
        rows = list(block.rows)
        while len(rows) > 2:
            rows = list(ar.compress(rows, (1 << block.width)-1, 1))
        blocks.append(ar.Block(block.width, block.base, block.flags, (), tuple(rows)))
    return ar.Batch(batch.tag, batch.code, tuple(blocks))


class WindowPipeline:
    """Static width and cut, dynamic BF16/TF32. S1 at t -> S4 at t+3."""
    def __init__(self, taps, layout):
        self.layout = layout
        self.mapping = ar.ports(taps)[0][0]
        self.pending = self.s2 = self.s3 = None

    def tick(self, issue=None, reset=False):
        if reset:
            self.pending = self.s2 = self.s3 = None
            return None
        result = finish(self.s3) if self.s3 else None
        self.s3 = align(self.s2, self.layout) if self.s2 else None
        self.s2 = prepare(self.pending, self.mapping, self.layout) if self.pending else None
        self.pending = issue
        return result
