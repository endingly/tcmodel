"""Cycle probe for an uncompressed B-group S1 -> S4. No rounding or C feedback."""
from dataclasses import dataclass

# TcType codes: effective significand bits, b+f, highest finite exponent field.
FLOAT = {0: (11, 25, 30), 1: (8, 134, 254), 3: (11, 137, 254),
         4: (4, 10, 15), 5: (3, 17, 30), 6: (4, 4, 3),
         7: (3, 5, 7), 8: (2, 2, 3)}
COUNTS = (1, 2, 2, 4)
ROW_BITS = (42, 60, 26, 16)


@dataclass(frozen=True)
class Issue:
    tag: int
    code: int                    # A[3:0], B[7:4], mode[9:8] from S1
    payload: tuple               # 16 (60-bit dual-row data, 24-bit metadata) pairs
    scales: tuple = ()           # per-block (type, encoded scale A, encoded scale B)


@dataclass(frozen=True)
class Flags:
    nan: bool
    pos_inf: bool
    neg_inf: bool
    all_neg_zero: bool
    all_negative: bool           # needed when a finite scale becomes zero


@dataclass(frozen=True)
class Block:
    width: int
    base: int
    flags: Flags
    scale: tuple
    rows: tuple
    correction: tuple = ()
    # s2: (fine magnitude, coarse bit count, sign) tuples. s3/s4: unsigned rows.


@dataclass(frozen=True)
class Batch:
    tag: int
    code: int
    blocks: tuple


def geometry(code, scales):
    a, b, mode = code & 15, code >> 4 & 15, code >> 8
    if mode == 1 and a in (9, 10) and b in (9, 10) and not scales:
        return 32, 22, 0
    if mode == 0:
        legal = ((a in (0, 1) and b in (0, 1)) or a == b == 3) and not scales
    elif mode == 2:
        legal = 4 <= a <= 8 and 4 <= b <= 8 and len(scales) in (0, 1)
    elif mode == 3:
        legal = a == b == 8 and len(scales) in (2, 4)
    else:
        legal = False
    if not legal:
        raise ValueError('unexpected type, packing or block count')
    for st, left, right in scales:
        limit = 128 if st == 1 and len(scales) == 4 else 256 if st == 2 else 0
        if st != scales[0][0] or not (0 <= left < limit and 0 <= right < limit):
            raise ValueError('invalid block scale')
    count = (8 if a == 3 else 16)*COUNTS[mode]//max(1, len(scales))
    ma, da, ea = FLOAT[a]
    mb, db, eb = FLOAT[b]
    width = ma + mb + ea + eb - 2 + (count-1).bit_length() + 1
    return count, width, 2-da-db


def ports(taps):
    """Recover masks by actual wire number. Carry is already shifted."""
    result = {}
    for mode, layout in taps.items():
        if len(layout) != ROW_BITS[mode]:
            raise ValueError('unexpected B-group port')
        slots = [[] for _ in range(COUNTS[mode])]
        for wire, (lane, column) in enumerate(layout):
            slots[lane].append((wire, column))
        result[mode] = slots
    return result


def s2(issue, port, split):
    a, mode = issue.code & 15, issue.code >> 8
    size, width, base = geometry(issue.code, issue.scales)
    if len(issue.payload) != 16:
        raise ValueError('need 16 physical positions')
    items = []
    for pos, (data, meta) in enumerate(issue.payload):
        if a == 3 and pos >= 8:
            continue
        for lane, mapping in enumerate(port[mode]):
            # Per-column height <=2. Including the possible carry at column 21.
            u = v = 0
            last = -1
            for wire, col in mapping:
                bit = (data >> wire & 1) << col
                if col == last:
                    v |= bit
                else:
                    u |= bit
                last = col
            product = u+v
            sign, zero, inf, nan = (bool(meta >> (off+lane) & 1)
                                    for off in (12, 16, 20, 22))
            if lane >= 2:
                inf = nan = False
            bits = 12//COUNTS[mode]
            exponent = meta >> (lane*bits) & ((1 << bits)-1)
            shift = 0 if mode == 1 or zero or inf or nan else exponent-2
            if shift < 0 or (zero or inf or nan) != (product == 0):
                raise ValueError('invalid S1 exponent or classification')
            items.append((product << (shift & 15), shift & ~15, sign, zero, inf, nan))
    blocks = []
    for k in range(0, len(items), size):
        segment = items[k:k+size]
        flags = Flags(any(x[5] for x in segment),
                      any(x[4] and not x[2] for x in segment),
                      any(x[4] and x[2] for x in segment),
                      all(x[2] and x[3] for x in segment),
                      all(x[2] for x in segment))
        scale = issue.scales[k//size] if issue.scales else ()
        stride = size//2 if split and size >= 16 else size
        counts = tuple(sum(x[2] for x in segment[j:j+stride]) for j in range(0, size, stride))
        blocks.append(Block(width, base, flags, scale, tuple(x[:3] for x in segment), counts))
    return Batch(issue.tag, issue.code, tuple(blocks))


def compress(rows, mask, levels):
    """Each level consumes only old rows, modulo 2^width."""
    for _ in range(levels):
        out = []
        end = len(rows)//3*3
        for j in range(0, end, 3):
            a, b, c = rows[j:j+3]
            out.extend((a ^ b ^ c, (((a & b) | ((a ^ b) & c)) << 1) & mask))
        rows = out + rows[end:]
    return tuple(rows)


def reduce_stage(batch, first):
    blocks = []
    for x in batch.blocks:
        mask = (1 << x.width)-1
        if first:
            rows = []
            for fine, coarse, negative in x.rows:
                value = fine << coarse
                if value >> (x.width-1):
                    raise OverflowError('alignment overflow')
                rows.append(value ^ mask if negative else value)
            rows.extend(x.correction)
            levels = 4 if len(x.rows) == 32 else 3
        else:
            rows = list(x.rows)
            levels = {3: 1, 6: 3, 7: 4, 8: 4}[len(rows)]
        result = compress(rows, mask, levels)
        blocks.append(Block(x.width, x.base, x.flags, x.scale, result))
    return Batch(batch.tag, batch.code, tuple(blocks))


class Pipeline:
    """One DP16. tick(t) samples S1 and returns S4 of t-3. No post-issue stalls."""
    def __init__(self, taps, split=True):
        self.split = split
        self.port = ports(taps)
        self.pending = self.aligned = self.partial = None

    def tick(self, issue=None, reset=False):
        if reset:
            self.pending = self.aligned = self.partial = None
            return None
        out = reduce_stage(self.partial, False) if self.partial else None
        self.partial = reduce_stage(self.aligned, True) if self.aligned else None
        self.aligned = s2(self.pending, self.port, self.split) if self.pending else None
        self.pending = issue
        return out
