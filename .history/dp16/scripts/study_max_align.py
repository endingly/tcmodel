"""Window precision versus evaluate_tc_dot and exact S4. No full-width candidate."""
import argparse
from collections import Counter, defaultdict
import csv
import io
import random
from pathlib import Path
import subprocess

from study_s2_s4 import BASE, ar, tail, ref
from study_unpack import FORMATS, build, read_graph
from study_b_control import require, simulate
from max_align import Layout, WindowPipeline

FORM = {1: 'bf16', 3: 'tf32'}
SEED = 20261221
MODES = dict(B1=(0, 1), B8=(3, 1), B16=(4, 1), C16=(4, 2))
PROFILES = ('unit', 'local', 'spread', 'full', 'cancel', 'cancel_c', 'finite')


def number(t, exponent, frac=0, neg=False):
    bits = 7 if t == 1 else 10
    raw = (int(neg) << (bits+8)) | ((exponent+127) << bits) | frac
    return raw if t == 1 else raw << 13


def sample(rng, t, profile, b):
    bits = 7 if t == 1 else 10
    count = 16 if t == 1 else 8
    sign = 1 << (15 if t == 1 else 31)

    def generate():
        if profile == 'unit':
            x = rng.randrange(-(1 << bits), 1 << bits)
            if not x:
                return 0
            top = abs(x).bit_length()-1
            return number(t, top-bits, (abs(x) << (bits-top))-(1 << bits), x < 0)
        low, high = {'local': (-8, 8), 'spread': (-48, 48), 'full': (-126, 127), 'finite': (-126, 60)}[profile]
        return number(t, rng.randint(low, high), rng.randrange(1 << bits), rng.randrange(2))

    if profile.startswith('cancel'):
        # Exactly cancelling 2^100 and -2^100, leaving a signed, representable residual.
        data = [0]*count
        data[0] = number(t, 0 if b else 100)
        if profile == 'cancel':
            data[1] = data[0] ^ (sign if b else 0)
        data[2] = number(t, 0 if b else rng.randint(-120, 96), rng.randrange(1 << bits), rng.randrange(2))
        return data
    return [generate() for _ in range(count)]


def launch(wave, cycle, t, a, b):
    code = t*17
    for i in range(10):
        wave[f'rid{i}'] |= ((code >> i) & 1) << cycle
    for key in (1, 2, 3, 4):
        wave[f'r{key}'] |= int(bool(key & 1)) << cycle
    wave['load'] |= 1 << cycle
    for side, vectors in [('a', a), ('b', b)]:
        for name in [*FORMATS, 'neg']:
            wave[side+'_'+name] |= int(name == FORM[t]) << cycle
        for row, vec in enumerate(vectors):
            words = vec if t == 1 else [x & 65535 for x in vec]+[x >> 16 for x in vec]
            for j, word in enumerate(words):
                for bit in range(16):
                    wave[f'{side}{row}raw{16*j+bit}'] |= ((word >> bit) & 1) << cycle


def indexed(bits):
    return -(bits & 0x7fffffff) if bits >> 31 else bits


def fp32(total, base):
    """Single RNE on signed integer times 2^base. Inputs use explicit +0 C for zero."""
    if not total:
        return 0
    sign = 0x80000000 if total < 0 else 0
    mag = abs(total)
    exp = max(-126, mag.bit_length()-1+base)
    shift = exp-23-base
    high, low = divmod(mag, 1 << shift)
    high += 2*low > 1 << shift or (2*low == 1 << shift and high & 1)
    return sign | min(0x7f800000, ((exp+126) << 23)+high)


def exact_terms(t, a, b):
    bits = 7 if t == 1 else 10

    def decode(x):
        if t == 3:
            x >>= 13
        e = (x >> bits) & 255
        mag = (x & ((1 << bits)-1)) | (int(e != 0) << bits)
        return (-mag if x >> (bits+8) else mag), max(1, e)
    out = []
    for left, right in zip(a, b):
        x, e = decode(left)
        y, f = decode(right)
        out.append((x*y, e+f))
    return out


def vectors(binary, graph, samples):
    rng = random.Random(SEED)
    wave = defaultdict(int)
    raw, requests, directed = [], [], []
    for profile in PROFILES:
        for _ in range(samples//8):
            for t in FORM:
                a = [sample(rng, t, profile, False) for _ in range(4)]
                b = [sample(rng, t, profile, True) for _ in range(2)]
                launch(wave, len(raw)//8, t, a, b)
                for lane in range(8):
                    c = 0xf1800000 if profile == 'cancel_c' else 0
                    raw.append((profile, t, a[lane//2], b[lane%2], c))
    # Directed exceptional values and exact counterexamples. Overwrite (-1) preserves -0.
    for t in FORM:
        k = 16 if t == 1 else 8
        sign = 1 << (15 if t == 1 else 31)
        inf = number(t, 128)
        one, big = number(t, 0), number(t, 100)
        for name, a, b in [
            ('cross_band', [big, big, one], [one, one | sign, one]),
            ('same_band', [big, big, number(t, 2)], [one, one | sign, one]),
            ('midpoint', [one, number(t, -24), number(t, -100)], [one, one, number(t, -100)]),
            ('masked_zero', [0, one], [number(t, 127), one]),
            ('negative_zero', [sign]*k, [one]*k),
            ('invalid', [inf], [0]),
            ('infinities', [inf, inf], [one, one | sign]),
            ('nan', [inf | (1 if t == 1 else 8192)], [one]),
            ('distance506', [number(t, 127), number(t, -126)], [number(t, 127), number(t, -126)]),
            ('bucket_zero', [number(t, -126)], [number(t, -126)]),
            ('band_edge', [number(t, 1), number(t, 2)], [one, one]),
            ('shift_edge', [one, number(t, -15), number(t, -16)], [one]*3),
        ]:
            a, b = a+[0]*(k-len(a)), b+[0]*(k-len(b))
            directed.append((name, t, a, b, -1))
            launch(wave, len(raw)//8+len(directed)-1, t, [a]*4, [b]*2)

    for _, t, a, b, c in raw+directed:
        requests.append(' '.join(map(str, (0 if t == 1 else 1, t, t, 2, 0, 0, 0, -1, c, *a, *b))))
    answers = subprocess.check_output([binary/'s4_reference', '--vectors'],
                                      input='\n'.join(requests)+'\n', text=True).splitlines()
    require(len(answers) == len(requests), 'incomplete fmodel output')
    size = len(raw)//8+len(directed)+2
    states = simulate(build(graph, False, 8), wave, (1 << size)-1)
    records = []
    for idx, (profile, t, a, b, c) in enumerate(raw+directed):
        pos, dot = divmod(idx, 8) if idx < len(raw) else (len(raw)//8+idx-len(raw), 0)
        def read(prefix, n):
            return sum(((states[prefix+str(i)] >> (pos+2)) & 1) << i for i in range(n))
        code = read('oid', 10)
        require(code == t*17, 'stale format')
        bus = tuple((read(f'x{p}_q', 60), read(f'meta{p}_', 24)) for p in range(16*dot, 16*dot+16))
        answer = int(answers[idx].split()[0])
        terms = exact_terms(t, a, b)
        base = 2-2*ar.FLOAT[t][1]
        addend = -(1 << (100-base)) if profile == 'cancel_c' else 0
        exact = sum(m << (e-2) for m, e in terms)
        if c != -1:
            require(fp32(exact+addend, base) == answer, 'reference or FP32 RNE mismatch')
        records.append((ar.Issue(idx, code, bus), profile, t, terms, exact, addend, answer))
    return records


def signed(block):
    value = sum(block.rows) & ((1 << block.width)-1)
    return value-(1 << block.width) if value >> (block.width-1) else value


def expected(terms, t, layout):
    """Independent quantization in absolute fixed-point units, used by tests only."""
    headroom = layout.width-len(terms).bit_length()-2*ar.FLOAT[t][0]
    value, bound = 0, 0
    for band in range(layout.bands):
        selected = [(m, e) for m, e in terms if m and (layout.bands == 1 or e >> 8 == band)]
        if not selected:
            continue
        top = max(e for _, e in selected) | ((1 << layout.fine)-1)
        unit = 1 << max(0, top-2-headroom)
        for m, e in selected:
            whole, lost = divmod(abs(m) << (e-2), unit)
            value += (-whole if m < 0 else whole)*unit
            if lost:
                bound += unit
    return value, bound


def run(records, taps, layout, cut):
    pipe = WindowPipeline(taps, Layout(layout.width, layout.fine, layout.bands, cut))
    stats = defaultdict(Counter)
    examples = {}
    for tick in range(len(records)+3):
        out = pipe.tick(records[tick][0] if tick < len(records) else None)
        require(bool(out) == (tick >= 3), 'wrong latency')
        if not out:
            continue
        issue, profile, t, terms, exact, addend, answer = records[tick-3]
        require(out.tag == issue.tag and out.code == issue.code, 'lost tag')
        if profile not in PROFILES:
            got = tail(out, ref.F32, -1, 0, False)
            if profile in ('cross_band', 'same_band', 'midpoint'):
                examples[t, profile] = got
                require(answer == {'cross_band': 0x3f800000, 'same_band': 0x40800000,
                                   'midpoint': 0x3f800001}[profile], 'directed oracle')
            else:
                require(got == answer, (t, profile, hex(got), hex(answer)))
            continue
        base = 2-2*ar.FLOAT[t][1]
        approx = 0
        for block in out.blocks:
            diff = block.base-base
            n = signed(block)
            require(diff >= 0 or n % (1 << -diff) == 0, 'fractional grid')
            approx += n << diff if diff >= 0 else n >> -diff
        target, bound = expected(terms, t, layout)
        require(approx == target and (abs(approx-exact) < bound if bound else approx == exact),
                'window model mismatch')
        got = fp32(approx+addend, base)
        row = stats[t, profile]
        row['dots'] += 1
        row['exact'] += approx == exact
        row['dropped'] += bool(bound)
        row['inf'] += (answer & 0x7fffffff) == 0x7f800000
        if got != answer:
            row['diff'] += 1
            row['lost'] += bool(answer & 0x7fffffff) and not got & 0x7fffffff
        if max(abs(indexed(answer)), abs(indexed(got))) < 0x7f800000:
            ulp = abs(indexed(answer)-indexed(got))
            row['finite'] += 1
            row['over1'] += ulp > 1
            row['max_ulp'] = max(ulp, row['max_ulp'])
    for t in FORM:
        require(examples[t, 'cross_band'] == (0x3f800000 if layout.bands == 2 else 0), 'cross band')
        require(examples[t, 'same_band'] == 0, 'same-band loss')
        require(examples[t, 'midpoint'] == 0x3f800000, 'lost sticky bit')
    for _ in range(3):
        pipe.tick(records[0][0])
    require(pipe.tick(reset=True) is None, 'reset')
    for issue in (None, records[1][0], None, None):
        require(pipe.tick(issue) is None, 'cancelled token')
    require(pipe.tick().tag == 1 and pipe.tick() is None, 'drain')
    return stats


def study(binary, samples, quick):
    graph = next(g for g in read_graph(binary/'shift_probe') if g['layout'] == 'group')
    records = vectors(binary, graph, samples)
    dest = io.StringIO()
    w = csv.writer(dest, lineterminator='\n')
    fields = 'dots exact dropped diff lost inf finite over1 max_ulp'.split()
    w.writerow(['type', 'profile', 'mode', 'width', *fields])
    for width in ((48, 85) if quick else (44, 48, 56, 64, 72, 85)):
        for mode, (fine, bands) in MODES.items():
            layout = Layout(width, fine, bands)
            stats = run(records, graph['taps'], layout, 2)
            if quick:
                require(stats == run(records, graph['taps'], layout, 3), 'CSA cut')
            for (t, profile), row in stats.items():
                w.writerow([FORM[t], profile, mode, width, *(row[k] for k in fields)])
            print(mode, width, 'checked', flush=True)
    return dest.getvalue()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('binary_dir', type=Path)
    p.add_argument('--save', action='store_true')
    p.add_argument('--quick', action='store_true')
    opt = p.parse_args()
    data = study(opt.binary_dir, 64 if opt.quick else 2048, opt.quick)
    if not opt.quick:
        path = BASE/'docs/experiments/max_align/error.csv'
        if opt.save:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data)
        else:
            require(data == path.read_text(), 'window errors changed')
