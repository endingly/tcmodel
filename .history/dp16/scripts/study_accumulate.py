"""Unscaled S8 through D, same-cycle C, exact-rational and fmodel comparisons."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import io
from pathlib import Path
from types import SimpleNamespace
import random

from study_finalize import (BASE, CONFIG, WindowGraph, buffer_tree, cases, check_root, drive,
                            finalize, final_cpa, load_lib, make, measure, read_graph, ref, require,
                            shifted_cases, signed, simulate, word)
from finalize import Root
from accumulate import add_to_d

LAYOUTS = dict(
    ten=(('align', 'add'), False, False),
    cut12=(('distance', 'align', 'add', 'lead'), False, False),
    fast10=(('align', 'add'), True, True),
    fast12=(('distance', 'align', 'add', 'lead'), True, True),
    fast13=(('decode', 'distance', 'align', 'add', 'lead'), False, True),
    late12=(('distance', 'align', 'add', 'lead'), False, 'parallel'),
    early12=(('distance', 'align', 'add', 'lead'), True, 'parallel'),
    early11=(('distance', 'add', 'lead'), True, 'parallel'),
    separate=(('decode', 'distance', 'align', 'add', 'lead', 'norm'), False, False),
)


def oracle(n, exp, flags, desc, c):
    # Mathematical root supplied at S7. No target-format rounding before C.
    neg, zero, inf, nan = (bool(flags >> i & 1) for i in range(4))
    enable = desc >> 20 & 1
    if flags >> 5:
        total = signed(n & 0xffffffff, 32)+(signed(c, 32) if enable else 0)
        if desc >> 15 & 1:
            total = max(-2**31, min(2**31-1, total))
        return total % 2**32
    half = not (desc >> 13 & 3)
    sign, infinity, invalid = (0x8000, 0x7c00, 0x7e00) if half else (0x80000000, 0x7f800000, 0x7fc00000)
    raw = (c & (2*sign-1)) if enable else sign
    cneg = bool(raw & sign)
    mag = raw & (sign-1)
    if nan or mag > infinity or (inf and mag == infinity and cneg != neg):
        return invalid
    if inf or mag == infinity:
        return infinity | (sign if (neg if inf else cneg) else 0)
    ty = ref.F16 if half else ref.F32
    root = Fraction(0) if zero else n*ref.power(exp-84)*(-1 if neg else 1)
    if zero and neg and raw == sign:
        return sign
    return ref.encode(root+ref.value(ty, raw)*ref.power(-(desc >> 16 & 15)), ty)


def stress_vectors():
    rng = random.Random(20261221)
    unit = 1 << 84
    for half in (False, True):
        sign, inf, one, low, high, f = ((0x8000, 0x7c00, 0x3c00, -14, 15, 10)
                                        if half else (1 << 31, 0x7f800000, 0x3f800000, -126, 127, 23))
        dt = 0 if half else 1 << 13
        for enabled in (False, True):
            for flag in (0, 1, 2, 3, 4, 5, 8):
                for c in (0, sign, one, one|sign, inf, inf|sign, inf+1, 2*sign-1):
                    yield unit, 0, flag, dt | (enabled << 20), c
        dt |= 1 << 20
        for shift in range(16):
            for distance in (0, 1, 2, 3, 24, 63, 64, 84, 85, 86, 87, 88, 127, 128, 255, 256, 400):
                for direction in (1, -1):
                    exp = max(-318, min(263, direction*distance-shift))
                    for c in (one, one|sign, 1, sign+1):
                        yield unit+rng.randrange(unit), exp, rng.randrange(2), dt | shift << 16, c
        for x, e, c in ((unit+1, 0, one|sign), (unit, high+1, (inf-1)|sign),
                        (unit+(1 << (83-f)), 0, 1), (unit+(1 << (83-f)), 0, sign+1),
                        (unit, low-f-1, 0), (unit+1, low-f-1, 0),
                        (unit, low-f-1, (1 << f)-1), (unit, high-f-1, inf-1)):
            yield x, e, 0, dt, c
            yield x, e, 1, dt, c ^ sign
        for _ in range(3000):
            yield rng.randrange(unit, 2*unit), rng.randint(-318, 263), rng.randrange(2), \
                dt | rng.randrange(16) << 16, rng.randrange(2*sign)
    for enable in (0, 1):
        for sat in (0, 1):
            for n in (0, 1, -1, 32*255**2, -32*128*255):
                for c in (0, 0x7fffffff, 0x80000000, 0xffffffff):
                    yield n & 0xffffffff, 0, 32, 2 << 13 | sat << 15 | enable << 20, c


def isolated(cuts, records, answers, fast, early):
    g = WindowGraph()
    def field(key, size):
        return [g.source(key, i) for i in range(size)]
    g.source('run', 0)
    root = Root(field('n', 85), field('e', 10), field('flags', 6), field('desc', 21),
                g.source('valid', 0))
    s5 = SimpleNamespace(descriptor=field('s5desc', 21)) if early else None
    out = add_to_d(g, root, cuts, s5, fast)
    buffer_tree(g.cells, 8)
    offset = 2 if early else 0
    mask = (1 << (len(records)+offset+len(out.stages)))-1
    wave = {}
    for wire, (key, bit) in g.src.items():
        if key in ('valid', 'run'):
            wave[wire] = mask if key == 'run' else ((1 << len(records))-1) << offset
        else:
            j = ['n','e','flags','desc','c'].index('desc' if key == 's5desc' else key)
            delay = 0 if key in ('s5desc', 'c') else offset
            wave[wire] = sum(((r[j] >> bit) & 1) << (t+delay) for t, r in enumerate(records))
    v = simulate(g.cells, wave, mask)
    for i, target in enumerate(answers):
        t = i+offset+len(out.stages)
        require(v[out.valid] >> t & 1, 'missing isolated output')
        got = word(v, out.data, t)
        require(got == target, ('standalone', i, records[i], hex(got), hex(target)))


def integrated(g, root, out, tests, frames, answers, early):
    n = len(tests)
    launch = drive(tests, {w:s for w,s in g.src.items() if s[0] != 'c'})
    delay = 6+len(out.stages)
    stats = Counter()
    for fault in (False, True):
        count = 256 if fault else n
        mask = (1 << (count+delay))-1
        wave = {w: v & mask for w,v in launch.items()}
        valid = [i < count and (not fault or i%13 not in (5, 6)) for i in range(count+delay)]
        run = [not fault or i not in (6, 35, 90, 145, 231) for i in range(count+delay)]
        cwords = []
        for test in tests[:count]:
            c = frames[test.tag//8][2][test.tag%8][4]
            cwords.append(c if c >= 0 else 0xffffffff)
        for wire, (key, bit) in g.src.items():
            if key == 'c':
                wave[wire] = sum(((c >> bit) & 1) << (i+(4 if early else 6)) for i,c in enumerate(cwords))
            elif key in ('valid','run'):
                wave[wire] = sum(int(x) << i for i,x in enumerate(valid if key=='valid' else run))
        v = simulate(g.cells, wave, mask)
        for t in range(count+delay):
            j = t-delay
            active = j >= 0 and valid[j] and all(run[j:t])
            require((v[out.valid] >> t & 1) == active, ('valid', t))
            if not active:
                continue
            test = tests[j]
            x, _, base, flags, _ = test.blocks[0]
            check_root(v, root, j+6, test.desc, x, base, flags)
            r = [word(v, wires, j+6) for wires in (root.payload, root.exponent, root.status)]
            expected = oracle(r[0], signed(r[1],10), r[2], test.desc, cwords[j])
            got = word(v, out.data, t)
            require(got == expected, ('adder', t, test.tag, r, hex(got), hex(expected)))
            if fault:
                continue
            exact, legacy = answers[j]
            target = legacy if legacy != -1 else exact
            if got != target:
                require((test.desc & 1023) in (1, 16, 17, 51), ('fmodel', test.tag))
                stats['window_diff'] += 1
            stats['checked'] += 1
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary_dir', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('--fanout', type=int, default=8, choices=(4,8,12,16))
    p.add_argument('--logic-only', action='store_true')
    p.add_argument('--save', action='store_true')
    p.add_argument('--cases', nargs='+')
    args = p.parse_args()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout']=='group')
    tests, frames, oracle_d = cases(args.binary_dir, graph, unscaled_only=True)
    tests, answers = shifted_cases(args.binary_dir, tests, frames, oracle_d)
    lib = None if args.logic_only else load_lib(args.work)
    stress = list(stress_vectors())
    expected = [oracle(*x) for x in stress]
    rows = []
    for name in args.cases or LAYOUTS:
        cuts, early, fast = LAYOUTS[name]
        isolated(cuts, stress, expected, fast, early)
        g = WindowGraph()
        s5 = final_cpa(g, make(g, graph['taps'], 2, True, True))
        root = finalize(g, s5, *CONFIG['encoded'])
        out = add_to_d(g, root, cuts, s5 if early else None, fast)
        buffer_tree(g.cells, args.fanout)
        stats = integrated(g, root, out, tests, frames, answers, early)
        print(name, len(stress), stats, flush=True)
        if lib:
            labels = ['s2','s3','s4','s5','s6','s7']+out.stages
            paths = [(b,a,b) for a,b in zip(['src']+labels,labels)]
            paths += [('c','ctrl_c','s6' if early else out.stages[0]),
                      ('flush','src','* '.join(labels[1:]))]
            spec = dict(layout=name, latency=7+len(out.stages), c_arrival=5 if early else 7, fanout=args.fanout)
            data = measure(g.cells, spec, lib, args.work, stage_paths=paths)
            spec.update({k:data.get(k+'_ps','') for k in ['s2','s3','s4','s5','s6','s7',
                         'decode','distance','align','add','lead','norm','dst','c','flush']})
            spec.update(worst_ps=data['worst_ps'], area=data['um2'], checked=stats['checked'],
                        window_diff=stats['window_diff'], stress=len(stress))
            rows.append(spec)
            print(spec, flush=True)
    if rows:
        buf = io.StringIO()
        w = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        dest = BASE/f'docs/experiments/accumulate/fanout{args.fanout}.csv'
        if args.save:
            dest.parent.mkdir(exist_ok=True)
            dest.write_text(buf.getvalue())
        else:
            require(dest.read_text()==buf.getvalue(), 'STA drift')


if __name__=='__main__':
    main()
