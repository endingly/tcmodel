"""Non-block-scaled S6-S7. No scale-factor fetch or scale arithmetic."""
import argparse
from collections import Counter
import csv
from dataclasses import replace
from fractions import Fraction
import io
from pathlib import Path

import subprocess
from types import SimpleNamespace

from study_unified import (BASE, WindowGraph, buffer_tree, cases, drive, load_lib, make,
                           measure, read_graph, ref, require, simulate)
from study_s2_s4 import ar
from unified import final_cpa
from finalize import finalize

CONFIG = dict(direct=(False, False, False), anticipate=(True, False, False),
              split=(True, True, False), local=(True, True, True),
              dual=(True, False, True), predict=(True, 'predict', True),
              encoded=('code', 'predict', True))


def word(values, wires, t):
    return sum(((values[w] >> t) & 1) << i for i, w in enumerate(wires) if w)


def signed(x, width):
    return x-(1 << width) if x >> (width-1) & 1 else x


def check_root(values, root, t, desc, value, base, flags):
    """Compare before C, including all 85 significant bits on the extended path."""
    payload = word(values, root.payload, t)
    exponent = signed(word(values, root.exponent, t), 10)
    tag = word(values, root.desc, t)
    status = word(values, root.status, t)
    require(tag == desc, 'format drift')
    integer = (desc >> 8 & 3) == 1
    legacy = (desc & 1023) == 0 and (desc >> 13 & 3) == 1 and not (desc >> 16 & 15)
    require(status >> 4 == legacy + 2*integer, 'route')
    if integer:
        require(signed(payload & 0xffffffff, 32) == value, 'S32 bypass')
        return value, False
    nan = bool(flags.nan or (flags.pos_inf and flags.neg_inf))
    inf = bool((flags.pos_inf or flags.neg_inf) and not nan)
    zero = not (nan or inf or value)
    negative = not nan and (flags.neg_inf if inf else (flags.all_neg_zero if zero else value < 0))
    require((status & 15) == int(negative)+2*zero+4*inf+8*nan, ('flags', status, desc, value))
    if nan or inf:
        return None, False
    if zero:
        return Fraction(0), negative
    exact = value*ref.power(base)
    if legacy:
        unit = ref.power(abs(value).bit_length()-28+base)
        exact = round(exact/unit)*unit
        require(not payload & ((1 << 57)-1), 'FP16 root tail')
    got = (-1 if negative else 1)*payload*ref.power(exponent-84)
    require((payload >> 84) == 1 and got == exact, ('normalization', desc, value, got, exact))
    return got, False


def finish(number, minus_zero, flags, dtype, c, desc):
    """Software-only C and target rounding. No S8-S9 delay assigned here."""
    if dtype == ref.S32:
        answer = number+(signed(c, 32) if c >= 0 else 0)
        if desc >> 15 & 1:
            answer = min((1 << 31)-1, max(-(1 << 31), answer))
        return answer & 0xffffffff
    sign = 0x8000 if dtype == ref.F16 else 0x80000000
    infinity = 0x7c00 if dtype == ref.F16 else 0x7f800000
    if number is None:
        if flags.nan or (flags.pos_inf and flags.neg_inf):
            return 0x7e00 if dtype == ref.F16 else 0x7fc00000
        return infinity | (sign if flags.neg_inf else 0)
    if c >= 0:
        minus_zero &= c == sign
        number += ref.value(dtype, c)*ref.power(-(desc >> 16 & 15))
    return sign if minus_zero and not number else ref.encode(number, dtype)


def shifted_cases(binary, tests, frames, oracle):
    """Exercise old-D shifts independently of the per-block-scale feature."""
    requests, extra = [], []
    for case in tests:
        if case.desc & 1023 not in (0, 17, 51):
            continue
        idx, dot = divmod(case.tag, 8)
        a, b, _, dt, c, flags = frames[idx][2][dot]
        if c < 0:
            continue
        shift = case.tag%15+1
        at = case.desc & 15
        kind = ref.TENSOR if at == ref.TF32 else ref.HALF
        requests.append(' '.join(map(str, (kind, at, at, dt, 0, 0, flags, shift, c, *a, *b))))
        extra.append(replace(case, desc=case.desc | (shift << 16)))
    lines = subprocess.check_output([binary/'s4_reference', '--vectors'],
                                    input='\n'.join(requests)+'\n', text=True).splitlines()
    require(len(lines) == len(extra) and len({x.desc >> 16 & 15 for x in extra}) == 15, 'D shifts')
    answers = [oracle[case.tag] for case in tests]+[tuple(map(int, row.split())) for row in lines]
    return tests+extra, answers


def check(g, root, tests, frames, oracle, wave):
    n = len(tests)
    stats = Counter()
    for stress in (False, True):
        length = 128 if stress else n
        mask = (1 << (length+6))-1
        launch = {wire: data & mask for wire, data in wave.items()}
        valid = [t < length and (not stress or t%9 not in (1, 2)) for t in range(length+6)]
        run = [not stress or t not in (5, 27, 61, 98) for t in range(length+6)]
        for wire, (field, bit) in g.src.items():
            if field in ('valid', 'run'):
                launch[wire] = sum(int(x) << i for i, x in enumerate(valid if field=='valid' else run))
        vals = simulate(g.cells, launch, mask)
        for t in range(length+6):
            active = t >= 6 and valid[t-6] and all(run[t-6:t])
            require((vals[root.valid] >> t & 1) == active, 'S7 validity')
            if not active:
                continue
            test = tests[t-6]
            require(len(test.blocks)==1 and not test.scales and not (test.desc >> 10 & 3), 'scale')
            v, _, base, flags, _ = test.blocks[0]
            number, nz = check_root(vals, root, t, test.desc, v, base, flags)
            if stress:
                continue
            _, _, _, dt, c, _ = frames[test.tag//8][2][test.tag%8]
            actual = finish(number, nz, flags, dt, c, test.desc)
            exact, fp16 = oracle[t-6]
            target = fp16 if fp16 >= 0 else exact
            stats['checked'] += 1
            stats['p28'] += fp16 >= 0
            stats['shifted'] += bool(test.desc >> 16 & 15)
            stats['integer'] += dt == ref.S32
            stats['legacy_exact_diff'] += fp16 >= 0 and fp16 != exact
            if actual != target:
                require((test.desc & 1023) in (1, 16, 17, 51), ('unexpected mismatch', test.tag))
                # The entire difference must already be present at the S5 B16 window.
                before = None if flags.nan or flags.pos_inf or flags.neg_inf else v*ref.power(base)
                require(actual == finish(before, flags.all_neg_zero, flags, dt, c, test.desc), 'new error')
                stats['window_diff'] += 1
    return stats


def directed(config, binary):
    # Check every leading position and both neighbors, even for unreachable
    # signed patterns. Use an isolated S5 register bank for this stress test.
    g = WindowGraph()
    def field(name, size):
        return [g.source(name, i) for i in range(size)]
    g.source('run', 0)
    s5 = SimpleNamespace(descriptor=field('desc', 21), top=field('top', 5), rows=[field('x', 85)],
                         flags=field('flags', 5), valid=g.source('valid', 0))
    root = finalize(g, s5, *config)
    buffer_tree(g.cells, 8)
    samples = []
    for j in range(85):
        for delta in (-1, 0, 1):
            for sign in (-1, 1):
                x = sign*((1 << j)+delta)
                if -(1 << 84) <= x < (1 << 84):
                    samples.append((17 | (1 << 13), j%32, x, 0))
    residual = len(samples)
    samples.append((1<<13 | 1<<20, 3, (1<<48)+1, 0))
    for sign in (-1, 1):
        for x in ((1<<48)+(1<<20), (1<<48)+3*(1<<20), (2<<48)-(1<<20)):
            samples.append((1<<13, 3, x*sign, 0))
    for f in (0, 1, 2, 4, 6, 8, 24):
        samples.append((1<<13, 3, 0, f))
    # Illegal-to-this-stage inputs must never produce a valid unscaled root.
    for desc in (1<<10, 2<<10, 3<<10, 3<<8):
        samples.append((desc, 0, 7, 0))
    mask = (1 << (len(samples)+2))-1
    wave = {}
    for wire, (name, bit) in g.src.items():
        if name in ('run', 'valid'):
            wave[wire] = mask
        else:
            i = ['desc', 'top', 'x', 'flags'].index(name)
            wave[wire] = sum(((v[i] >> bit) & 1) << t for t, v in enumerate(samples))
    vals = simulate(g.cells, wave, mask)
    for t, (desc, top, value, status) in enumerate(samples, 2):
        valid = not (desc >> 10 & 3) and (desc >> 8 & 3) != 3
        require((vals[root.valid] >> t & 1) == valid, 'scaled mode escaped')
        if valid:
            flags = ar.Flags(*(bool(status >> i & 1) for i in range(5)))
            check_root(vals, root, t, desc, value, 16*top-317 if desc & 255 else -48, flags)
    # Nonzero exact residue lost at the existing p28 boundary, before adding C.
    a = [0x3c00, 1]+[0]*14
    line = ' '.join(map(str, [0,0,0,2,0,0,0,-1,0xbf800000,*a,*a]))+'\n'
    oracle = subprocess.check_output([binary/'s4_reference', '--vectors'], input=line, text=True)
    exact, legacy = map(int, oracle.split())
    exp = signed(word(vals, root.exponent, residual+2), 10)
    mag = word(vals, root.payload, residual+2)
    recovered = mag*ref.power(exp-84)
    require(exact == 0x27800000 and legacy == 0 and ref.encode(recovered-1, ref.F32) == legacy,
            'FP16 root lost-residue contract')
    require(len(samples) == 525, "directed coverage")
    return len(samples)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary_dir', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('--fanout', type=int, default=8, choices=[4,8,12,16])
    p.add_argument('--logic-only', action='store_true')
    p.add_argument('--save', action='store_true')
    args = p.parse_args()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout']=='group')
    tests, frames, oracle = cases(args.binary_dir, graph, unscaled_only=True)
    tests, answers = shifted_cases(args.binary_dir, tests, frames, oracle)
    require(len(frames)==60*12, 'unscaled formats')
    lib = None if args.logic_only else load_lib(args.work)
    rows = []
    for arch, config in CONFIG.items():
        edges = directed(config, args.binary_dir)
        g = WindowGraph()
        s4 = make(g, graph['taps'], 2, True, True)
        s5 = final_cpa(g, s4)
        root = finalize(g, s5, *config)
        buffer_tree(g.cells, args.fanout)
        wave = drive(tests, g.src)
        metrics = check(g, root, tests, frames, answers, wave)
        print(arch, metrics, edges, flush=True)
        if lib:
            spec = dict(arch=arch, fanout=args.fanout)
            paths = [('s2','src','s2'), ('s3','s2','s3'), ('s4','s3','s4'),
                     ('s5','s4','s5'), ('s6','s5','s6'), ('s7','s6','dst'),
                     ('flush','src','s3* s4* s5* s6* dst')]
            result = measure(g.cells, spec, lib, args.work, stage_paths=paths)
            spec.update({k: result[k] for k in ('s2_ps','s3_ps','s4_ps','s5_ps','s6_ps','s7_ps',
                                                'flush_ps','worst_ps','um2')})
            for stage in ('s6', 'dst'):
                spec[stage+'_bits'] = sum(inst.startswith(stage) for _,inst,_ in g.cells)
            spec.update({key:metrics[key] for key in ('checked','p28','integer','shifted',
                                                       'window_diff','legacy_exact_diff')})
            rows.append(spec)
            print(spec, flush=True)
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        dest = BASE/f'docs/experiments/finalize/fanout{args.fanout}.csv'
        if args.save:
            dest.parent.mkdir(exist_ok=True)
            dest.write_text(buf.getvalue())
        else:
            require(dest.read_text() == buf.getvalue(), 'finalize STA drift')


if __name__ == '__main__':
    main()
