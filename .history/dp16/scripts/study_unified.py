"""All-format single physical DP16, including runtime control and scale association."""
import argparse
import csv
import io
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from study_b_control import buffer_tree, measure, require, simulate
from study_unpack import build, read_graph
from study_b_shift import load_lib
from study_max_timing import WindowGraph
from study_s2_s4 import ar, ref, BASE, tail, vectors
from unified import make


@dataclass(frozen=True)
class Case:
    tag: int
    desc: int
    scales: int
    payload: tuple
    top: int
    blocks: tuple
    sequence: str


def expected(tag, issue, port, descriptor, encoded_scales, sequence):
    # Independent mathematical reference on the old exact grid. Only wide BF/TF
    # and exploratory mixed inputs use the B16 window.
    ty = issue.code & 15
    bt = issue.code >> 4 & 15
    mode = issue.code >> 8
    top = 3
    if not mode and (ty or bt):
        top = max((meta & 511) >> 4 if not (meta & ((1 << 16) | (1 << 20) | (1 << 22))) else 0
                  for _, meta in issue.payload[:8 if ty == 3 else 16])
    sources = ar.s2(issue, port, True).blocks
    result = []
    for block in sources:
        base = block.base
        if mode == 2:
            base -= 2
        elif not mode and (ty or bt):
            p = ar.FLOAT[ty][0]+ar.FLOAT[bt][0]
            payload = 81 if ty == 3 else 80
            base = top*16+15+p-payload-ar.FLOAT[ty][1]-ar.FLOAT[bt][1]
        shift = block.base-base
        total = 0
        for fine, coarse, negative in block.rows:
            scale = coarse+shift
            x = fine << scale if scale >= 0 else fine >> -scale
            total += -x if negative else x
        width = block.width if mode == 3 else 85
        require(-(1 << (width-1)) <= total < 1 << (width-1), 'unrepresentable reference')
        result.append((total, width, base, block.flags, block.scale))
    return Case(tag, descriptor, encoded_scales, issue.payload, top, tuple(result), sequence)


def cases(binary, graph, unscaled_only=False):
    wave, frames, oracle = vectors(binary, unscaled_only)
    s1 = simulate(build(graph, False, 8), wave, (1 << (len(frames)+2))-1)
    port = ar.ports(graph['taps'])
    tests = []
    for t, (code, _, group) in enumerate(frames, 2):
        def word(key, n):
            return sum(((s1[key+str(i)] >> t) & 1) << i for i in range(n))
        require(word('oid', 10) == code, 'S1 tag mismatch')
        for dot, (_, _, scales, dt, c, flags) in enumerate(group):
            tag = (t-2)*8+dot
            ctrl = {0: 0, 1: 1, 2: 2, 4: 3}[len(scales)] << 10
            ctrl |= (1 << 12) if scales and scales[0][0] == ref.UE4 else 0
            ctrl |= (ref.F16, ref.F32, ref.S32).index(dt) << 13
            ctrl |= (flags >> 2) << 15 | int(c >= 0) << 20
            packed = sum((a | b << 8) << (16*i) for i, (_, a, b) in enumerate(scales))
            data = tuple((word(f'x{p}_q', 60), word(f'meta{p}_', 24))
                         for p in range(dot*16, dot*16+16))
            entry = ar.Issue(tag, code, data, scales)
            tests.append(expected(tag, entry, port, code | ctrl, packed, 'real'))
    # Deliberately change formats between successive edges of the same instance.
    random.Random(20261221).shuffle(tests)
    transitions = {(x.desc >> 8 & 3, y.desc >> 8 & 3) for x,y in zip(tests, tests[1:])}
    require(len(transitions) == (9 if unscaled_only else 16), 'missing transition')
    return tests, frames, oracle


def fp4_edges(graph):
    # 3×3=9 can be represented by the sum and carry of the 2×2 multiplier.
    # Use the actual column weights and sweep all sign patterns at slot boundaries.
    lanes = ar.ports(graph['taps'])[3]
    uv = sum(1 << wire for mapping in lanes for wire, col in mapping)
    code = 8 | 8 << 4 | 3 << 8
    for count in (2, 4):
        scales = ((ref.UE8, 127, 127),)*count
        desc = code | (3 if count == 4 else 2) << 10 | 1 << 13
        packed = sum(0x7f7f << (16*i) for i in range(count))
        for pattern in range(16):
            signs = [15 if (pattern >> (j//4)) & 1 else 0 for j in range(16)]
            data = tuple((uv, 0xdb6 | x << 12) for x in signs)
            issue = ar.Issue(-1, code, data, scales)
            yield expected(-1, issue, ar.ports(graph['taps']), desc, packed, 'max')
        for index in range(64):
            data = []
            for j in range(16):
                active = j == index//4
                lane = index%4
                bits = sum(1 << w for w, _ in lanes[lane]) if active else 0
                zero = 15 ^ ((1 << lane) if active else 0)
                data.append((bits, 0xdb6 | 15 << 12 | zero << 16))
            issue = ar.Issue(-1, code, tuple(data), scales)
            yield expected(-1, issue, ar.ports(graph['taps']), desc, packed, 'impulse')


def drive(tests, sources):
    # Bit t on each input wire is one edge. Transpose by position once.
    n = len(tests)
    vec = {}
    words = {}
    for wire, (field, bit) in sources.items():
        if field in ('valid', 'run'):
            vec[wire] = (1 << (n + (2 if field == 'run' else 0)))-1
            continue
        if field not in words:
            if isinstance(field, str):
                words[field] = [getattr(test, field) for test in tests]
            else:
                select, pos = field
                idx = int(select == 'meta')
                words[field] = [test.payload[pos][idx] for test in tests]
        data = bytearray((n+7)//8)
        for t, value in enumerate(words[field]):
            if value >> bit & 1:
                data[t//8] |= 1 << (t%8)
        vec[wire] = int.from_bytes(data, 'little')
    return vec


def extract(test, out, word):
    desc = word(out.descriptor)
    scale_bits = word(out.scales)
    top = word(out.top)
    require((desc, top, scale_bits) == (test.desc, test.top, test.scales),
            ('sideband', test.tag, desc, top, test.top))
    rows = [word(r) for r in out.rows]
    mode = desc >> 8 & 3
    groups = (0, 1, 2, 4)[desc >> 10 & 3]
    require(len(test.blocks) == max(1, groups), 'block count')
    blocks = []
    if mode == 3:
        require(not ((rows[0] | rows[1]) >> 64), 'FP4 bits above last slot')
        if groups == 2:
            require(not ((rows[0] | rows[1]) & 0xffff0000ffff0000), 'FP4 unused slots')
    for i, (expected_sum, width, base, flags, scale) in enumerate(test.blocks):
        if mode == 3:
            start = i*64//groups
            pair = [(r >> start)&65535 for r in rows]
            # Inspect BEFORE truncation; a missing 4096 term could otherwise pass.
            require(sum(pair) == 512*(64//groups)+expected_sum,
                    ('slot guard', test.tag, test.sequence, i, pair, expected_sum))
            pair = [v & ((1 << width)-1) for v in pair]
            idx = 2*i*(4//groups)
            status = word(out.fp4_flags) >> idx
            if groups == 2:
                status &= status >> 2
            actual_flags = ar.Flags(False, False, False, bool(status & 1), bool(status & 2))
        else:
            pair = rows
            actual_flags = ar.Flags(*(bool(word(out.flags) >> j & 1) for j in range(5)))
        require(actual_flags == flags, ('flags', test.tag, actual_flags, flags))
        require((sum(pair)-expected_sum) % (1 << width) == 0, ('result', test.tag, desc, pair, expected_sum))
        blocks.append(ar.Block(width, base, actual_flags, scale, tuple(pair)))
    return ar.Batch(test.tag, desc & 1023, tuple(blocks))


def check(g, output, tests, wave, oracle=None, frames=None):
    values = simulate(g.cells, wave, (1 << (len(tests)+3))-1)
    require(values[output.valid] == ((1 << len(tests))-1) << 3, 'II / drain')
    metrics = Counter()
    for t, test in enumerate(tests, 3):
        def word(wires):
            return sum(((values[w] >> t) & 1) << i for i, w in enumerate(wires) if w)
        result = extract(test, output, word)
        metrics[test.sequence] += 1
        if frames is None or test.tag < 0:
            continue
        idx, dot = divmod(test.tag, 8)
        _, _, cases_ = frames[idx]
        _, _, _, dt, c, flags = cases_[dot]
        exact, legacy = oracle[test.tag]
        actual = tail(result, dt, c, flags, False)
        wide_window = result.code in (1, 16, 17, 51)
        if actual != exact:
            require(wide_window, ('unexpected D mismatch', test.tag, actual, exact))
            metrics['window_diff'] += 1
            metrics['diff'+str(result.code)] += 1
            metrics['case'+str(frames[idx][1])] += 1
        metrics['window' if wide_window else 'exact'] += 1
        if legacy != -1:
            require(tail(result, dt, c, flags, True) == legacy, 'legacy FP16 changed')
            metrics['legacy'] += 1
    return metrics


def flush_test(g, output, tests, wave):
    length = 128
    mask = (1 << (length+3))-1
    launch = {name: bits & mask for name, bits in wave.items()}
    valid = [i%7 not in (2, 3) and i < length for i in range(length+3)]
    run = [i not in (6, 18, 55, 80) for i in range(length+3)]
    for wire, (field, _) in g.src.items():
        if field in ('valid', 'run'):
            launch[wire] = sum(int(x) << i for i,x in enumerate(valid if field == 'valid' else run))
    val = simulate(g.cells, launch, mask)
    for t in range(length+3):
        expected = t >= 3 and valid[t-3] and all(run[t-3:t])
        require((val[output.valid] >> t & 1) == expected, 'flush or bubble')
        if expected:
            def word(wires):
                return sum(((val[w] >> t) & 1) << i for i,w in enumerate(wires) if w)
            extract(tests[t-3], output, word)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary_dir', type=Path)
    p.add_argument('work', type=Path)
    p.add_argument('--logic-only', action='store_true')
    p.add_argument('--save', action='store_true')
    p.add_argument('--fanout', type=int, choices=(4, 8, 12, 16), default=8)
    args = p.parse_args()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout'] == 'group')
    tests, frames, oracle = cases(args.binary_dir, graph)
    tests += list(fp4_edges(graph))
    lib = None if args.logic_only else load_lib(args.work)
    rows = []
    waves = {}
    for arch in ('direct', 'grouped', 'parallel'):
        for cut in ((2,) if args.logic_only else (2, 3, 4)):
            g = WindowGraph()
            output = make(g, graph['taps'], cut, arch != 'direct', arch == 'parallel')
            buffer_tree(g.cells, args.fanout)
            signature = tuple(g.src.items())
            if signature not in waves:
                waves[signature] = drive(tests, g.src)
            metrics = check(g, output, tests, waves[signature], oracle, frames)
            flush_test(g, output, tests, waves[signature])
            print(arch, cut, metrics, flush=True)
            if lib:
                spec = dict(architecture=arch, cut=cut, fanout=args.fanout)
                paths = [('s2','src','s2'), ('s3','s2','s3'), ('s4','s3','dst'), ('flush','src','s3* dst')]
                result = measure(g.cells, spec, lib, args.work, stage_paths=paths)
                spec.update({key: result[key] for key in ('s2_ps','s3_ps','s4_ps','flush_ps','worst_ps','um2')})
                for stage in ('s2','s3','dst'):
                    spec[stage+'_bits'] = sum(inst.startswith(stage) for _, inst, _ in g.cells)
                spec.update({key: metrics[key] for key in ('real','max','impulse','exact','window','window_diff','legacy','diff51','diff17','diff1','diff16','case2','case6')})
                print(spec, flush=True)
                rows.append(spec)
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        dest = BASE/f'docs/experiments/unified/fanout{args.fanout}.csv'
        if args.save:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(buf.getvalue())
        else:
            require(dest.read_text() == buf.getvalue(), 'unified STA drift')


if __name__ == '__main__':
    main()
