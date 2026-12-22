"""Controlled area experiments on the raw-to-S1, absolute-value M4N2 graph."""
import argparse
from collections import defaultdict
import csv
from functools import partial
from pathlib import Path

from study_b_control import buffer_tree, measure, require
from study_b_shift import load_lib, read_graph
from study_s0_hold import latch
from study_unpack import Gates, build, metadata, vectors, verify

# Field numbers of the 22-bit folded metadata. In byte mode all of these 18 bits are zero.
OVERLAY = (*range(12), 14, 15, 18, 19, 20, 21)


class AreaGates(Gates):
    def __init__(self, cells, *, shared, adder):
        super().__init__(cells)
        self.shared = shared
        self.adder = adder

    def choose(self, terms):
        if not self.shared:
            return super().choose(terms)
        # The same source bit is selected by several formats. Share the enable
        # across positions and rows on the same side, and pay for its buffers.
        enables = defaultdict(list)
        for bit, control in terms:
            enables[bit].append(control)
        return super().choose([(bit, self.tree(sorted(keys))) for bit, keys in enables.items()])

    def tree(self, bits, kind='OR2x2'):
        if not self.shared:
            return super().tree(bits, kind)
        row = list(dict.fromkeys(x for x in bits if x))
        if len(row) <= 2:
            return super().tree(row, kind)
        op = kind.split('2')[0]
        result = []
        for j in range(0, len(row), 5):
            group = row[j:j+5]
            if len(group) < 3:
                result.append(super().tree(group, kind))
            else:
                result.append(self.gate(f'{op}{len(group)}x1', **dict(zip('ABCDE', group))))
        return self.tree(result, kind)

    def add(self, x, y):
        if self.adder == 'prefix':
            return super().add(x, y)
        low_width = {'ripple': 0, 'low1': 1, 'low3': 3, 'hybrid': 6}.get(self.adder)
        if low_width is not None:
            # The ASAP7 FA and HA have inverted outputs.
            carry = None
            result = []
            for i, (a, b) in enumerate(zip(x, y)):
                if i < low_width:
                    p, g = self.xor(a, b), self.both(a, b)
                    result.append(self.xor(p, carry))
                    carry = self.gate('AO21x1', A1=p, A2=carry, B=g) if carry else g
                    continue
                label = f'rc{len(self.cells)}'
                pins = dict(A=a, B=b, SN=label+'s', CON=label+'c')
                if carry:
                    pins['CI'] = carry
                self.cells.append(('FAx1' if carry else 'HAxp5', label, pins))
                result.append(self.inv(pins['SN']))
                carry = self.inv(pins['CON'])
            return result+[carry]
        require(self.adder == 'serial', 'unknown adder')
        # Ripple carry using AO21, with the per-bit propagate computed in parallel.
        carry = None
        result = []
        for a, b in zip(x, y):
            p, g = self.xor(a, b), self.both(a, b)
            result.append(self.xor(p, carry))
            carry = self.gate('AO21x1', A1=p, A2=carry, B=g) if carry else g
        return result+[carry]


def folded(g, x, y):
    # Z = zero | nan, I = infinity | nan. OR merges the two operands and
    # turns zero times infinity into the NaN code without a separate detector.
    return (g.add(x[:11], y[:11]) + [g.xor(a, b) for a, b in zip(x[11:15], y[11:15])]
            + [g.tree([a, b]) for a, b in zip(x[15:], y[15:])])


def pack(cells, overlay):
    """Insert real recovery logic. Its output FF models a consumer load only."""
    ff = {pins['Q']: pins for _, inst, pins in cells if inst.startswith('dst')}
    remove = set()
    g = Gates(cells, 'pack')
    aliases = {}
    if overlay:
        for d in range(8):
            latch(cells, f'dst_unbyte{d}', f'p{d}_n2', f'unbyte{d}')
    for pos in range(128):
        key = f'meta{pos}_'
        fields = [key+str(i) for i in range(22)]
        if overlay:
            dot = pos//16
            for slot, n in enumerate(OVERLAY, 42):
                # Do not disturb any of the first 42 U/V wires. In byte mode
                # M=0, so M | (byte & tail) implements the overlay in one AO21.
                tail = ff[f'x{pos}_q{slot}']
                tail['D'] = g.gate('AO21x1', A1=tail['D'], A2=f'p{dot}_c2', B=ff[fields[n]]['D'])
                remove.add(fields[n])
                fields[n] = g.both(tail['Q'], f'unbyte{dot}')
        # Restore the full 24-bit metadata, including zeros in all unused fields.
        fields.extend([None, None])
        for i in range(2):
            z, inf = fields[16+i], fields[20+i]
            fields[16+i] = g.both(z, g.inv(inf))
            fields[20+i] = g.both(inf, g.inv(z))
            fields[22+i] = g.both(z, inf)
        for i, wire in enumerate(fields):
            aliases[key+str(i)] = wire
            latch(cells, f'sink{pos}_{i}', wire, f'observe{pos}_{i}')
    cells[:] = [c for c in cells if c[2].get('Q') not in remove]
    return aliases


def polarity(cells):
    """The full-adder sum and majority functions are self-dual. HA is not."""
    # A negative wire is usable without the restoring inverter only when all
    # three FA inputs can be taken inverted. Keep any inverter with other sinks.
    negative = {}
    drivers = {}
    for kind, _, pins in cells:
        if kind == 'INVx1':
            drivers[pins['A']] = pins['Y']
    skip = set()
    for kind, _, pins in cells:
        if kind not in ('FAx1', 'HAxp5'):
            continue
        if kind == 'FAx1' and all(pins[k] in negative for k in ('A', 'B', 'CI')):
            for k in ('A', 'B', 'CI'):
                pins[k] = negative[pins[k]]
            for k in ('SN', 'CON'):
                pins[k] = drivers[pins[k]]
                skip.add(pins[k])
        else:
            for k in ('SN', 'CON'):
                negative[drivers[pins[k]]] = pins[k]
    used = {w for _, _, pins in cells for pin, w in pins.items()
            if pin not in ('Y', 'Q', 'SN', 'CON')}
    cells[:] = [c for c in cells if c[0] != 'INVx1' or
                (c[2]['Y'] not in skip and c[2]['Y'] in used)]


def circuit(graph, fanout, *, shared=False, adder='prefix', encoding='plain', dual=False):
    gates = partial(AreaGates, shared=shared, adder=adder)
    fold = encoding != 'plain'
    cells = build(graph, False, 100000, gates=gates, combine=folded if fold else metadata,
                  fold=fold)
    aliases = pack(cells, encoding == 'overlay') if fold else {}
    if dual:
        polarity(cells)
    buffer_tree(cells, fanout)
    outputs = [w for _, _, pins in cells for pin, w in pins.items() if pin in ('Y','Q','SN','CON')]
    require(len(set(outputs)) == len(outputs), 'multiple drivers')
    return cells, aliases


CONFIGS = dict(base={}, flags=dict(encoding='flags'), overlay=dict(encoding='overlay'),
               share=dict(shared=True), ripple=dict(adder='ripple'), serial=dict(adder='serial'),
               dual=dict(dual=True),
               shared_serial=dict(shared=True, adder='serial', encoding='overlay'),
               shared_ripple=dict(shared=True, adder='ripple', encoding='overlay'),
               shared_low1=dict(shared=True, adder='low1', encoding='overlay'),
               shared_low3=dict(shared=True, adder='low3', encoding='overlay'),
               shared_hybrid=dict(shared=True, adder='hybrid', encoding='overlay'),
               combo=dict(shared=True, adder='serial', encoding='overlay', dual=True),
               combo_fa=dict(shared=True, adder='ripple', encoding='overlay', dual=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary_dir', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--fanout', type=int, default=8, choices=[4, 8, 12, 16])
    parser.add_argument('--logic-only', action='store_true')
    parser.add_argument('--cases', nargs='+', choices=CONFIGS)
    args = parser.parse_args()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout'] == 'group')
    require([len(graph['taps'][i]) for i in range(4)] == [42, 60, 26, 16], 'layout drift')
    lib = None if args.logic_only else load_lib(args.work)
    stim = vectors(args.binary_dir/'raw_unpack')
    rows = []
    ref = None
    for kind in dict.fromkeys(['base', *(args.cases or CONFIGS)]):
        cells, aliases = circuit(graph, args.fanout, **CONFIGS[kind])
        signals = verify(cells, graph, stim, False, aliases=aliases, reference=ref)
        if ref is None:
            ref = signals
        print(kind, len(cells), flush=True)
        if lib:
            spec = dict(kind=kind, fanout=args.fanout)
            paths = [('decode', 'src', 'dataa* datab'), ('product_meta', 'dataa* datab', 'dst')]
            if aliases:
                paths.append(('restore', 'dst', 'sink'))
            row = measure(cells, spec, lib, args.work, hold=True, extra_paths=paths)
            row.setdefault('restore_ps', 0)
            row['front_ps'] = max(row[k+'_ps'] for k in ('src','ctrl','data','mode','enable','feedback'))
            rows.append(row)
            print(row, flush=True)
    if rows:
        with (args.work/f'area{args.fanout}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
