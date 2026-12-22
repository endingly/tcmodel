"""Verify MX32 + unscaled paths on the same ASAP7 early12 local cell graph."""
import argparse
import csv
import io
from dataclasses import replace
from pathlib import Path
from study_accumulate import (BASE, CONFIG, LAYOUTS, WindowGraph, add_to_d, buffer_tree, cases,
                              final_cpa, finalize, integrated, load_lib, make, measure, read_graph,
                              require, shifted_cases, simulate)
from mx32 import scale_path


def adjusted(t):
    x, width, base, flags, scales = t.blocks[0]
    if scales:
        _, a, b = scales
        base += a+b-254
        flags = replace(flags, nan=flags.nan or 255 in (a,b))
    return replace(t, blocks=((x,width,base,flags,scales),))


def exhaust_exponents():
    """Bit-plane check from the independent A review; no D or accumulator assumed."""
    g = WindowGraph()
    for key, length in [('desc',8), ('scales',16)]:
        for i in range(length):
            g.source(key, i)
    base, invalid = scale_path(g)
    buffer_tree(g.cells, 8)
    count = 1 << 16
    mask = (1 << count)-1
    # At cycle t input A is t%256, B is t//256. Each wire alternates runs of 0 and 1.
    sf = [(mask // ((1 << (1 << i))+1)) << (1 << i) for i in range(16)]
    row = (1 << 256)-1
    expected_nan = ((mask // row) << 255) | (row << (count-256))
    offsets = {4:10, 5:17, 6:4, 7:5, 8:2}
    for a, da in offsets.items():
        for b, db in offsets.items():
            code = a + (b << 4)
            wave = {wire: sf[i] if key == 'scales' else mask if (code >> i) & 1 else 0
                    for wire, (key, i) in g.src.items()}
            data = simulate(g.cells, wave, (1 << (count+4))-1)
            require(data[invalid] >> 4 == expected_nan, ('UE8M0 invalid',a,b))
            planes = [(data[w] >> 4).to_bytes(count//8, 'little') for w in base]
            for t in range(count):
                got = sum(((plane[t//8] >> (t%8)) & 1) << j for j, plane in enumerate(planes))
                require(got == ((t%256 + t//256 - 254 - da - db) & 1023), ('base',a,b,t))
    print('25 x 65536 scale exponent and NaN combinations passed', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary_dir',type=Path)
    parser.add_argument('work',type=Path)
    parser.add_argument('--logic-only',action='store_true')
    parser.add_argument('--save',action='store_true')
    args = parser.parse_args()
    exhaust_exponents()
    graph = next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout']=='group')
    tests, frames, answers = cases(args.binary_dir,graph)
    tests = [adjusted(t) for t in tests if (t.desc>>10 & 3) < 2]
    scaled = [t for t in tests if t.desc>>10 & 1]
    require(len({t.desc & 255 for t in scaled})==25 and len(scaled)==2400,'MX coverage')
    tests, answers = shifted_cases(args.binary_dir, tests, frames, answers)
    cuts, early, fast = LAYOUTS['early12']
    lib = None if args.logic_only else load_lib(args.work)
    rows = []
    for fanout in ([8] if args.logic_only else [4,8,12,16]):
        g = WindowGraph()
        s5 = final_cpa(g, make(g, graph['taps'], 2, True, True))
        root = finalize(g, s5, *CONFIG['encoded'], mx=scale_path(g))
        out = add_to_d(g, root, cuts, s5, fast)
        buffer_tree(g.cells,fanout)
        stats = integrated(g,root,out,tests,frames,answers,early)
        require(stats['checked']==len(tests),'missing D')
        print(fanout,len(scaled),stats,flush=True)
        if not lib:
            continue
        labels = ['s2','s3','s4','s5','s6','s7']+out.stages
        paths = [(b,a,b) for a,b in zip(['src']+labels,labels)]
        paths += [('c','ctrl_c','s6'),('flush','src','* '.join(labels[1:]))]
        spec = dict(layout='mx32',fanout=fanout)
        data = measure(g.cells,spec,lib,args.work,stage_paths=paths)
        spec.update({k:data[k+'_ps'] for k,_,_ in paths})
        spec.update(worst_ps=data['worst_ps'],um2=data['um2'],checked=stats['checked'],
                    mx32=len(scaled),window_diff=stats['window_diff'])
        print(spec,flush=True)
        rows.append(spec)
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        path = BASE/'docs/experiments/mx32/asap7.csv'
        if args.save:
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(buf.getvalue())
        else:
            require(buf.getvalue()==path.read_text(),'MX32 timing drift')


if __name__=='__main__':
    main()
