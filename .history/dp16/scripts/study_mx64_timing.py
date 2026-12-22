"""End-to-end dual block32 RNE, including carry dependencies, C at S5 and rescue."""
import argparse
import csv
import io
from pathlib import Path
from random import Random
from study_accumulate import (BASE,CONFIG,LAYOUTS,WindowGraph,add_to_d,buffer_tree,cases,
                              final_cpa,finalize,load_lib,make,measure,read_graph,ref,
                              require,shifted_cases,simulate,drive,word)
from study_mx32_timing import scale_path
from study_mx64_merge import records, exact, parts, rnd
from study_unified import ar,expected
from mx64 import merge


def stimuli(graph):
    # S1 impulses: each of 32 terms per block can encode 1 or 144 (0.5² or 6²).
    port=ar.ports(graph['taps'])
    one=[next(w for w,col in lane if not col) for lane in port[3]]
    full=[sum(1<<w for w,_ in lane) for lane in port[3]]
    def encode(x):
        if abs(x)<=32:
            return [1]*abs(x)+[0]*(32-abs(x))
        if abs(x)%144==0:
            return [144]*(abs(x)//144)+[0]*(32-abs(x)//144)
        raise ValueError(x)
    def factors(e):
        return min(e+256,254),max(0,e+2)
    def sample(x,h,y,l,c):
        rows=encode(x)+encode(y)
        data=[]
        for j in range(16):
            uv=meta=0
            for k in range(4):
                val=rows[4*j+k]
                if val:
                    uv|=full[k] if val==144 else 1<<one[k]
                meta|=(6 if val==144 else 2)<<(3*k)
                meta|=int((x if j<8 else y)<0)<<(12+k)
                meta|=int(val==0)<<(16+k)
            data.append((uv,meta))
        scales=tuple((ref.UE8,*factors(e)) for e in (h,l))
        code=8 | 8<<4 | 3<<8
        desc=code | 2<<10 | 1<<13 | 1<<20
        packed=sum((a|b<<8)<<(16*i) for i,(_,a,b) in enumerate(scales))
        t=expected(-1,ar.Issue(-1,code,tuple(data),scales),port,desc,packed,'edge')
        require([b[0] for b in t.blocks]==[x,y],'S1 impulse')
        return t,c,exact((x,h),(y,l),parts(c))
    rng=Random(20261224)
    for case,x,h,y,l,c in records(rng):
        if case not in ('cancel_c','gap','tie','cancel_pair') or rng.randrange(16):
            continue
        x=rng.choice((1,3,-1,-3,16,-32,4608,-4608))
        y=rng.choice((0,-1,1,-31,31,4608,-4608))
        if case=='cancel_c':
            c=rnd(-x,h)
        if case=='cancel_pair':
            y=-x
        yield sample(x,h,y,l,c)
        yield sample(y,l,x,h,c)
    for h in (-161,-160,-150,-149,-140,-1,0,115):
        for x in (1,3,16,4608,-4608):
            for c in (rnd(-x,h),rnd(-1,h),1,0x80000000):
                yield sample(x,h,-3,h-72,c)
    for h in range(-126,-96):
        yield sample(-1,h,1,-234,0)
        yield sample(1,h,-1,-234,0x80000000)
    yield sample(3,0,1,-100,0xbf800000)
    yield sample(1,0,1,-100,0xbf800000)
    yield sample(1,0,-1,-100,0xbf800000)


def check(g,out,tests,inputs,answers,observed=None):
    n=len(tests)
    delay=6+len(out.stages)
    launch=drive(tests,{w:src for w,src in g.src.items() if src[0]!='c'})
    stats=[0,0,0]
    for fault in (False,True):
        count=384 if fault else n
        mask=(1<<(count+delay))-1
        wave={w:v&mask for w,v in launch.items()}
        valid=[t<count and (not fault or t%11 not in (1,8)) for t in range(count+delay)]
        run=[not fault or t not in (7,34,118,174,310) for t in range(count+delay)]
        for wire,(key,bit) in g.src.items():
            if key=='c':
                wave[wire]=sum(((x>>bit)&1)<<(i+4) for i,x in enumerate(inputs[:count]))
            elif key in ('valid','run'):
                wave[wire]=sum(int(x)<<i for i,x in enumerate(valid if key=='valid' else run))
        data=simulate(g.cells,wave,mask)
        for t in range(count+delay):
            j=t-delay
            active=j>=0 and valid[j] and all(run[j:t])
            require(data[out.valid]>>t&1==active,('valid',t))
            if not active: continue
            test=tests[j]
            got=word(data,out.data,t)
            if observed is not None and not fault:
                observed.append(got)
            if got!=answers[j]:
                require((test.desc&1023) in (1,16,17,51),
                        (test.tag,test.sequence,test.blocks,hex(inputs[j]),hex(got),hex(answers[j])))
                stats[2]+=int(not fault)
            if not fault:
                stats[0]+=1
                stats[1]+=int((test.desc>>10&3)==2)
    return stats


def main():
    p=argparse.ArgumentParser()
    p.add_argument('binary_dir',type=Path)
    p.add_argument('work',type=Path)
    p.add_argument('--logic-only',action='store_true')
    p.add_argument('--save',action='store_true')
    p.add_argument('--fanouts',nargs='+',type=int,default=[4,8,12,16])
    p.add_argument('--variant',choices=('serial','parallel','split'),default='split')
    args=p.parse_args()
    graph=next(g for g in read_graph(args.binary_dir/'shift_probe') if g['layout']=='group')
    raw,frames,oracle=cases(args.binary_dir,graph)
    tests=[t for t in raw if (t.desc>>10&3)<3]
    tests,answers=shifted_cases(args.binary_dir,tests,frames,oracle)
    pairs=[(t,frames[t.tag//8][2][t.tag%8][4]&0xffffffff,b if b!=-1 else a)
           for t,(a,b) in zip(tests,answers)]
    pairs.extend(stimuli(graph))
    Random(20261223).shuffle(pairs)
    tests,inputs,answers=zip(*pairs)
    cuts,_,fast=LAYOUTS['early12']
    lib=None if args.logic_only else load_lib(args.work)
    rows=[]
    for fanout in ([8] if args.logic_only else args.fanouts):
        g=WindowGraph()
        s5=final_cpa(g,make(g,graph['taps'],2,True,True))
        pair=merge(g,s5,args.variant)
        root=finalize(g,s5,*CONFIG['encoded'],mx=scale_path(g),pair=pair)
        out=add_to_d(g,root,cuts,s5,fast,pair)
        buffer_tree(g.cells,fanout)
        checked,dual,delta=check(g,out,tests,inputs,answers)
        require(checked==len(tests) and delta==38 and checked-dual==8320,'coverage')
        print(fanout,checked,dual,delta,flush=True)
        if not lib: continue
        labels=['s2','s3','s4','s5','s6','s7']+out.stages
        paths=[(b,a,b) for a,b in zip(['src']+labels,labels)]
        paths+=[('c','ctrl_c','s6'),('flush','src','* '.join(labels[1:]))]
        spec=dict(layout='mx64_'+args.variant,fanout=fanout)
        data=measure(g.cells,spec,lib,args.work,stage_paths=paths)
        spec.update({k:data[k+'_ps'] for k,_,_ in paths})
        spec.update(worst_ps=data['worst_ps'],um2=data['um2'],checked=checked,dual=dual,window_diff=delta)
        print(spec,flush=True)
        rows.append(spec)
    if rows:
        buf=io.StringIO()
        writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        path=BASE/'docs/experiments/mx64'/(args.variant+'.csv')
        if args.save:
            require(args.fanouts==[4,8,12,16],'incomplete sweep')
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(buf.getvalue())
        elif len(rows)==4:
            require(path.read_text()==buf.getvalue(),'timing drift')


if __name__=='__main__':
    main()
