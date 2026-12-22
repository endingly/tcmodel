"""D.1: exact sparse alignment at S5, no cycle or area estimate."""
import argparse
import csv
from dataclasses import dataclass
import io
from itertools import permutations
from pathlib import Path
from random import Random
import subprocess

from study_mx64_merge import rnd, parts, align
from study_unified import BASE, WindowGraph, buffer_tree, cases, drive, make, read_graph, ref, simulate
from unified import final_cpa

DEST = BASE/'docs/experiments/mx4_math'
SIGN, INF, NAN = 0x80000000, 0x7f800000, 0x7fc00000


@dataclass
class Sample:
    name: str
    slots: int
    scales: int
    negative: int
    c: int
    golden: int | None = None


def pack_scales(pairs):
    return sum((a | b << 8) << (16*i) for i,(a,b) in enumerate(pairs))


def split_exp(e):
    if not -256 <= e <= 252:
        raise ValueError(e)
    return (e+256)//2, (e+257)//2


def synthetic(name, blocks, c=-1):
    slots = sum((8192+x) << (16*i) for i,(x,_) in enumerate(blocks))
    return Sample(name, slots, pack_scales([split_exp(e) for _,e in blocks]), 0, c)


def s5_samples(binary):
    # Actual group-multiplier outputs, all-mode CSA/CPA and scale registers.
    graph = next(g for g in read_graph(binary/'shift_probe') if g['layout']=='group')
    tests, frames, answers = cases(binary,graph)
    tests = [t for t in tests if (t.desc >> 10 & 7)==3]
    if len(tests)!=96:
        raise AssertionError('expected block16 UE8M0')
    g = WindowGraph()
    out = final_cpa(g,make(g,graph['taps'],2,True,True))
    buffer_tree(g.cells,8)
    mask = (1 << (len(tests)+4))-1
    launch = drive(tests,g.src)
    for wire,(key,_) in g.src.items():
        if key == 'run':
            launch[wire] = mask  # flush disabled through S5 drain
    v = simulate(g.cells,launch,mask)
    for j,t in enumerate(tests):
        def read(wires):
            return sum((v[x] >> (j+4) & 1) << i for i,x in enumerate(wires) if x)
        if not read([out.valid]) or read(out.descriptor)!=t.desc or read(out.scales)!=t.scales:
            raise AssertionError(('S5 control',j,t.tag))
        slots = read(out.rows[0])
        negative = read(out.fp4_flags[::2])
        for i,(x,_,_,flags,_) in enumerate(t.blocks):
            if (slots >> (16*i) & 65535)!=8192+x or (negative >> i & 1)!=flags.all_neg_zero:
                raise AssertionError(('S5 block',j,i))
        yield Sample('S5', slots, read(out.scales), negative,
                     frames[t.tag//8][2][t.tag%8][4], answers[t.tag][0])


def raw_samples(binary):
    """Explicit E2M1 operands. The C++ fmodel sees only inputs, never the block sums."""
    rng = Random(20261225)
    requests, samples = [], []
    twice = [0,1,2,3,4,6,8,12]
    for j in range(4096):
        a,b = ([rng.randrange(16) for _ in range(64)] for side in range(2))
        sf = [(rng.randrange(255), rng.randrange(255)) for _ in range(4)]
        flags = j%4
        c = rng.getrandbits(32) if j%5 else -1
        if j<32:
            # Negative zero, explicit signed zeros, NaNs, infinities and a NaN scale on zero.
            a,b,flags = [8]*64,[2]*64,0
            c = [-1,0,SIGN,INF,SIGN|INF,NAN,1,SIGN|1][j%8]
            if j>=16:
                sf[j%4]=(255,0) if j<24 else (0,255)
        elif j<1056:
            # Two exact cancellations with a surviving signed term, all operands representable.
            h = rng.randint(-30,120)
            l = h-rng.randint(1,100)
            u = rng.randint(-255,l-1)
            sf = list(map(split_exp,[h,l,l,u]))
            a,b,flags = [0]*64,[1]*64,0
            a[::16] = [1,1,9,rng.choice([1,9])]
            c = rnd(-1,h)
        elif j<2080:
            # Exact FP32 midpoint, tail may be above or below, including subnormal promotion.
            a,b,flags = [0]*64,[1]*64,0
            a[::16] = [1,1,9,1 if j%2 else 9]
            sf = list(map(split_exp,[-150,-175,-175,-256]))
            c = (1<<23)-1 if j%4<2 else 0
        slots = neg = 0
        for i in range(4):
            val = 0
            all_negative_zero = True
            for k in range(16*i,16*i+16):
                sign = ((a[k]^b[k])>>3) ^ (flags&1) ^ (flags>>1)
                prod = twice[a[k]&7]*twice[b[k]&7]
                val += -prod if sign else prod
                all_negative_zero &= bool(sign) and not prod
            slots |= (8192+val) << (16*i)
            neg |= int(all_negative_zero)<<i
        samples.append(Sample('raw',slots,pack_scales(sf),neg,c))
        requests.append(' '.join(map(str,(ref.NV4,ref.E2M1,ref.E2M1,ref.F32,ref.UE8,4,flags,-1,c,
                                           *a,*b,*(x for x,y in sf),*(y for x,y in sf)))))
    results = subprocess.check_output([binary/'s4_reference','--vectors'],
                                      input='\n'.join(requests)+'\n',text=True).splitlines()
    if len(results)!=len(samples):
        raise AssertionError('missing fmodel answers')
    for t,line in zip(samples,results):
        t.golden = int(line.split()[0])
        yield t


def stress():
    rng = Random(20261226)
    for name in ('local','full','gaps','cancel_C','cross_pair','two_levels','midpoint','borrow'):
        for i in range(8192):
            x,y,z,w = [rng.randint(-2304,2304) for _ in range(4)]
            c = rng.getrandbits(32)
            if c & 0x7fffffff >= INF:
                c = 0
            exp = [rng.randint(-256,252) for _ in range(4)]
            blocks = list(zip((x,y,z,w),exp))
            if name=='local':
                blocks = [(v,rng.randint(-20,20)) for v in (x,y,z,w)]
            if name=='gaps':
                gap = (0,1,11,12,13,14,24,25,26,27,63,64,77,85,255,508)[i%16]
                h = rng.randint(gap-256,252)
                blocks = [(x,h),(y,h-gap),(z,-256),(w,252)]
            if name=='cancel_C':
                h = rng.randint(-30,114)
                c = rnd(-x,h)
                blocks = [(x,h),(y,h-100),(z,h-145),(w,h-183)]
            if name=='cross_pair':
                h = rng.randint(0,220)
                l = rng.randint(-160,h-80)
                blocks = [(x,h),(y,l),(-x,h),(-y,l)]
                c = rng.choice([1,0x3f800000,SIGN|1,rnd(1,-70)])
            if name=='two_levels':
                h = rng.randint(-30,114)
                c = rnd(-x,h)
                blocks = [(x,h),(y,h-60),(-y,h-60),(w,h-120)]
            if name=='midpoint':
                blocks = [(1,0),(1,-24),(1,-134),(-1,-135 if i%2 else -133)]
                rng.shuffle(blocks)
                c = 0
            if name=='borrow':
                h = rng.randint(-149,127)
                blocks = [(1,h),(-1,h-rng.randint(26,100)),(1,-253),(-1,-253)]
                c = -1
            yield synthetic(name,blocks,c)
    # From the independent review: adjacent FP32 encodings fix the RNE outcome
    # without an integer-grid oracle. Include every finite biased exponent.
    for field in range(255):
        half = max(1,field)-151
        for frac in (0,1,2,0x123456,0x3fffff,0x400000,0x7ffffd,0x7ffffe,0x7fffff):
            for sign in (1,-1):
                c = ((sign<0)<<31) | (field<<23) | frac
                for tweak in (-1,0,1):
                    for cancel in (252,half):
                        t = synthetic('adjacent',[(sign,half),(sign*tweak,-256),
                                                   (2304,cancel),(-2304,cancel)],c)
                        t.golden = c + int(tweak>0 or (not tweak and frac%2))
                        yield t
    for blocks in permutations(((1,100),(-1,100),(1,0),(-1,-100))):
        yield synthetic('permutation',blocks,rnd(-1,0))
    for blocks,c in [
        ([(-2304,-125),(1,-25),(0,0),(0,0)],0),
        ([(1,-100),(1,-50),(1,0),(2304,100)],0),
        ([(1,0),(-1,-100),(0,0),(0,0)],0),
        ([(2304,252)]*4,0x7f7fffff),([(-2304,252)]*4,0xff7fffff),
        ([(1,-256),(1,252),(-1,252),(1,252)],0),
        ([(1,-149),(-1,-150),(1,-256),(0,0)],0),
        ([(1,128),(-1,103),(0,0),(0,0)],0),
        ([(1792,0)]*4,rnd(1792,0)), ([(2304,0)]*4,0),([(1,-256)]*4,1)]:
        yield synthetic('boundary',blocks,c)


def decode(t):
    blocks=[]
    c = t.c if t.c>=0 else SIGN
    special = NAN if c&0x7fffffff>INF else c if c&0x7fffffff==INF else None
    for i in range(4):
        x = (t.slots >> (16*i) & 65535)-8192
        a,b = (t.scales >> (16*i+j) & 255 for j in (0,8))
        if 255 in (a,b):
            special=NAN
        blocks.append((x,a+b-256))
    return blocks,c,special


def exact_grid(terms):
    return sum(v << (e+256) for v,e in terms)


def early_pair(a,b):
    # A deliberately optimistic control: only the two local pairs lose magnitude.
    (x,h),(y,l) = sorted((a,b),key=lambda t:t[1],reverse=True)
    if not x:
        return y,l
    d = h-l
    return (x << 63)+(y << (63-d) if d<=63 else (y>0)-(y<0)),h-63


def layout(blocks, c, method):
    """Independent sequential gap deletion, no rank-prefix max from the C++ implementation."""
    z,ec = parts(c)
    terms = [(x,e,12) for x,e in blocks]
    if method in ('six','short'):
        terms.extend([((abs(z)&4095)*(-1 if z<0 else 1),ec,12),
                      ((abs(z)>>12)*(-1 if z<0 else 1),ec+12,12)])
    else:
        terms.append((z,ec,24))
    terms.sort(key=lambda t:t[1])
    base = origin = terms[0][1]
    cuts, levels = [], []
    word = budget = top = 0
    for i,(v,e,w) in enumerate(terms):
        if i:
            stop = top+(i-1).bit_length()+1 if method=='frontier' else budget
            deleted = max(0,e-base-stop)
            if deleted:
                cuts.append((stop,deleted))
                base+=deleted
        levels.append(base)
        shift=e-base
        word+=v << shift
        top=max(top,shift+w)
        budget+=w+int(method!='short')
    width = top+4 if method=='frontier' else budget
    if not -(1 << (width-1)) <= word < 1 << (width-1) or width>85:
        raise AssertionError((method,width,word))
    return word,origin,cuts,levels


def expand(word,origin,cuts):
    # Wide expansion exists only in the checker, never in the R78 candidate.
    mag=abs(word)
    for bit,length in reversed(cuts):
        low=mag & ((1 << bit)-1)
        repeat=(1 << length)-1 if (low >> (bit-1)) else 0
        mag=((mag >> bit) << (bit+length)) + (repeat << bit) + low
    return (-mag if word<0 else mag) << (origin+256)


def witness():
    # Guard before the next term, signed width at the top, inclusive leading
    # position, and sticky are independent obligations. All examples are finite.
    lines = ['omission,expected,broken']
    def report(name, target, bad):
        if target==bad:
            raise AssertionError(('missing negative control',name))
        lines.append(f'{name},0x{target:08x},0x{bad:08x}')
    blocks = [(-2304,-125),(1,-25),(0,0),(0,0)]
    bad = expand(*layout(blocks,0,'short')[:3])
    report('12_per_slot',rnd(exact_grid(blocks),-256),rnd(bad,-256))
    blocks = [(1,-100),(1,-50),(1,0),(2304,100)]
    q,base,cuts,_ = layout(blocks,0,'six')
    if q.bit_length()!=77:
        raise AssertionError('expected signed 78th bit')
    bad = expand(q-(1<<77),base,cuts)
    report('drop_top_sign',rnd(exact_grid(blocks),-256),rnd(bad,-256))
    blocks = [(1,0),(-1,-100),(0,0),(0,0)]
    q,base,cuts,_ = layout(blocks,0,'six')
    skipped = sum(d for b,d in cuts if b==q.bit_length())
    report('exclusive_lead',rnd(exact_grid(blocks),-256),rnd(exact_grid(blocks),-256-skipped))
    report('no_sticky',rnd((1<<256)+(1<<232)+1,-256),rnd((1<<24)+1,-24))
    return '\n'.join(lines)+'\n'


def evaluate(binary,samples):
    data=''.join(f'{t.slots} {t.scales} {t.negative} {t.c}\n' for t in samples)
    out=subprocess.check_output([binary/'mx4_rank'],input=data,text=True).splitlines()
    if len(out)!=len(samples):
        raise AssertionError('incomplete R78 result stream')
    rows={}
    for t,line in zip(samples,out):
        d,sign,lo,hi,*anchors=map(int,line.split())
        blocks,c,special=decode(t)
        row=rows.setdefault(t.name,[0]*12)
        row[0]+=1
        if special is not None:
            target=special
            row[1]+=1
        else:
            terms=blocks+[parts(c)]
            exact=exact_grid(terms)
            def rounded(x,e):
                if not x and t.negative==15 and c==SIGN:
                    return SIGN
                return rnd(x,e)
            target=rounded(exact,-256)
            # Five signed terms need three growth bits and one sign bit.
            window, exponent = align(terms,80)
            if not -(1<<84) <= window < 1<<84:
                raise AssertionError('85-bit signed window overflow')
            row[2]+=rounded(window,exponent)!=target
            x,e=early_pair(*blocks[:2])
            y,f=early_pair(*blocks[2:])
            # Pair quanta can be below 2^-256. Sum them and C on their exact finer grid.
            v,s=parts(c)
            unit=min(e,f,s)
            pair_sum=(x << (e-unit))+(y << (f-unit))+(v << (s-unit))
            row[3]+=rounded(pair_sum,unit)!=target
            for j,method in enumerate(('frontier','five','six'),4):
                q,origin,cuts,levels=layout(blocks,c,method)
                row[j]+=expand(q,origin,cuts)!=exact
            q_cpp=(lo+(hi<<64))*(-1 if sign else 1)
            if q_cpp!=q or anchors!=levels:
                raise AssertionError(('folded C vs explicit six',t,q_cpp,q,anchors,levels))
            row[7]+=bool(cuts)
            row[8]+=any(abs(q).bit_length()==b for b,g in cuts)
            row[9]=max(row[9],abs(q).bit_length())
            row[10]=max(row[10],sum(g for b,g in cuts))
        if d!=target or (t.golden is not None and d!=t.golden) or any(row[4:7]):
            raise AssertionError((t,d,target,anchors,row))
        row[11]+=int(t.name in ('S5','raw') and t.golden is not None)
    buf=io.StringIO()
    writer=csv.writer(buf,lineterminator='\n')
    writer.writerow('case,points,special,window85_diff,pair_diff,frontier85_sum_diff,rank77_sum_diff,split78_sum_diff,has_gap,lead_repeated,max_mag_bits,max_deleted,fmodel'.split(','))
    for name,values in rows.items():
        writer.writerow([name,*values])
    return buf.getvalue()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('binary_dir',type=Path)
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    samples=[*s5_samples(args.binary_dir),*raw_samples(args.binary_dir),*stress()]
    for filename,text in [('math.csv',evaluate(args.binary_dir,samples)),('witness.csv',witness())]:
        print(text,end='')
        path=DEST/filename
        if args.save:
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text(text)
        elif text!=path.read_text():
            raise AssertionError('MX4 math drift: '+filename)


if __name__=='__main__':
    main()
