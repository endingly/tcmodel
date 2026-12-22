"""Same signed block sums and C for three bounded alignments. No host floating point."""
import argparse
import csv
import io
from pathlib import Path
import random

BASE = Path(__file__).resolve().parents[1]


def rnd(x, e):
    """RNE to an FP32 word from the exact signed integer x times 2^e."""
    if not x:
        return 0
    sign, x = int(x < 0) << 31, abs(x)
    bit = max(-126, x.bit_length()-1+e)
    shift = bit-e-23
    if shift > 0:
        q, r = divmod(x, 1 << shift)
        x = q + (r*2 > 1 << shift or (r*2 == 1 << shift and q % 2))
    else:
        x <<= -shift
    return sign | min(0x7f800000, ((bit+126) << 23)+x)


def parts(c):
    exp = c >> 23 & 255
    sig = (c & 0x7fffff) + ((exp != 0) << 23)
    return (-sig if c >> 31 else sig), max(1, exp)-150


def exact(*terms):
    base = min(e for x, e in terms)
    return rnd(sum(x << (e-base) for x, e in terms), base)


def jam(x, right):
    if right <= 0:
        return x << -right
    mag = abs(x)
    return (-1 if x < 0 else 1)*((mag >> right) | bool(mag & ((1 << right)-1)))


def align(terms, column):
    top = max((abs(x).bit_length()-1+e for x,e in terms if x), default=0)
    e = top-column
    return sum(jam(x,e-s) for x,s in terms), e


def fixed(x,h,y,l,c,rescue):
    # Two integer blocks into 77 magnitude bits and the existing 87-column aligner.
    if h < l:
        h,l,x,y = l,h,y,x
    z,ec = parts(c)
    gap = h-l
    if not x:
        x,h,y,gap = y,l,0,0
    elif rescue and gap>63 and y and x*(1 << (h+256)) == -z*(1 << (ec+256)):
        x,h,y,gap,z = y,l,0,0,0
    tail = y << (63-gap) if gap<=63 else (y>0)-(y<0)
    q = (x << 63)+tail
    anchor = max(-126, h+13 if q else -126, ec+23 if z else -126)
    return rnd(jam(q,anchor-h-23)+jam(z,anchor-ec-86),anchor-86)


def records(rng):
    for name in ('local','full','gap','cancel_c','cancel_pair','tie'):
        for i in range(8192):
            x,y = [rng.randint(-4608,4608) for _ in range(2)]
            c = rng.getrandbits(32)
            if c & 0x7f800000 == 0x7f800000:
                c = 0
            h,l = [rng.randint(-256,252) for _ in range(2)]
            if name == 'local':
                h,l = [rng.randint(-20,20) for _ in range(2)]
            if name == 'gap':
                gap = (0,1,12,13,14,47,62,63,64,65,66,75,85,149,255,508)[i%16]
                h = rng.randint(gap-256,252)
                l = h-gap
                if i%7==0:
                    x = 0
            if name == 'cancel_c':
                h = rng.randint(-149,115)
                l = rng.randint(-256,h-64)
                c = rnd(-x,h)
            if name == 'cancel_pair':
                h = l = rng.randint(-30,252)
                y = -x
            if name == 'tie':
                # One plus half an ulp and a tiny signed perturbation.
                x,h,l,c = 1,0,rng.randint(-256,-64),103 << 23
            yield name,x,h,y,l,c


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    args = p.parse_args()
    rows = {}
    for name,x,h,y,l,c in records(random.Random(20261223)):
        a,b,d = (x,h),(y,l),parts(c)
        ref = exact(a,b,d)
        norm = exact(align([a,b],82),d)
        triple = rnd(*align([a,b,d],81))
        fixed0 = fixed(x,h,y,l,c,False)
        fixed1 = fixed(x,h,y,l,c,True)
        row = rows.setdefault(name,[0]*5)
        row[0] += 1
        for i,r in enumerate((norm,fixed0,triple,fixed1),1):
            row[i] += r != ref
        if fixed1 != ref:
            raise AssertionError((name,x,h,y,l,hex(c),hex(ref),hex(fixed1)))
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator='\n')
    writer.writerow(['case','count','normalize','fixed','triple','fixed_rescue'])
    for k,v in rows.items():
        writer.writerow([k,*v])
    print(buf.getvalue(),end='')
    path = BASE/'docs/experiments/mx64/merge.csv'
    if args.save:
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_text(buf.getvalue())
    elif path.read_text()!=buf.getvalue():
        raise AssertionError('merge drift')


if __name__=='__main__':
    main()
