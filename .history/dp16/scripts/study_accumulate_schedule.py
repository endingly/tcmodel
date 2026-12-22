"""Retirement and credit sensitivity using temporary copies of the FP16 SM simulator."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import io
from itertools import product
from pathlib import Path
import shutil
import subprocess
import tempfile

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]

# Preserve the validated FP16 arithmetic. Move only the externally visible D edge.
PIPE = """
  struct Pipe {
    static constexpr unsigned latency = Fp16Timing::latency;
    ArrayData<BaselineTail> original;
    std::array<Line, latency - 10> extra{};
    void tick(const Vector* a, const Vector* b, const ArrayControl<latency>& ctl, const Line* c, Line* d) {
      std::array<std::optional<unsigned>,10> empty{};
      ArrayControl<10> old(empty, 0);
      std::copy_n(ctl.enable.begin(),10,old.enable.begin());
      old.read_c=ctl.read_c;
      old.add_c=ctl.add_c;
      check(ctl.enable.back()==bool(d), "D mismatch");
      if(d) *d=extra.back();
      for(std::size_t i=extra.size()-1;i>0;--i) extra[i]=extra[i-1];
      original.tick(a,b,old,c,ctl.enable[9]?&extra[0]:nullptr);
    }
  };
"""


def replace(path, before, after):
    text = path.read_text()
    if text.count(before) != 1:
        raise ValueError((path, before))
    path.write_text(text.replace(before, after))


def build(root, n, args):
    source = root/f'src{n}'
    source.mkdir()
    for name in ('cmake','model'):
        shutil.copytree(ROOT/name, source/name)
    shutil.copy(ROOT/'CMakeLists.txt', source)
    cm = source/'model/cmodel'
    tc = cm/'include/tensor_core'
    if n != 10:
        replace(tc/'fp16_timing.hpp','latency = 10;', f'latency = {n};')
        replace(tc/'fp16_timing.hpp','result_age = 11;', f'result_age = {n+1};')
        replace(tc/'fp16_timing.hpp','fire_age + latency - 3 == read_age','fire_age + 7 == read_age')
        replace(cm/'src/tensor_core/fp16_partition.hpp',
                '  using Pipe = ArrayData<std::conditional_t<Fp16Timing::latency == 10, BaselineTail, JointTail>>;',
                PIPE)
        for idx in (3,4):
            replace(cm/'src/resident_fp16.hpp', f'ids[N - {idx}] && *ids[N - {idx}]',
                    f'ids[std::min(N,10U) - {idx}] && *ids[std::min(N,10U) - {idx}]')
    # Confirm the returned C batch identity is already known at F+5. The
    # production partition also checks every word at F+7 against its F+5 arrival.
    replace(cm/'src/sm/tc_sm_datapath.cpp','    if (a.load)\n',
            '''    if(a.c_return) check(a.stages[4]==a.c_return,"early C batch");
    if(a.c_read) check(a.stages[6]==a.c_read,"root C batch");
    if (a.load)
''')
    builddir = root/f'build{n}'
    subprocess.run(['cmake','-S',source,'-B',builddir,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
                    '-DTCMODEL_SOFTFLOAT_TESTS=OFF','-DBUILD_TESTING=OFF',
                    f'-DCMAKE_PREFIX_PATH={args.prefix}'],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(['cmake','--build',builddir,'--target','tc_stream_study','-j',str(args.jobs)],
                   check=True)
    return builddir/'model/cmodel/examples/tc_frontend/tc_stream_study'


def sweep(root, n, args):
    binary = build(root, n, args)
    scenarios = list(product((64,128), (8,64,128,192,256), (1,8),
                             (('continuous',0),('overwrite',0),('hold',400),
                              ('late',170),('burst',720),('write',0))))
    data = ''.join(f'{m} {cols} {steps} {mode} {delay}\n'
                   for m,cols,steps,(mode,delay) in scenarios)
    log = subprocess.check_output([binary,'4'],input=data,text=True)
    rows = list(csv.DictReader(log.splitlines()))
    result = []
    i = 0
    for m,cols,steps,(mode,delay) in scenarios:
        parts = rows[i:i+steps]
        i += steps
        if int(parts[-1]['step']) != steps-1:
            raise AssertionError('missing D')
        first, last = parts[0], parts[-1]
        result.append([n,n+3,m,cols,steps,mode,delay,first['first'],last['last'],last['ack'],
                       last['response'],last['gaps']])
    if len(rows)!=i:
        raise AssertionError('trace length')
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prefix', required=True)
    p.add_argument('--save',action='store_true')
    p.add_argument('--jobs',type=int,default=4)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix='tc_d_tail_') as tmp, ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(lambda n:sweep(Path(tmp),n,args),(10,12,13)))
    buf = io.StringIO()
    w = csv.writer(buf,lineterminator='\n')
    w.writerow('latency,d_depth,m,n,steps,mode,delay,first,last,ack,response,gaps'.split(','))
    for group in rows:
        w.writerows(group)
    path = BASE/'docs/experiments/accumulate/schedule.csv'
    if args.save:
        path.write_text(buf.getvalue())
    elif path.read_text()!=buf.getvalue():
        raise AssertionError('schedule drift')
    print('3 timing variants x 120 streams passed')


if __name__ == '__main__':
    main()
