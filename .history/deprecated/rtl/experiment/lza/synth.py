"""Map and measure S3 through the rounded root at matched register cuts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

rtl = Path(__file__).with_name('tail.sv').resolve()
lib = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
sha = hashlib.sha256(lib.read_bytes()).hexdigest()
assert sha == '2efd0b32eb580e4e60e72fc0575bb3bc69aac907c91d908442e4ae6d7fe55895'
ff = lib.read_text().split('cell (DFF_X1)', 1)[1].split('pin (CK)', 1)[1]
ck_ff = float(re.search(r'\bcapacitance\s*:\s*([\d.]+)', ff)[1])
cases = ('base', 'A', 'C', 'old7', 'old6', 'direct_no_lza')
runs = [(name, i, 'flat') for i, name in enumerate(cases)]
runs += [(name, cases.index(name), pgk) for name in ('A', 'C') for pgk in ('shared', 'duplicate')]


def map_cells(work, top, kind, pgk):
    work.mkdir(exist_ok=True, parents=True)
    define = '-DBOUNDARY' if pgk != 'flat' else ''
    dup = '' if top == 'dot_array' else f'-set DUP {int(pgk == "duplicate")}'
    (work / 'abc.constr').write_text('set_driving_cell BUF_X1\nset_load 4.0\n')
    ys = f"""read_verilog -sv {define} "{rtl}" "{rtl.with_name('array.sv')}"
chparam -set KIND {kind} {dup} {top}
hierarchy -top {top}
synth -flatten -noabc -top {top}
check -assert
dfflibmap -liberty "{lib}"
abc -liberty "{lib}" -constr abc.constr -D 667
clean
rename -enumerate -pattern cell_%
stat -liberty "{lib}"
write_json cells.json
clean -purge
setundef -zero
write_verilog -simple-lhs -noattr -noexpr -nohex -nodec mapped.v
"""
    (work / 'map.ys').write_text(ys)
    with (work / 'map.log').open('w') as log:
        subprocess.run(['yosys', '-s', 'map.ys'], stdout=log, stderr=subprocess.STDOUT,
                       cwd=work, check=True)
    modules = json.loads((work / 'cells.json').read_text())['modules']
    area = float(re.findall(r"Chip area for (?:top )?module .*?:\s*([\d.]+)",
                            (work / 'map.log').read_text())[-1])
    return modules, area


def flops(module):
    cells = module['cells']
    assert all(c['type'] == 'DFF_X1' for c in cells.values() if 'DFF' in c['type'])
    return {c['connections']['Q'][0]: key for key, c in cells.items() if c['type'] == 'DFF_X1'}


def timing(work, targets):
    tcl = f"""read_liberty {{{lib}}}
read_verilog mapped.v
link_design dot_tail
create_clock -name core -period 0.666666667 [get_ports clk]
set_clock_transition 0.050 [get_clocks core]
set_clock_uncertainty -setup 0.050 [get_clocks core]
"""
    for name, names in targets.items():
        if names:
            pins = ' '.join(n+'/D' for n in sorted(names))
            tcl += f'puts "BOUNDARY {name}"\n'
            tcl += f'report_checks -from [all_registers -clock_pins] -to [get_pins {{{pins}}}] '
            tcl += '-path_delay max -fields {slew capacitance} -digits 6 -no_line_splits\n'
    (work / 'sta.tcl').write_text(tcl+'exit\n')
    logs = subprocess.run(['sta', '-no_init', '-exit', 'sta.tcl'], cwd=work, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, check=True).stdout
    (work / 'sta.log').write_text(logs)
    assert 'Error:' not in logs and 'Warning:' not in logs, logs[:600]
    result = {}
    for part in logs.split('BOUNDARY ')[1:]:
        name = part.splitlines()[0]
        result[name] = round(float(re.search(r'([-\d.]+)\s+slack \(', part)[1])*1000, 3)
    assert len(result) == sum(bool(v) for v in targets.values())
    return result


def run(args):
    name, kind, pgk = args
    work = out / (name+'-'+pgk)
    modules, area = map_cells(work, 'dot_tail', kind, pgk)
    dut = modules['dot_tail']
    q = flops(dut)

    def registers(*nets):
        return {q[b] for n in nets for b in dut['netnames'].get(n, {}).get('bits', []) if b in q}

    launch = registers('rows', 'f3')
    assert len(launch) == 514
    targets = {'s4': registers('x', 'y', 'f4') - launch,
               'cpa': registers('total', 'f') - launch - registers('x', 'y', 'f4'),
               'predict': registers('anticipate.prediction'),
               'norm': registers('r'), 'root': registers('root')}
    assert set(q.values()) == launch.union(*targets.values())
    assert len(launch)+sum(map(len, targets.values())) == len(q)
    count = len(q)-len(launch)
    pgk_cells = [c for c in dut['cells'].values() if c['type'] == 'pgk85']
    assert len(pgk_cells) == {'flat': 0, 'shared': 1, 'duplicate': 2}[pgk]
    consumers = Counter(b for c in dut['cells'].values() for pin, bits in c['connections'].items()
                        if c['type'] != 'pgk85' for b in bits if isinstance(b, int))
    pgk_fanout = max((consumers[b] for c in pgk_cells for pin in ('p','g','k')
                      for b in c['connections'][pin]), default='')
    slacks = timing(work, targets)
    rec = dict(mode=name, pgk=pgk, s3_ff=len(launch), tail_ff=count, tail_ff_x8=count*8,
               saved_ff_x8=(335-count)*8, dff_ck_fF_x8=round(ck_ff*8*count, 3),
               pgk_instances=len(pgk_cells), pgk_fanout=pgk_fanout,
               area_with_s3_um2=area, slack_ps=min(slacks.values()))
    for key, group in targets.items():
        rec[key+'_ff'] = len(group)
        rec[key+'_ps'] = slacks.get(key, '')
    if pgk == 'flat':
        mods, area8 = map_cells(out / (name+'-array'), 'dot_array', kind, pgk)
        top = mods['dot_array']
        tails = [mods[c['type']] for c in top['cells'].values() if c['type'] in mods]
        assert len(tails) == 8 and all(len(flops(t)) == len(q) for t in tails)
        ctrl = len(flops(top))-14
        assert ctrl == 14 * (4,3,2,3,2,2)[kind]
        rec.update(control_x8=ctrl, with_control_x8=count*8+ctrl, area_with_s3_x8_um2=area8)
    return rec


with ThreadPoolExecutor(5) as pool:
    result = list(pool.map(run, runs))
with (out/'synth.csv').open('w') as f:
    w = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(result)
print((out/'synth.csv').read_text())
