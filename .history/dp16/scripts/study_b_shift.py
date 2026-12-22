"""Map the cmodel S1 graph directly to ASAP7 RVT cells, without synthesis or RTL."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import random
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LIBS = {
    "INVBUF_RVT_TT_nldm_220122": "3803bb90380bc39445db17d2f60a2c53bd4baf63ddffbc742ab7ae651dc649e0",
    "SEQ_RVT_TT_nldm_220123": "e2895b3b0b32e4d0aa10e04c465b6297eec5a8eb3615058edc8595faeb094138",
    "SIMPLE_RVT_TT_nldm_211120": "78c5e55ec239efe080458532f9f55dff5457c3ce4144d8c9f2bac1a484b634c4",
    "AO_RVT_TT_nldm_211120": "d8ec2c98f0709817cf9bf08ac6bd3363ba086789bdbeb9d1036b3e5b2ea56041",
}
FF = "DFFHQx4"
DRIVERS = {"Y", "SN", "CON", "Q"}
PERIOD = 1000 / 1.5


def load_lib(work):
    area, cap, limit, names = {}, {}, {}, []
    for stem, digest in LIBS.items():
        name = f"asap7sc7p5t_{stem}.lib"
        archive = work / "lib" / (name + ".7z")
        if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected library {archive}")
        subprocess.run(["cmake", "-E", "tar", "xf", archive.name], cwd=archive.parent, check=True)
        names.append(f"read_liberty lib/{name}")
        for cell in (archive.parent / name).read_text().split("  cell (")[1:]:
            kind = cell.split("_")[0]
            if kind not in (FF, "BUFx3", "INVx1", "FAx1", "HAxp5", "AND2x2", "AO22x1",
                            "OR2x2", "XOR2x1", "AO21x1", "OR3x1", "OR4x1", "OR5x1",
                            "AND3x1", "AND4x1", "AND5x1"):
                continue
            area[kind] = float(re.search(r"\barea\s*:\s*([\d.]+)", cell)[1])
            for part in cell.split("    pin (")[1:]:
                pin = part.split(")")[0]
                what = "max_capacitance" if pin in DRIVERS else "capacitance"
                val = re.search(rf"\b{what}\s*:\s*([\d.]+)", part)
                if val:
                    (limit if pin in DRIVERS else cap)[kind, pin] = float(val[1])
    return area, cap, limit, names


def read_graph(probe):
    graphs = {}
    for line in subprocess.check_output([probe, "--dump"], text=True).splitlines():
        op, *args = line.split()
        if op == "layout":
            name, mux, mask, depth = args
            graph = graphs[name] = dict(layout=name, col_mux=mux, col_mask=mask, depth=depth,
                                        nodes=[], taps={})
        elif op == "out":
            graph["out"] = args
        elif op == "mode":
            graph["taps"][int(args[0])] = [tuple(map(int, t.split(","))) for t in args[1:]]
        else:
            graph["nodes"].append((int(op), *args))
    return graphs.values()


def map_cells(g, fanout):
    cells = []

    def add(kind, instance=None, **pins):
        cells.append((kind, instance or f"g{len(cells)}", pins))

    def inv(x, y):
        add("INVx1", A=x, Y=y)

    controls = sorted({int(n[-1]) for n in g["nodes"] if n[0] == 1})
    for i in range(1, 33):
        add(FF, f"src{i}", D=f"d{i}", CLK="clk", Q=f"w{i}")
    for i in controls:
        add(FF, f"ctrl{i}", D=f"s{i}", CLK="clk", Q=f"c{i}")
        inv(f"c{i}", f"n{i}")

    for idx, (op, x, y, z, flag) in enumerate(g["nodes"], 33):
        a, b, ci, out = f"w{x}", f"w{y}", f"w{z}", f"w{idx}"
        if op == 0:
            add("AND2x2", A=a, B=b, Y=out)
        elif op == 1:
            if x == "0" or y == "0":
                data, enable = (b, f"n{flag}") if x == "0" else (a, f"c{flag}")
                add("AND2x2", A=data, B=enable, Y=out)
            else:
                add("AO22x1", A1=a, A2=f"c{flag}", B1=b, B2=f"n{flag}", Y=out)
        elif op == 2:
            assert g["nodes"][idx-32] == (3, x, y, z, flag)
            pins = dict(A=a, B=b, SN=f"sn{idx}", CON=f"cn{idx}")
            if z != "0":
                pins["CI"] = ci
            add("FAx1" if z != "0" else "HAxp5", **pins)
            inv(pins["SN"], out)
            inv(pins["CON"], f"w{idx+1}")
        else:
            assert op == 3
    for i, src in enumerate(g["out"]):
        add(FF, f"dst{i}", D=f"w{src}", CLK="clk", Q=f"q{i}")

    # Insert one local buffer per group of sinks on high-fanout nets.
    sinks = defaultdict(list)
    for _, _, pins in cells:
        for pin, net in pins.items():
            if pin not in DRIVERS and net != "clk":
                sinks[net].append((pins, pin))
    for net, users in sinks.items():
        if len(users) <= fanout:
            continue
        for j in range(0, len(users), fanout):
            tap = f"tap{len(cells)}"
            add("BUFx3", A=net, Y=tap)
            for pins, pin in users[j:j+fanout]:
                pins[pin] = tap
    return cells, controls


def validate(cells, g, controls):
    # Independent packed integer reference after mapping, including inverted adder outputs.
    rng = random.Random(107)
    count = 2048
    mask = (1 << count)-1
    for mode, taps in g["taps"].items():
        widths, lanes = (11, 8, 4, 2), (1, 2, 2, 4)
        w = widths[mode]
        v = {f"w{i}": rng.getrandbits(count) for i in range(1, 33)}
        v.update({f"c{i}": mask if i & (1 << mode) else 0 for i in controls})
        logic = [cell for cell in cells if cell[0] != FF]
        while logic:
            pending = []
            for kind, inst, p in logic:
                if any(net not in v for pin, net in p.items() if pin not in DRIVERS):
                    pending.append((kind, inst, p))
                    continue
                if kind == "AO22x1":
                    v[p["Y"]] = (v[p["A1"]] & v[p["A2"]]) | (v[p["B1"]] & v[p["B2"]])
                    continue
                a = v[p["A"]]
                if kind == "INVx1":
                    v[p["Y"]] = mask ^ a
                elif kind == "BUFx3":
                    v[p["Y"]] = a
                elif kind == "AND2x2":
                    v[p["Y"]] = a & v[p["B"]]
                else:
                    b = v[p["B"]]
                    c = v[p["CI"]] if "CI" in p else 0
                    v[p["SN"]] = mask ^ a ^ b ^ c
                    v[p["CON"]] = mask ^ ((a & b) | (b & c) | (a & c))
            if len(pending) == len(logic):
                raise ValueError("unresolved combinational nets")
            logic = pending
        outs = [v[p["D"]] for _, inst, p in cells if inst.startswith("dst")]
        for k in range(count):
            def operand(base, lane):
                return sum(((v[f"w{base+lane*w+j}"] >> k) & 1) << j for j in range(w))
            got = [0]*lanes[mode]
            for bit, (lane, pos) in zip(outs, taps):
                got[lane] += ((bit >> k) & 1) << pos
            for lane, number in enumerate(got):
                if number != operand(1, lane)*operand(17, lane):
                    raise ValueError((g["layout"], mode, k, lane, number))


def netlist(cells, filename):
    inputs, outputs, nets, lines = {"clk"}, set(), set(), []
    for kind, inst, pins in cells:
        if inst.startswith(("src", "ctrl")):
            inputs.add(pins["D"])
        if inst.startswith(("dst", "sink")):
            outputs.add(pins["Q"])
        nets.update(pins.values())
        pinspec = ", ".join(f".{k}({v})" for k, v in pins.items())
        lines.append(f"{kind}_ASAP7_75t_R {inst} ({pinspec});")
    def names(nameset):
        return ", ".join(sorted(nameset))
    filename.write_text(f"module position({names(inputs|outputs)});\ninput {names(inputs)};\n"
                        f"output {names(outputs)};\nwire {names(nets-inputs-outputs)};\n"
                        + "\n".join(lines) + "\nendmodule\n")


def measure(g, lib, work, fanout):
    area, cap, limit, tcl = lib
    name = g["layout"]
    cells, ctrl = map_cells(g, fanout)
    validate(cells, g, ctrl)
    netlist(cells, work / f"{name}.v")
    counts = Counter(k for k, _, _ in cells)
    loads = Counter()
    for kind, inst, pins in cells:
        for pin, wire in pins.items():
            if pin not in DRIVERS and wire != "clk":
                loads[wire] += cap[kind, pin]
    ratio = max(loads[wire]/limit[kind, pin] for kind, _, pins in cells
                for pin, wire in pins.items() if pin in DRIVERS)
    if ratio > 1:
        raise ValueError(f"max cap ratio {ratio}")

    commands = tcl + [f"read_verilog {name}.v", "link_design position",
                      f"create_clock -period {PERIOD} clk", "set_clock_transition 10 [get_clocks clk]",
                      "report_check_types -max_transition -all_violators"]
    for tag, src in [("data","src*"),("ctrl","ctrl*")]:
        commands += [f"puts BEGIN_{tag}", f"report_checks -from [get_cells {src}] -to [get_cells dst*] -digits 4"]
    for mode, tag in enumerate(("wide", "bytes", "nibbles", "pairs")):
        commands.append(f"puts BEGIN_{tag}")
        for key in ctrl:
            commands.append(f"set_case_analysis {int(bool(key & (1 << mode)))} [get_pins ctrl{key}/Q]")
        last = len(g["taps"][mode])
        pins = " ".join(f"dst{i}" for i in range(last))
        commands.append(f"report_checks -from [get_cells src*] -to [get_cells {{{pins}}}] -digits 4")
    (work / f"{name}.tcl").write_text("\n".join(commands)+"\n")
    p = subprocess.run(["sta","-no_init","-exit",name+".tcl"],cwd=work,text=True,
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
    (work / f"{name}.log").write_text(p.stdout)
    if "Error:" in p.stdout or "Warning:" in p.stdout or "VIOLATED" in p.stdout.split("BEGIN_")[0]:
        raise ValueError(f"Check STA log {name}")
    result = {k:g[k] for k in ("layout","col_mux","col_mask","depth")}
    result.update(fa=counts["FAx1"],ha=counts["HAxp5"],buf=counts["BUFx3"],
                  s1_bits=len(g["out"]),ctrl_bits=len(ctrl),max_cap_ratio=round(ratio,4))
    comb = sum(area[k]*n for k,n in counts.items() if k != FF)
    result.update(comb_um2=round(comb,5),with_ff_um2=round(comb+counts[FF]*area[FF],5))
    for section in p.stdout.split("BEGIN_")[1:]:
        tag = section.splitlines()[0]
        slack = float(re.search(r"(-?[0-9.]+)\s+slack",section)[1])
        result[tag+"_ps"] = round(PERIOD-slack,3)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("probe",type=Path)
    parser.add_argument("work",type=Path)
    parser.add_argument("--fanout",type=int,default=8)
    args=parser.parse_args()
    lib=load_lib(args.work)
    results=[measure(g,lib,args.work,args.fanout) for g in read_graph(args.probe)]
    with (args.work/"shift.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(results[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__=="__main__":
    main()
