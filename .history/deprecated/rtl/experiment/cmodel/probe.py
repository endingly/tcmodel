"""Expose both r13 rows, in the order used by the 84 XOR leaves of robust_3."""

import argparse
import csv
import hashlib
import re
import subprocess
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("liberty", type=Path)
p.add_argument("run", type=Path)
args = p.parse_args()
lib = args.liberty.resolve()
root = args.run.resolve()
lane = Path(__file__).resolve().parents[1] / "reference/simpled72_0.v"
with (root / "summary.csv").open() as f:
    hashes = {r["case"]: r["sha256"] for r in csv.DictReader(f)}
for layout in ("h31_l32", "h15_l24"):
    work = root / layout
    top = (work / "dp8.v").read_bytes()
    assert hashlib.sha256(top).hexdigest() == hashes[layout]
    code = top.decode()
    bits = re.findall(r"XOR2_X1 g14_\d+ \(\.A\(([^)]+)\), \.B\(([^)]+)\)", code)
    assert len(bits) == 84
    code = code.replace("output [83:0] y);", "output [83:0] y, output [83:0] ss,cc);")
    taps = [
        f"assign {name} = {{{','.join(row[::-1])}}};" for name, row in zip(("ss", "cc"), zip(*bits))
    ]
    (work / "probe.v").write_text(code.replace("endmodule", "\n".join(taps + ["endmodule"])))
    (
        work / "probe.ys"
    ).write_text(f'''read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch "{lib}"
read_verilog "{lane}" probe.v
hierarchy -check -top dp8
proc
flatten
opt_clean
splitnets
opt_clean
check -assert
write_verilog -noattr pair.v
''')
    subprocess.run(["yosys", "-q", "-s", "probe.ys"], cwd=work, check=True)
