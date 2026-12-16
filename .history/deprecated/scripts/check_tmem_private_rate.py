"""用固定的第三方注入量隔离吞吐收益。使用与主扫描相同的 Ninja 编译和链接选项。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

from common.experiment import ROOT, fingerprint, sha, write_csv


def build_probe(build, scratch):
    # Only the synthetic peer demand differs. Keep the measured model and binary intact.
    driver = ROOT / "model/cmodel/examples/tmem_private_study.cpp"
    text = driver.read_text()
    expr = 'peer == "load" ? 32 : 0'
    if text.count(expr) != 1:
        raise ValueError("unexpected study driver")
    source = scratch / "probe.cpp"
    source.write_text('#include <cstdlib>\n' + text.replace(expr, 'std::stoul(std::getenv("TC_RATE"))'))
    lines = subprocess.check_output(["ninja", "-t", "commands", "tmem_private_study"],
                                    text=True, cwd=build).splitlines()
    compile_line, = (shlex.split(line) for line in lines if line.endswith(str(driver)))
    flags = compile_line[:compile_line.index("-MD")]
    obj = scratch / "probe.o"
    subprocess.run([*flags, "-I", driver.parent, "-c", source, "-o", obj], cwd=build, check=True)
    exe = scratch / "probe"
    link = shlex.split(lines[-1])
    libs = link[link.index("-o") + 2:link.index("&&", 2)]
    subprocess.run([flags[0], obj, "-o", exe, *libs], cwd=build, check=True)
    return exe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/tmem_private")
    parser.add_argument("--jobs", type=int, default=8)
    opts = parser.parse_args()
    main_info = opts.out / "provenance.json"
    base = json.loads(main_info.read_text())
    if (base["sources"] != fingerprint(ROOT / "scripts/study_tmem_private.py",
                                       ROOT / "scripts/common/experiment.py")
            or base["executable"] != sha(opts.build / "model/cmodel/tmem_private_study")):
        raise RuntimeError("rerun main experiment")
    with tempfile.TemporaryDirectory() as tmp:
        exe = build_probe(opts.build, Path(tmp))

        def measure(args):
            mode, port, kib, rate = args
            command = [exe, mode, port, str(kib), "256", "4", "1", "8", "single", "load"]
            p = subprocess.run(command, capture_output=True, text=True, timeout=600, check=True,
                               env={**os.environ, "TC_RATE": str(rate)})
            row, = csv.DictReader(io.StringIO(p.stdout))
            cycles = int(row["cycles"])
            row["issue_gflops"] = round(int(row["products"]) * 3 / cycles, 4)
            row["retire_gflops"] = round(int(row["retired"]) * 48 * 128 * 256 / cycles, 4)
            for key in ("peer_reads", "peer_writes"):
                if int(row[key]) != rate * cycles:
                    raise ValueError(("peer demand not met", key, rate, row))
                row[key + "_Bpc"] = round(int(row[key]) * 4 / cycles, 4)
            row["demand_words_per_dir"] = rate
            return row

        args = [(mode, port, kib, rate)
                for port, rate in (("1rw", 4), ("1r1w", 4), ("1r1w", 16))
                for mode, kib in (("base", 0), ("prefetch", 0), ("segment", 0),
                                  ("forward", 32), ("resident", 128), ("resident", 256))]
        with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
            rows = list(pool.map(measure, args))
        table = opts.out / "fixed_rate.csv"
        write_csv(table, rows)
        meta = {"script": sha(Path(__file__)), "provenance.json": sha(main_info),
                "probe": sha(exe), table.name: sha(table), "rows": len(rows)}
        (opts.out / "fixed_rate.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(meta)


if __name__ == "__main__":
    main()
