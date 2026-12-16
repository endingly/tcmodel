"""在原测量条件下复核每条流水 9 个上下文、共享 3 个块缓冲的候选。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_tcgen05_coop import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "out/fp16_root9/build")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/experiments/tcgen05_coop")
    parser.add_argument("--jobs", type=int, default=8)
    opts = parser.parse_args()
    exe = opts.build / "model/cmodel/tcgen05_coop_study"
    base = json.loads((opts.out / "provenance.json").read_text())
    sweep = opts.out / "sweep.csv"

    def verify():
        if (sha(exe) != base["executable"] or sha(sweep) != base[sweep.name]
                or fingerprint(ROOT / "scripts/study_tcgen05_coop.py",
                               ROOT / "scripts/common/experiment.py") != base["sources"]):
            raise RuntimeError("rerun study_tcgen05_coop.py with the current build")

    verify()
    with sweep.open() as f:
        samples = [r for r in csv.DictReader(f)
                   if (r["topology"], r["feed"], r["contexts"], r["stages"],
                       r["smem_kib"], r["count"]) == ("eight", "reuse", "12", "4", "256", "8")
                   and (r["m"], r["n"]) in (("64", "8"), ("64", "256"), ("128", "128"),
                                             ("128", "136"), ("128", "256"))]

    def compare(row):
        args = {**row, "contexts": "9", "stages": "3"}
        result = run(exe, tuple(args[k] for k in base["command_columns"]))
        result["base_issue"] = row["issue_gflops"]
        result["delta_issue"] = round(result["issue_gflops"] - float(row["issue_gflops"]), 4)
        return result

    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:
        rows = list(pool.map(compare, samples))
    verify()
    table = opts.out / "candidate.csv"
    write_csv(table, rows)
    info = {"script": sha(Path(__file__)), "provenance.json": sha(opts.out / "provenance.json"),
            table.name: sha(table), "rows": len(rows)}
    (opts.out / "candidate.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
