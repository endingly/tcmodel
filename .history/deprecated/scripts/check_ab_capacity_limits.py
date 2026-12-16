"""Replay cases outside the 12-line request and asymmetric 3/2 response credit bounds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_capacity import CONFIGS, run
from summarize_ab_capacity import OUT, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT/"out/fp16_root9/build")
    parser.add_argument("--jobs", type=int, default=18)
    args = parser.parse_args()
    exe = args.build / "model/cmodel/tcgen05_chain_head_study"
    files = (Path(__file__).resolve(), ROOT/"scripts/study_ab_capacity.py",
             ROOT/"scripts/summarize_ab_capacity.py", ROOT/"scripts/common/experiment.py",
             OUT/"sweep.csv")
    source, binary = fingerprint(*files), sha(exe)
    previous = json.loads((OUT/"metadata.json").read_text())
    if previous["executable"] != binary or previous["sweep"] != sha(OUT/"sweep.csv"):
        raise ValueError("mismatched reference")
    rows = read(OUT/"sweep.csv")
    refs = [r for r in rows if r["config"] == "base" and (r["group"], r["name"]) != ("head", "m64")]
    jobs = []
    for r in refs:
        if max(r["a_request_credit"], r["b_request_credit"]) > 12:
            jobs.append((r, "q12"))
        if max(r["a_credit"], r["b_credit"]) > 2 or r["name"] == "wide":
            jobs.append((r, "a3b2"))

    def probe(job):
        r, mode = job
        ref = {k: str(v) for k, v in r.items()}
        result = run(exe, ref, mode)
        result["same_trace"] = int(result["trace_sha256"] == r["trace_sha256"])
        result["delta_cycles"] = result["cycles"] - r["cycles"]
        if mode == "a3b2" and r["a_credit"] <= 3 and r["b_credit"] <= 2 and not result["same_trace"]:
            raise ValueError(("credit bound", ref["name"]))
        for old in rows:
            if (old["group"], old["name"], old["config"]) == (r["group"], r["name"], mode):
                if any(str(old[k]) != str(v) for k, v in result.items()):
                    raise ValueError(("repeat", r["name"], mode))
        return result

    CONFIGS["a3b2"] = (3, 3, 3, 16, 3, 2)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(probe, jobs))
    if source != fingerprint(*files) or binary != sha(exe):
        raise RuntimeError("source or binary changed")
    write_csv(OUT/"limits.csv", results)
    meta = dict(rows=len(results), executable=binary, source=source, limits=sha(OUT/"limits.csv"))
    (OUT/"limits.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
