"""核对逐项信用缩减的等价条件，汇总资源拍及沿用原位宽的保守预算。"""
import csv
import json
from common.experiment import ROOT, fingerprint, sha, write_csv
from study_ab_capacity import BASE, CONFIGS, DATA, EXTRA, INPUT, PREV, cases

OUT = DATA / "ab_capacity"


def read(path):
    with path.open() as f:
        return [{k: int(v) if v.isdecimal() else v for k, v in r.items()}
                for r in csv.DictReader(f)]


def fifo(depth):
    return (depth-1).bit_length() + depth.bit_length()


def budget(name, supply):
    stages, a, b, q, ar, br = CONFIGS[name]
    payload = stages*2048 + 4*a*256 + 8*b*256 + 8*(ar+br)*32
    # 12 route bits and five age bits per request. Preserve the original
    # tag widths and do not discount any slot / batch / ownership state.
    requests = 16*(17*(16-q) + fifo(16)-fifo(q))
    responses = 8*sum(6*(4-n) + fifo(4)-fifo(n) for n in (ar, br))
    saved = (17*1024-payload)*8 + requests + responses
    return dict(config=name, depths=",".join(map(str, CONFIGS[name])), core_payload_B=payload,
                request_saved_bits=requests, response_control_saved_bits=responses,
                total_saved_bits=saved, supply_bits=supply-saved,
                supply_KiB=round((supply-saved)/8192, 4))


def usage(r):
    n = r["cycles_all"]
    out = dict(group=r["group"], name=r["name"], config=r["config"])
    blocks, a, b, q, ar, br = CONFIGS[r["config"]]
    for key, count, depth in (("block", 1, blocks), ("local_a", 4, a), ("panel_b", 8, b),
                              ("a_response", 8, ar), ("b_response", 8, br),
                              ("a_request", 8, q), ("b_request", 8, q)):
        out[key+"_pct"] = round(100*r[key+"_cycles"]/(count*depth*n), 4)
        out[key+"_full_pct"] = round(100*r[key+"_full"]/(count*n), 4)
    for key, num, den in (("a_ready", r["a_ready"], 32*a*n), ("b_ready", r["b_ready"], 64*b*n),
                          ("b_spent", r["b_spent"], r["b_ready"]),
                          ("b_overlap", r["b_overlap"], r["b_input_cycles"]),
                          ("b_reused", r["b_reused"], r["b_input_cycles"])):
        out[key+"_pct"] = round(100*num/den, 4)
    tiles = (r["m"]//32)*((r["n"]+31)//32)*r["total"]
    if r["a_rows"] != tiles*4*8 or r["b_rows"] != r["m"]*r["n"]*r["total"]//8:
        raise ValueError(("row count", out))
    for key, count in (("block", tiles), ("local_a", r["a_rows"]//8),
                       ("panel_b", r["b_rows"]//8), ("a_response", r["a_rows"]),
                       ("b_response", r["b_rows"])):
        out[key+"_mean_cycles"] = round(r[key+"_cycles"]/count, 4)
    return out


def summarize(name, group, rows):
    worst = max(rows, key=lambda r: int(r["delta_cycles"])/(r["cycles"]-int(r["delta_cycles"])))
    return dict(config=name, cohort=group, cases=len(rows), identical=sum(r["same_trace"] for r in rows),
                faster=sum(int(r["delta_cycles"]) < 0 for r in rows),
                equal=sum(int(r["delta_cycles"]) == 0 for r in rows),
                slower=sum(int(r["delta_cycles"]) > 0 for r in rows),
                worst=worst["group"]+"/"+worst["name"], worst_delta=worst["delta_cycles"],
                worst_pct=round(100*int(worst["delta_cycles"])/(worst["cycles"]-int(worst["delta_cycles"])), 4))


def main():
    path = OUT/"sweep.csv"
    meta = json.loads((OUT/"metadata.json").read_text())
    rows = read(path)
    if meta["sweep"] != sha(path) or meta["rows"] != len(rows):
        raise ValueError("sweep digest")
    unique = {}
    refs = {}
    groups = {}
    for r, (ref, name) in zip(rows, cases(), strict=True):
        key = ref["group"], ref["name"]
        if (r["group"], r["name"]) != key or r["config"] != name:
            raise ValueError(key)
        identity = tuple(r[k] for k in INPUT + ["pause", "spec", "depths"])
        if identity in unique:
            prev = unique[identity]
            if any(prev[k] != r[k] for k in r if k not in ("group", "name")):
                raise ValueError(("non-deterministic repeated load", key, name))
            continue
        unique[identity] = r
        if name == "base":
            refs[key] = r
        base = refs[key]
        if int(r["delta_cycles"]) != r["cycles"]-base["cycles"]:
            raise ValueError((key, "window"))
        # A smaller FIFO cannot change service if every enqueue that was
        # accepted in the larger system still has credit at the original edge.
        _, _, _, q, ar, br = CONFIGS[name]
        safe = (CONFIGS[name][:3] == BASE[:3] and
                max(base["a_request_credit"], base["b_request_credit"]) <= q and
                base["a_credit"] <= ar and base["b_credit"] <= br)
        if safe:
            ignore = {"config", "depths", "a_request_full", "b_request_full",
                      "a_response_full", "b_response_full"}
            # A full response queue may remove a losing bank contender.
            # The event then changes from a bank wait to a sink wait.
            if ar != BASE[4] or br != BASE[5]:
                ignore.update(("a_sink_wait", "b_sink_wait", "bank_wait"))
                waits = ("a_sink_wait", "b_sink_wait", "bank_wait")
                if sum(base[k] for k in waits) != sum(r[k] for k in waits):
                    raise ValueError((key, "wait accounting"))
            for k in r:
                if k not in ignore and base[k] != r[k]:
                    raise ValueError((key, name, k))
        for k in ("all", "slow" if r["pause"] & 1 else "normal",
                  "matched" if (r["group"] in ("head","control") and r["name"] != "long") or
                  (r["group"],r["name"]) in EXTRA else "extended"):
            groups.setdefault((name, k), []).append(r)
    supply, = [r["supply_bits"] for r in read(PREV/"storage.csv") if r["mode"] == "direct_leaf"]
    write_csv(OUT/"storage.csv", [budget(k, supply) for k in CONFIGS])
    write_csv(OUT/"usage.csv", [usage(r) for r in unique.values()])
    write_csv(OUT/"summary.csv", [summarize(*k, g) for k, g in groups.items()])
    inputs = [path, PREV/"storage.csv", ROOT/"scripts/study_ab_capacity.py",
              ROOT/"scripts/common/experiment.py", ROOT/"scripts/summarize_ab_capacity.py"]
    provenance = {k: sha(OUT/k) for k in ("storage.csv", "usage.csv", "summary.csv")}
    provenance["source"] = fingerprint(*inputs)
    (OUT/"analysis.json").write_text(json.dumps(provenance, indent=2)+"\n")


if __name__ == "__main__":
    main()
