"""复跑 M128 四项窗口供数对照。临时构建只替换预取保护条件，主线直接用指定的二进制。"""
import argparse
import csv
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "docs/experiments/tc_scheduler/supply.csv"
POLICIES = ("window", "step", "empty", "level", "off")


def build(target, jobs, eight, early=False):
    src = target / "src"
    src.mkdir(parents=True)
    shutil.copy(ROOT / "CMakeLists.txt", src)
    for name in ("cmake", "model"):
        shutil.copytree(ROOT / name, src / name)
    path = src / "model/cmodel/src/tc_frontend/operand_controller/tc_operand_controller.cpp"
    code = path.read_text()
    old = "guarded |= capacity - free > 32;"
    if code.count(old) != 1:
        raise ValueError("预取保护实现已改变，请重新核对基线")
    new = """
    const char* env = std::getenv("TC_SUPPLY_POLICY");
    static const std::string policy = env ? env : "window";
    if (policy == "step" && oldest >= (step_ + 1) * (n / 2)) guarded = false;
    if (policy == "empty" && free == capacity) guarded = false;
    if (policy == "level") guarded = false;
    guarded |= capacity - free > 32;
    if (policy == "off") guarded = false;
    """
    # 仅在临时构建中保留随十拍发射立即回收 A/B 的失败对照。
    if early:
        delay = "for (auto& delayed : release_delay_)"
        if code.count(delay) != 1:
            raise ValueError("回收延迟实现已改变")
        code = code.replace(delay, "if (false) " + delay)
    path.write_text("#include <cstdlib>\n#include <string>\n" + code.replace(old, new))
    out = target / "build"
    subprocess.run(["cmake", "-S", src, "-B", out, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
                    f"-DTCMODEL_FP16_EIGHT_CYCLE={'ON' if eight else 'OFF'}"], check=True)
    subprocess.run(["cmake", "--build", out, "-j", str(jobs), "--target", "tc_stream_study"],
                   check=True)
    return out / "model/cmodel/examples/tc_frontend/tc_stream_study"


def cases():
    for n in (128, 192, 256):
        for beats, period in [(0, 1), (8, 1), (32, 1), (128, 8), (256, 4), (512, 2), (1024, 1)]:
            for op in ("idle", "read", "write"):
                yield 128, n, 8, beats, period, 2, op, 2
    for phase in (3, 8, 20, 32, 40, 56, 96, 128, 160, 256, 512, 900):
        for beats in (8, 128):
            for op in ("idle", "write"):
                yield 128, 256, 8, beats, 1, phase, op, phase
    for steps in (1, 2, 4, 21):
        for beats in (0, 8, 1024):
            yield 128, 256, steps, beats, 1, 2, "idle", 2
    for phase in (40, 128, 512, 900, 1024, 1080):
        yield 128, 256, 8, 0, 1, 2, "write", phase


def run(binary, policy, jobs, fire_age):
    source = "".join(" ".join(map(str, c)) + "\n" for c in jobs)
    result = subprocess.run([binary, "--supply"], input=source, text=True,
                            env=dict(os.environ, TC_SUPPLY_POLICY=policy), stdout=subprocess.PIPE)
    if result.returncode:
        completed = max(0, len(result.stdout.splitlines()) - 1)
        raise RuntimeError(f"{policy} 失败，已完成 {completed} 组，下一组 {jobs[completed:completed+1]}")
    rows = {}
    for case, row in zip(jobs, csv.DictReader(StringIO(result.stdout)), strict=True):
        if list(row.values())[:8] != list(map(str, case)):
            raise ValueError(f"输入序列错误 {row}")
        v = {k: int(x) for k, x in row.items() if k != "op"}
        span = v["last"] - v["first"] + 1
        full = v["steps"] * v["n"] // 2
        if (v["response"] != v["ack"] + 1 or span < full or v["gaps"] > 4 * (span - full)
                or v["full"] + v["partial"] > span or v["full"] > full
                or (not v["partial"] and (v["full"] != full or
                    v["ab"] + v["dep"] + v["credit"] != 4 * (v["last"] - fire_age - full)))
                or v["credit"] < v["d_full"] or v["write_wait"] < v["ack_full"]
                or (row["op"] != "write" and (v["mma_lost"] or v["peer_lost"]))
                or bool(v["sm_end"]) != bool(v["beats"])
                or bool(v["tm_end"]) != (row["op"] != "idle")):
            raise ValueError(f"时序或流量不符 {row}")
        rows[case] = dict(policy=policy, **row)
    return rows


def collect(binary, alt, jobs, fire_age):
    inputs = list(cases())
    # 分片以便独立进程并行驱动 SystemC。每片内逐例复位。
    tasks = [(policy, inputs[i::jobs]) for policy in POLICIES for i in range(jobs)]
    results = {p: {} for p in POLICIES}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        calls = [(p, pool.submit(run, binary if p == "window" else alt, p, sub, fire_age))
                 for p, sub in tasks if sub]
        for p, call in calls:
            results[p].update(call.result())
    base = results["window"]
    for p, data in results.items():
        for case, ref in base.items():
            if not int(ref["backlog"]) and list(ref.values())[1:] != list(data[case].values())[1:]:
                raise ValueError(f"未触发保护时应逐项一致 {case} {p}")
        for key in ("first_ack", "ack", "sm_end", "tm_end", "all"):
            def measure(row):
                if key == "all":
                    return max(int(row[k]) for k in ("response", "sm_end", "tm_end"))
                return int(row[key])
            diff = [measure(data[c]) - measure(base[c]) for c in inputs]
            print(p, key, "快/平/慢", sum(x < 0 for x in diff), diff.count(0),
                  sum(x > 0 for x in diff), "差值范围", min(diff), max(diff))
    return [results[p][c] for p in POLICIES for c in inputs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("-j", type=int, default=8)
    parser.add_argument("--eight", action="store_true", help="对照八拍归档")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        alt = build(Path(tmp), args.j, args.eight)
        rows = collect(args.binary.resolve(), alt, args.j, 3 if args.eight else 1)
    if args.output:
        with args.output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with ARCHIVE.open() as f:
            for old, row in zip(csv.DictReader(f), rows, strict=True):
                if not args.eight:
                    for field in ("first", "last_first", "last"):
                        old[field] = str(int(old[field]) - 2)
                if old != row:
                    raise ValueError(f"供数对照与归档不同 {old} {row}")
        print(f"通过 {len(rows)} 行")


if __name__ == "__main__":
    main()
