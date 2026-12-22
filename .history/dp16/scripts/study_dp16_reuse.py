"""独立项目副本中接入压缩寄存与分窗探针。只编译临时副本。"""
import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
ARCHIVE = BASE / "docs/experiments/reuse"


def build(folder, jobs):
    src = folder / "src"
    src.mkdir(parents=True)
    shutil.copy(ROOT / "CMakeLists.txt", src)
    for name in ("cmake", "model"):
        shutil.copytree(ROOT / name, src / name)
    cm = src / "model/cmodel"
    unit = cm / "src/dp16.cpp"
    original = unit.read_text()
    (cm / "src/reference.cpp").write_text(original.replace("void execute_dp16(", "void reference_dp16("))
    shutil.copy(BASE / "model/cmodel/src/tensor_core/dp16/reuse.hpp", cm / "src")
    shutil.copy(BASE / "model/cmodel/test/tensor_core/dp16/reuse.cpp", cm / "src")
    # 保留主线的乘法、CSA 行序、CPA/LZA、舍入和全部时序控制。
    text = '#include "reuse.hpp"\n' + original[:original.index("void fine(")] + original[original.index("// 一行集中补偿"):]
    for a, b in [
        ("aligned(v.values[i]", "reuse::layout.expand(v.values[i]"),
        ("// 乘法完成后", "for(auto& w:v.values) w=reuse::layout.from_fp16(w);\n    // 乘法完成后"),
        ("fine(v);", "reuse::layout.align(v);"),
        ("native_tree(v, step.level, mask);", """if(step.level) reuse::restore(v);
    native_tree(v, step.level, mask);
    if(!step.level) reuse::compact(v);"""),
    ]:
        if text.count(a) != 1:
            raise ValueError(f"主线接入位置变化 {a}")
        text = text.replace(a, b)
    unit.write_text(text)
    with (cm / "CMakeLists.txt").open("a") as out:
        out.write("\nadd_executable(reuse_probe src/reuse.cpp src/reference.cpp)\n"
                  "target_link_libraries(reuse_probe PRIVATE tcmodel::cmodel)\n")
    out = folder / "build"
    subprocess.run(["cmake", "-S", src, "-B", out, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                    "-DBUILD_TESTING=OFF", "-DTCMODEL_FP16_EIGHT_CYCLE=ON"], check=True)
    subprocess.run(["cmake", "--build", out, "-j", str(jobs), "--target", "reuse_probe",
                    "fp16_study", "sm_study", "tc_stream_study"], check=True)
    return out / "model/cmodel"


def run(binary, layout, options=(), data=None):
    return subprocess.run([binary, *options], env=dict(os.environ, TC_DP16_LAYOUT=layout),
                          text=True, input=data, stdout=subprocess.PIPE, check=True).stdout


def fp16(outputs, layout):
    binary = outputs / "reuse_probe"
    total, s1, s2, s3 = map(int, run(binary, layout).split())
    e, f = map(int, layout)
    if (total, s1, s2, s3) != (65968, 16 * (42 + e), 16 * (22 + (1 << f) + e - f) + 4, 492):
        raise ValueError("寄存预算或用例数变化")
    # 对所有切分实跑八拍与十拍入口，两个测试内部均比较 fmodel 和时序。
    for args in (["--test"], ["--test", "--baseline"]):
        run(outputs / "fp16_study", layout, args)
    # 用四项窗口验证共享控制下的相位和数值，覆盖满宽、M64、覆盖、并发写和停收。
    stream = outputs / "examples/tc_frontend/tc_stream_study"
    inputs = ("128 256 8 continuous 0\n64 24 8 continuous 0\n128 128 8 overwrite 0\n"
              "128 256 8 write 0\n128 256 8 hold 768\n")
    actual = list(csv.DictReader(run(stream, layout, data=inputs, options=["4"]).splitlines()))
    with (ROOT / "docs/experiments/tc_scheduler/stream.csv").open() as table:
        archive = [row for row in csv.DictReader(table) if row["depth"] == "4"]
    expected = {tuple(list(r.values())[:7]): r for r in archive}
    if len(actual) != 40 or any(expected[tuple(list(r.values())[:7])] != r for r in actual):
        raise ValueError(f"四项窗口时序不一致 {layout}")
    bits = s1 + s2 + s3
    return [e, f, s1, s2, s3, (816 + 644 + 514 - bits) / 32,
            (800 + 644 + 492 - bits) / 32, total, len(actual)]


def inputs():
    # 参数为含隐藏位的精度、最大相对指数、每条稠密指令的 K。
    rng = random.Random(20261217)
    def operand(p, max_e, near):
        e = rng.randint(120, 135) if near else rng.randint(0, max_e)
        x = rng.randrange(1 << (p-1) if e else 0, 1 << p)
        return x, e
    for fmt, p, mx, k in (("bf16", 8, 253, 16), ("tf32", 11, 253, 8),
                          ("e4m3", 4, 14, 32), ("e5m2", 3, 29, 32)):
        for near in ([False, True] if mx == 253 else [False]):
            for _ in range(1024):
                block = []
                for _ in range(k):
                    x, a = operand(p, mx, near)
                    y, b = operand(p, mx, near)
                    # E4M3 的最高指数保留全 1 尾数字段。
                    x -= int(fmt == "e4m3" and a == mx and x == 15)
                    y -= int(fmt == "e4m3" and b == mx and y == 15)
                    block.append((x, y, a + b, rng.getrandbits(1)))
                yield fmt + ("_near" if near else "_span"), block
                if fmt == "e5m2":
                    yield "e5m2_fixed", block
    for name, low in (("s8", -128), ("u8", 0)):
        for _ in range(1024):
            block = []
            for _ in range(32):
                a, b = rng.randrange(low, low+256), rng.randrange(low, low+256)
                block.append((abs(a), abs(b), 0, int((a < 0) != (b < 0))))
            yield name, block
    # TF32 形式的极值。高项抵消后保留一个最小项。其余用零填充。
    yield "cancel", [(2047, 2047, 506, 0), (2047, 2047, 506, 1), (1, 1, 0, 0)] + [(0,0,0,0)]*5
    # 第一窗低项 + 两个大负项，下一窗一个大正项，精确重组仅余 1。
    for w in (48, 56, 58, 59):
        yield "cross_cancel", [(1, 1, 0, 0), (1024, 1024, w, 0),
                               (1024, 1024, w-1, 1), (1024, 1024, w-1, 1)] + [(0, 0, 0, 0)]*4
    for e in range(507):
        yield "boundary", [(2047, 2047, e, 0), (1, 1, 0, 1)] + [(0,0,0,0)]*6
    yield "zero", [(0,0,0,0)]*16
    for e in [58,59,62,63,506]:
        for sign in (0,1):
            yield "max16", [(255,255,e,sign)]*16


def finite(outputs, layout, cases):
    fixed = {"e5m2_fixed", "e4m3_span", "s8", "u8"}
    blocks = [(name, block[i:i+16]) for name, block in cases for i in range(0, len(block), 16)]
    data = "".join(f"{len(b)} {int(name in fixed)} " + " ".join(str(v) for t in b for v in t)
                   + "\n" for name, b in blocks)
    lines = iter(run(outputs / "reuse_probe", layout, ["finite"], data).splitlines())
    counts = {}
    f = int(layout[1])
    for name, terms in cases:
        total = passes = 0
        partials = []
        for i in range(0, len(terms), 16):
            block = terms[i:i+16]
            nums = list(map(int, next(lines).split()))
            if len(nums) % 4:
                raise ValueError("局部和格式错误")
            live = sum(1 << j for j, (x, y, _, _) in enumerate(block) if x and y)
            for k in range(0, len(nums), 4):
                base, selected, hi, lo = nums[k:k+4]
                if not selected or selected & ~live or base % (1 << f):
                    raise ValueError("分窗重复或基址不对齐")
                if name in fixed and (base or selected != live):
                    raise ValueError("固定格式未按单窗口执行")
                live ^= selected
                part = 0
                for j, (x, y, e, sign) in enumerate(block):
                    if selected & (1 << j):
                        if not 0 <= e-base <= 58:
                            raise ValueError("局部位移越界")
                        part += (-1 if sign else 1) * x*y << (e-base)
                value = (hi << 64) | lo
                if value & (1 << 84):
                    value -= 1 << 85
                if value != part:
                    raise ValueError(f"局部和错误 {name} {base} {value} {part}")
                partials.append(value << base)
                total += value << base
                passes += 1
            if live:
                raise ValueError("分窗遗漏")
        if total != sum((-1 if sign else 1)*x*y << e for x,y,e,sign in terms):
            raise ValueError("跨窗精确重组错误")
        if name == "cross_cancel" and terms[1][2] == (59 >> f) << f:
            if not (passes == 2 and partials[0] < 0 < partials[1] and total == 1):
                raise ValueError("未覆盖异号跨窗抵消")
        counts.setdefault(name, []).append(passes)
    if next(lines, None) is not None:
        raise ValueError("多余的局部和")
    return [[f, name, len(ns), sum(ns), min(ns), max(ns), ns.count(1)] for name, ns in counts.items()]


def check(outputs, jobs, save):
    cases = list(inputs())
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        configs = [str(e)+str(f) for e in (6, 9) for f in range(5)]
        budget = list(pool.map(lambda c: fp16(outputs, c), configs))
        results = list(pool.map(lambda c: finite(outputs, c, cases), configs[5:]))
    for name, rows in [
        ("registers", [["exp_bits", "fine_bits", "s1", "s2", "s3", "saved_raw_KiB", "saved_folded_KiB", "fp16_dots",
                        "stream_steps"], *budget]),
        ("windows", [["fine_bits", "case", "dots", "reductions", "min", "max", "one"],
                     *[r for group in results for r in group]])]:
        filepath = ARCHIVE / (name + ".csv")
        if save:
            with filepath.open("w", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(rows)
        with filepath.open() as f:
            if list(csv.reader(f)) != [[str(x) for x in row] for row in rows]:
                raise ValueError(f"归档不一致 {filepath}")
        print(name, len(rows)-1, "rows matched")
    print("finite cases per split:", len(cases))
    # 共享 9+2 为主要复验点，覆盖所有窗口深度、并发及独立整链。
    for script, path, args in [
        ("check_tc_stream", "examples/tc_frontend/tc_stream_study", ["-j", str(jobs)]),
        ("check_fp16_sm", "sm_study", [])]:
        subprocess.run(["python3", ROOT / f"scripts/{script}.py", outputs / path, "--eight", *args],
                       env=dict(os.environ, TC_DP16_LAYOUT="92"), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", type=int, default=8)
    parser.add_argument("--save", action="store_true", help="更新两份归档")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        check(build(Path(tmp), args.j), args.j, args.save)
