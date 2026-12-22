"""在两份临时项目副本中，逐拍逐字核对调度器抽取前后的握手、控制与访存。"""
import argparse
import csv
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from check_fp16_sm import DATA, INPUT, OUTPUT

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "docs/experiments/tc_scheduler"
ARCHIVE = ROOT / ".history/deprecated/tc_scheduler"
# trace.hpp::before 与 after 共同定义每拍的定长头，随后是各通道的字计数与事务。
FIXED = ("size edge reset iv ir ov ready pause in_lo in_hi out_lo out_hi "
         "post_ir post_ov smem_words peak_b_pairs slot_wait response_stalls").split()
CHANNELS = ["ab", "ab_data"]
for p in range(4):
    FIXED.extend(f"p{p}.{n}" for n in (
        "booked issued sent retired c_words d_words ab_wait dependency_wait credit_wait "
        "write_wait peak_c_credits peak_c_rows peak_d_credits peak_d_rows").split())
    CHANNELS.extend(f"p{p}.{n}" for n in ("c", "c_data", "d", "ack"))


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"插桩位置不唯一 {path} {old!r}")
    path.write_text(text.replace(old, new))


def prepare(root, target, old):
    src = target / "src"
    src.mkdir(parents=True)
    shutil.copy(root / "CMakeLists.txt", src)
    for name in ("cmake", "model"):
        shutil.copytree(root / name, src / name)
    cm = src / "model/cmodel"
    if old:
        for name in ("fp16_sm.cpp", "sm_feed.hpp"):
            shutil.copy(ARCHIVE / name, cm / "src")
        replace(cm / "src/fp16_sm.cpp", "s.issued         = issued;",
                "s.issued = issued; s.booked = booked; s.sent = sent;")
    # 仅观测实际握手的成功分支，临时构建中的 observer 不改 FIFO 读写与更新顺序。
    channel = cm / "include/pipeline_channel.hpp"
    replace(channel, "#include <deque>", "#include <deque>\n#include <vector>")
    replace(channel, "PipelineChannel(const char*",
            "std::vector<T> *record_send{}, *record_receive{};\n  PipelineChannel(const char*")
    for match, action in (("writes_.push_back(value);", "send"),
                          ("value = values_[reads_++];", "receive")):
        replace(channel, match,
                f"{match}\n    if (record_{action}) record_{action}->push_back(value);")
    bench = cm / "examples"
    shutil.copy(PROBE / "trace.hpp", bench)
    shutil.copy(PROBE / "cases.cpp", bench)
    with (src / "CMakeLists.txt").open("a") as cmake:
        cmake.write("\nadd_executable(tc_cases model/cmodel/examples/cases.cpp)\n"
                    "target_link_libraries(tc_cases PRIVATE tcmodel::cmodel)\n")
    for path, up, sm, rst, inp, outp, start in (
            (bench / "sm_study.cpp", "up", "smem", "reset", "input", "output", "if (!reuse)"),
            (bench / "cases.cpp", "v", "ram", "rst", "in", "out", "std::mt19937 rng(617);")):
        replace(path, "#include <tcmodel/cmodel/fp16_sm.hpp>", '#include "trace.hpp"')
        replace(path, start, "trace.begin();\n    " + start)
        replace(path, "void edge(bool", "EdgeRecorder trace;\n  void edge(bool")
        replace(path, "sc_core::sc_start(1, sc_core::SC_NS);", f"""
    if ({up}) trace.before({sm}, tm, {rst}.read(), iv.read(), ir.read(), ov.read(),
                            ready.read(), pause.read(), {inp}.read().tag, {outp}.read().tag);
    sc_core::sc_start(1, sc_core::SC_NS);
    if ({up}) trace.after(sm, ir.read(), ov.read());""")
    return src


def build(target, jobs, ten):
    path = target / "build"
    subprocess.run(["cmake", "-S", target / "src", "-B", path, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF",
                    f"-DTCMODEL_FP16_EIGHT_CYCLE={'OFF' if ten else 'ON'}"], check=True)
    subprocess.run(["cmake", "--build", path, "-j", str(jobs),
                    "--target", "sm_study", "tc_cases"], check=True)


def run(target):
    with DATA.open() as table:
        refs = [r for r in csv.DictReader(table) if (r["chain"], r["ports"]) == ("3", "1")]
    if len(refs) != 176:
        raise ValueError("基线数目变化")
    inputs = "".join(" ".join(r[k] for k in INPUT) + "\n" for r in refs)
    study = target / "build/model/cmodel/sm_study"
    for suite, command in (("replay", [study, "--replay"]),
                           ("cases", [target / "build/tc_cases"]),
                           ("test", [study, "--test"])):
        d = target / suite
        d.mkdir()
        with (d / "summary.csv").open("w") as out, (d / "log").open("w") as err:
            result = subprocess.run(command, cwd=d, text=True, stdout=out, stderr=err,
                                    input=inputs if suite == "replay" else "")
        if result.returncode:
            print((d / "log").read_text()[-1500:], file=sys.stderr)
            result.check_returncode()
    # 先与基准逐拍对照，避免新实现的汇总差异掩盖首个出错的事务。
    if target.name != "base":
        return
    with (target / "replay/summary.csv").open() as f:
        for ref, row in zip(refs, csv.DictReader(f), strict=True):
            if any(row[k] != ref[k] for k in OUTPUT):
                raise ValueError(f"归档基线不一致 {row}")
    if (target / "cases/summary.csv").read_text() != (PROBE / "summary.csv").read_text():
        raise ValueError("定向反例归档不一致")


def field(frame, index):
    if index < len(FIXED):
        return FIXED[index]
    i = len(FIXED)
    for name in CHANNELS:
        if index == i:
            return f"{name}.count"
        after = i + 1 + 3 * frame[i]
        if index < after:
            n, k = divmod(index - i - 1, 3)
            return f"{name}[{n}].{('tag', 'address', 'value')[k]}"
        i = after
    raise ValueError("记录格式有误")


def frames(data):
    words = memoryview(data).cast("I")
    i = 0
    while i < len(words):
        n = words[i]
        if n < len(FIXED) + len(CHANNELS) or i + n > len(words):
            raise ValueError("逐拍记录不完整")
        yield words[i:i + n]
        i += n


def align_issued(data, job):
    # 十拍 issued 必须等于上一沿 booked。仅将这个观测字段延迟两拍再逐字比较。
    result = bytearray(data)
    history = [[0, 0] for _ in range(4)]
    booked = [0] * 4
    positions = [FIXED.index(f"p{p}.issued") for p in range(4)]
    accepted = False
    for frame in frames(result):
        accepted |= bool(frame[3] and frame[4])
        # 无复位连续作业在握手前仍可见前一作业的已退休游标。保留原值逐字比较。
        if not accepted:
            continue
        for p, i in enumerate(positions):
            if frame[2]:
                history[p] = [0, 0]
                booked[p] = 0
            if frame[i] != booked[p]:
                raise ValueError(f"{job} 第 {frame[1]} 沿分区 {p} 未按预约后一拍发射")
            booked[p] = frame[i - 1]
            history[p].append(frame[i])
            frame[i] = history[p].pop(0)
    return result


def check_job(a, b, ten):
    ref, actual = a.read_bytes(), b.read_bytes()
    if ten:
        actual = align_issued(actual, b)
    if not ref or ref != actual:
        for t, (old, new) in enumerate(zip(frames(ref), frames(actual))):
            if old == new:
                continue
            # 先报告首个字段差异，不用帧长差异掩盖相关通道。
            for i in range(1, min(len(old), len(new))):
                if old[i] != new[i]:
                    raise ValueError(f"{b} 第 {t} 沿 {field(old, i)} {old[i]} -> {new[i]}")
        raise ValueError(f"{b} 记录为空、帧长或总拍数不同")
    edges = active = accepted = completed = 0
    counts = [0] * len(CHANNELS)
    for frame in frames(ref):
        if frame[1] != edges:
            raise ValueError(f"{a} 缺沿 {edges}")
        edges += 1
        if frame[3] and frame[4]:
            accepted += 1
        elif frame[5] and frame[6]:
            completed += 1
        elif accepted and not frame[5] and not frame[2]:
            active += 1
        pos = len(FIXED)
        for i in range(len(CHANNELS)):
            n = frame[pos]
            counts[i] += n
            pos += 1 + n * 3
        if pos != len(frame):
            raise ValueError(f"{a} 不完整事务 {edges}")
    if accepted != 1 or completed != int(not frame[2]):
        raise ValueError(f"{a} 握手丢失")
    if completed and (not counts[0] or not all(counts[4::4]) or counts[::2] != counts[1::2]):
        raise ValueError(f"{a} 访存事务不守恒")
    return (edges, active, completed, *counts[:2],
            *(sum(counts[i::4]) for i in range(2, 6)), hashlib.sha256(ref).hexdigest())


def compare(base, current, dest, ten):
    rows = []
    for suite, count in (("replay", 176), ("cases", 37), ("test", 40)):
        a, b = base / suite, current / suite
        for d in (a, b):
            if len(list(d.glob("*.bin"))) != count:
                raise ValueError(f"{d} 作业数错误")
        total = active = 0
        for n in range(1, count + 1):
            record = check_job(a / f"{n}.bin", b / f"{n}.bin", ten)
            rows.append((suite, n, *record))
            total += record[0]
            active += record[1]
        if not ten and (a / "summary.csv").read_bytes() != (b / "summary.csv").read_bytes():
            raise ValueError(f"{suite} 汇总结果不一致")
        print(f"{suite}: {count} 作业，{active} 工作拍，共 {total} 个上升沿逐字一致（十拍时已对齐发射游标）")
    with dest.open("w", newline="") as out:
        table = csv.writer(out, lineterminator="\n")
        table.writerow(("suite", "job", "edges", "active", "completed", "ab_req", "ab_rsp",
                        "c_req", "c_rsp", "d_req", "d_ack", "sha256"))
        table.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", "--jobs", type=int, default=6)
    parser.add_argument("--directory", type=Path, help="保留全部逐拍记录，需要空目录")
    parser.add_argument("--save", type=Path, help="另存逐拍摘要，默认对照归档")
    parser.add_argument("--ten", action="store_true", help="十拍对照原八拍，校验并对齐发射游标")
    args = parser.parse_args()
    if sys.byteorder != "little":
        raise ValueError("二进制摘要要求小端平台")
    with tempfile.TemporaryDirectory() as temporary:
        d = (args.directory or Path(temporary)).resolve()
        d.mkdir(exist_ok=True, parents=True)
        if any(d.iterdir()):
            raise ValueError("请使用空目录")
        for version in ("base", "current"):
            target = d / version
            prepare(ROOT, target, version == "base")
            build(target, args.jobs, args.ten and version == "current")
            run(target)
        result = args.save or (d / "trace.csv")
        compare(d / "base", d / "current", result, args.ten)
        if not args.save and result.read_text() != (PROBE / "trace.csv").read_text():
            raise ValueError("本次抽取前后相同，逐拍摘要与归档不一致")


if __name__ == "__main__":
    main()
