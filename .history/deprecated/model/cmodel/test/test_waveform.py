"""独立核验示例导出的每个物理流水级及对应中间数值。"""

from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fmodel" / "test"))
from test_oracle import add32, product16, round32


def snapshots(path):
    """按时间戳合并 VCD 更新，返回完整信号快照和层次名称集合。"""
    scopes, names, state, frames = [], {}, {}, []
    data_section = False
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("$scope"):
            scopes.append(line.split()[2])
        elif line.startswith("$upscope"):
            scopes.pop()
        elif line.startswith("$var"):
            parts = line.split()
            names[parts[3]] = ".".join(scopes + [parts[4]])
        elif line.startswith("$enddefinitions"):
            data_section = True
        elif not data_section:
            continue
        elif line.startswith("#"):
            if state:
                frames.append(state.copy())
        elif line and line[0] in "01xz":
            state[names[line[1:]]] = int(line[0]) if line[0] in "01" else None
        elif line.startswith("b"):
            value, symbol = line[1:].split()
            state[names[symbol]] = None if "x" in value or "z" in value else int(value, 2)
    frames.append(state.copy())
    return frames, set(names.values())


def verify(path, width, multiplier_latency, adder_latency):
    """以 Fraction 原语重建每级乘积或部分和，确认未用最终结果填充所有级。"""
    frames, names = snapshots(path)
    pattern = re.compile(r"(.+\.stage_(\d+)_(input|multiply|reduce)_(\d+)_(\d+))\.valid$")
    stages = [pattern.fullmatch(name) for name in names if pattern.fullmatch(name)]
    count = 1 + multiplier_latency + (width.bit_length() - 1) * adder_latency
    assert len(stages) == count, (len(stages), count)
    observed = {match[1]: set() for match in stages}
    for frame in frames:
        for match in stages:
            prefix, unit, level = match[1], match[3], int(match[4])
            if not frame.get(prefix + ".valid"):
                continue
            tag = frame[prefix + ".request.tag"]
            active = frame[prefix + ".request.active_lanes"]
            observed[prefix].add(tag)
            assert 1 <= active <= width
            if unit == "input":
                assert frame[prefix + ".mask"] == (1 << active) - 1
                continue
            values = []
            for lane in range(width):
                if lane >= active:
                    values.append(None)
                else:
                    a = frame[prefix + f".request.a_{lane}"]
                    b = frame[prefix + f".request.b_{lane}"]
                    value, negative_zero = product16(a, b)
                    values.append(round32(value, negative_zero))
            if unit == "reduce":
                for _ in range(level + 1):
                    combined = []
                    for index in range(0, len(values), 2):
                        left, right = values[index:index + 2]
                        combined.append(right if left is None else left if right is None else add32(left, right))
                    values = combined
            assert frame[prefix + ".mask"] == sum(1 << lane for lane, value in enumerate(values) if value is not None)
            for lane, value in enumerate(values):
                if value is not None:
                    assert frame[prefix + f".value_{lane}"] == value, (prefix, tag, lane)
    assert all(tags == {0, 1, 2, 3} for tags in observed.values()), observed


def main(executable):
    """验证默认及多拍宽 DP 的波形，并检查 CLI 的基本错误路径。"""
    with tempfile.TemporaryDirectory(prefix="tcmodel-wave-") as directory:
        default = Path(directory) / "native"
        result = subprocess.run([executable, "--vcd", str(default)], capture_output=True,
                                text=True, check=True)
        assert "DP16，无停顿握手延迟=5" in result.stdout and "partial=" not in result.stdout
        assert result.stdout.count(" carry=0x") == 4 and "all_neg_zero=1" in result.stdout
        frames, names = snapshots(default.with_suffix(".vcd"))
        stages = sorted(n[:-6] for n in names if re.search(r"\.stage_\d+_.*\.valid$", n))
        assert len(stages) == 5
        for stage, mask in zip(stages, (65535, 65535, 65535, 63, 3)):
            live = [f for f in frames if f.get(stage + ".valid")]
            assert {f[stage + ".request.tag"] for f in live} == set(range(4))
            assert all(f[stage + ".mask"] == mask for f in live)
        for width, multiplier_latency, adder_latency in [(4, 1, 1), (16, 2, 3)]:
            prefix = Path(directory) / f"dp{width}"
            result = subprocess.run([executable, "--dp", str(width), "--mul-latency", str(multiplier_latency),
                                     "--add-latency", str(adder_latency), "--vcd", str(prefix)],
                                    capture_output=True, text=True, check=True)
            assert "全部 4 项请求验证通过" in result.stdout
            assert "partial=0x80000000" in result.stdout and "partial=0x7fc00000" in result.stdout
            verify(prefix.with_suffix(".vcd"), width, multiplier_latency, adder_latency)
    for arguments in [["--dp", "3"], ["--mul-latency", "0"], ["--add-latency", "0"], ["--vcd"]]:
        result = subprocess.run([executable, *arguments], capture_output=True, text=True)
        assert result.returncode != 0 and "错误：" in result.stderr
    print("VCD 全部物理级的中间数值、标记、旁路及示例验证通过")


if __name__ == "__main__":
    main(sys.argv[1])
