"""验证命令行示例、JSON 追踪、矩阵文件映射及输入错误。"""

import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from test_oracle import reference_dot


def invoke(executable, *arguments, success=True):
    """运行 CLI 并验证成功或明确的错误退出码。"""
    result = subprocess.run([executable, *map(str, arguments)], text=True, capture_output=True)
    assert result.returncode == (0 if success else 2), (arguments, result.stdout, result.stderr)
    if not success:
        assert "错误：" in result.stderr
    return result


def main(executable):
    """独立核验矩阵结果与导出的阶段数据。"""
    default = json.loads(invoke(executable, "--json").stdout)
    assert default["shape"] == {"m": 16, "n": 8, "k": 16}
    assert default["exact"] == ["0x41000000"] * 128
    assert default["structural"] == ["0x40800000"] * 128
    assert default["trace"][-1]["stage"] == "accumulate"
    assert "阶段追踪" in invoke(executable, "--m", 1, "--n", 1, "--k", 5).stdout
    assert "用法" in invoke(executable, "--help").stdout
    assert not json.loads(invoke(executable, "--json", "--no-trace").stdout)["trace"]
    for arguments in [("--m", 0), ("--m", 17), ("--n", 9), ("--k", 65), ("--dp", 3),
                      ("--trace", 16, 0), ("--trace", 0, 8), ("--m", "-1"), ("--k", "5x"),
                      ("--unknown",), ("--dp",), ("--input", "/nonexistent-tcmodel-input")]:
        invoke(executable, *arguments, success=False)
    rng = random.Random(145)
    m, n, k = 3, 5, 17
    a = [rng.getrandbits(16) for _ in range(m * k)]
    b = [rng.getrandbits(16) for _ in range(k * n)]
    c = [rng.getrandbits(32) for _ in range(m * n)]
    wanted = [reference_dot(a[row * k:(row + 1) * k], [b[index * n + col] for index in range(k)],
                            c[row * n + col]) for row in range(m) for col in range(n)]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.txt"
        path.write_text("\n".join(f"0x{value:x}" for value in a + b + c), encoding="utf-8")
        for width in [4, 8, 16]:
            result = json.loads(invoke(executable, "--m", m, "--n", n, "--k", k, "--dp", width,
                                       "--trace", 2, 4, "--input", path, "--json").stdout)
            actual = list(zip([int(bits, 16) for bits in result["exact"]],
                              [int(bits, 16) for bits in result["structural"]]))
            assert actual == wanted
            trace = result["trace"]
            for index, node in enumerate(trace):
                assert node["id"] == index and node["coordinate"] == [2, 4]
                assert all(parent < index for parent in node["parents"])
                if node["operation"] != "decode":
                    assert [trace[parent]["output"] for parent in node["parents"]] == node["inputs"]
                if node["operation"] == "decode":
                    assert "decoded" in node
                if node["operation"] == "multiply":
                    assert "product" in node and node["k_index"] < k
            assert trace[-1]["output"]["bits"] == result["structural"][-1]
        for malformed in ["", "3c00 3c00", "10000 3c00 0", "3c00 3c00 100000000",
                          "xyz 3c00 0", "3c00 3c00 0 extra", "0x 3c00 0"]:
            path.write_text(malformed, encoding="utf-8")
            invoke(executable, "--m", 1, "--n", 1, "--k", 1, "--input", path, success=False)
    print("CLI、独立 MMA 对照、JSON 追踪及错误处理通过")


if __name__ == "__main__":
    main(sys.argv[1])
