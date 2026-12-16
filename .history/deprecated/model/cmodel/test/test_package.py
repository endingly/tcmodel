"""验证 cmodel 构建目录、迁移安装包与独立消费者。"""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run(*arguments, success=True):
    """执行 CMake 或消费者，完整保留失败诊断。"""
    result = subprocess.run(list(map(str, arguments)), capture_output=True, text=True)
    if success and result.returncode != 0:
        raise AssertionError(f"{arguments}\n{result.stdout}\n{result.stderr}")
    if not success and result.returncode == 0:
        raise AssertionError(f"预期配置失败：{arguments}")
    return result


def consumer(cmake, compiler, root, package_dir, prefixes, components, disable_systemc=False):
    """构建并运行带有完整 SystemC 端口绑定的最小消费者。"""
    source, build = root / "source", root / "build"
    source.mkdir(parents=True)
    selection = f"COMPONENTS {components}" if components else ""
    (source / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.24)\n'
        'project(consumer LANGUAGES CXX)\n'
        f'find_package(tcmodel 0.1 CONFIG REQUIRED {selection})\n'
        'add_executable(consumer main.cpp)\n'
        'target_link_libraries(consumer PRIVATE tcmodel::cmodel)\n'
        'file(GLOB probes "header_*.cpp")\n'
        'target_sources(consumer PRIVATE ${probes})\n'
        'add_executable(modules modules.cpp)\n'
        'target_link_libraries(modules PRIVATE tcmodel::cmodel)\n'
        'add_executable(local_modules local_modules.cpp)\n'
        'target_link_libraries(local_modules PRIVATE tcmodel::cmodel)\n'
        'add_executable(operand_modules operand_modules.cpp)\n'
        'target_link_libraries(operand_modules PRIVATE tcmodel::cmodel)\n', encoding="utf-8")
    (source / "main.cpp").write_text(
        '#include <tcmodel/cmodel/mma_pipeline.hpp>\n'
        '/** @brief 验证独立消费者的 SystemC 链接及一次完整 MMA 请求。 */\n'
        'int sc_main(int, char**) {\n'
        '  sc_core::sc_signal<bool> clk, rst, iv, ir, ov, ready;\n'
        '  sc_core::sc_signal<tcmodel::MmaRequest> input;\n'
        '  sc_core::sc_signal<tcmodel::MmaResponse> output;\n'
        '  tcmodel::MmaPipeline dp("mma");\n'
        '  dp.clk(clk); dp.reset(rst); dp.in_valid(iv); dp.in_ready(ir);\n'
        '  dp.input(input); dp.out_valid(ov); dp.out_ready(ready); dp.output(output);\n'
        '  tcmodel::MmaRequest request; request.a = {0x8000}; request.b = {0x3c00}; request.c = {0x80000000}; request.tag = 42;\n'
        '  input.write(request); ready.write(true);\n'
        '  for (unsigned cycle = 0; cycle < 100; ++cycle) {\n'
        '    rst.write(cycle == 0); iv.write(cycle == 1); clk.write(false);\n'
        '    sc_core::sc_start(1, sc_core::SC_NS);\n'
        '    if (ov.read()) return output.read().d == std::vector<tcmodel::Fp32Bits>{0x80000000} && output.read().tag == 42 ? 0 : 1;\n'
        '    clk.write(true); sc_core::sc_start(1, sc_core::SC_NS);\n'
        '    clk.write(false); sc_core::sc_start(1, sc_core::SC_NS);\n'
        '  }\n'
        '  return 2;\n'
        '}\n', encoding="utf-8")
    include_dir = Path(__file__).resolve().parents[1] / "include"
    for header in sorted(include_dir.rglob("*.hpp")):
        relative = header.relative_to(include_dir)
        probe = "_".join(relative.with_suffix("").parts)
        (source / f"header_{probe}.cpp").write_text(
            f"#include <tcmodel/cmodel/{relative.as_posix()}>\n", encoding="utf-8")
    (source / "modules.cpp").write_text(Path(__file__).with_name("module_tests.cpp").read_text(), encoding="utf-8")
    (source / "local_modules.cpp").write_text(Path(__file__).with_name("local_reduction_tests.cpp").read_text(), encoding="utf-8")
    (source / "operand_modules.cpp").write_text(Path(__file__).with_name("operand_tests.cpp").read_text(), encoding="utf-8")
    arguments = [cmake, "-S", source, "-B", build, "-G", "Ninja",
                 f"-DCMAKE_CXX_COMPILER={compiler}", "-DCMAKE_BUILD_TYPE=Release",
                 f"-Dtcmodel_DIR={package_dir}", f"-DCMAKE_PREFIX_PATH={prefixes}"]
    if disable_systemc:
        arguments.append("-DCMAKE_DISABLE_FIND_PACKAGE_SystemCLanguage=TRUE")
    result = run(*arguments, success=not disable_systemc)
    if disable_systemc:
        assert "SystemCLanguage" in result.stdout + result.stderr
        return
    run(cmake, "--build", build, "-j", "2")
    run(build / "consumer")
    for mode in ["layout", "reuse", "pressure", "stale", "reset"]:
        run(build / "operand_modules", mode)
    for mode in ["dynamic", "feedback", "latency", "blocked", "pressure", "stale_frame"]:
        run(build / "local_modules", mode)
    for mode in ["channel", "memory", "shared_memory", "memory_clients", "memory_timing", "allocation_order", "local_store", "local_latency", "local_stale", "local_duplicate", "local_invalid", "broadcast", "add", "array", "reduction", "writer", "scheduler", "collector", "manager", "pool"]:
        run(build / "modules", mode)


def main(cmake, binary_dir, compiler, libdir, prefixes):
    """验证两种组件选择方式、安装迁移、缺少依赖及纯 fmodel 构建。"""
    binary = Path(binary_dir)
    source = Path(__file__).resolve().parents[3]
    with tempfile.TemporaryDirectory(prefix="tcmodel-cmodel-package-") as directory:
        root = Path(directory)
        consumer(cmake, compiler, root / "build-tree", binary, prefixes, "cmodel")
        prefix = root / "original"
        relocated = root / "relocated prefix"
        run(cmake, "--install", binary, "--prefix", prefix)
        shutil.move(prefix, relocated)
        assert (relocated / "include/tcmodel/cmodel/dp_pipeline.hpp").is_file()
        assert (relocated / "include/tcmodel/cmodel/mma_pipeline.hpp").is_file()
        assert (relocated / "include/tcmodel/cmodel/deprecated/dp_reduction_store.hpp").is_file()
        package = relocated / libdir / "cmake/tcmodel"
        exports = "\n".join(path.read_text() for path in package.glob("*.cmake"))
        assert str(source) not in exports and str(binary) not in exports
        consumer(cmake, compiler, root / "installed", package, prefixes, "fmodel cmodel")
        consumer(cmake, compiler, root / "default-components", package, prefixes, "")
        consumer(cmake, compiler, root / "no-systemc", package, prefixes, "cmodel", disable_systemc=True)

        standalone = root / "fmodel-only"
        run(cmake, "-S", source, "-B", standalone, "-G", "Ninja", f"-DCMAKE_CXX_COMPILER={compiler}",
            "-DBUILD_TESTING=OFF", "-DTCMODEL_BUILD_CMODEL=OFF", "-DTCMODEL_SOFTFLOAT_TESTS=OFF",
            "-DCMAKE_DISABLE_FIND_PACKAGE_SystemCLanguage=TRUE")
        run(cmake, "--build", standalone, "-j", "2")
        run(standalone / "tcmodel_demo", "--m", "1", "--n", "1", "--k", "1", "--no-trace")
        assert not (standalone / "tcmodelCmodelTargets.cmake").exists()
    print("SystemC 消费者、迁移安装包、按组件加载依赖及关闭 cmodel 的构建通过")


if __name__ == "__main__":
    main(*sys.argv[1:])
