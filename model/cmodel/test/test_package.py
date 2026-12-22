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
        'target_sources(consumer PRIVATE ${probes})\n', encoding="utf-8")
    (source / "main.cpp").write_text(
        (Path(__file__).resolve().parents[1]/"examples/fp16_study.cpp").read_text(),encoding="utf-8")
    include_dir = Path(__file__).resolve().parents[1] / "include"
    for header in sorted(include_dir.rglob("*.hpp")):
        relative = header.relative_to(include_dir)
        probe = "_".join(relative.with_suffix("").parts)
        code = f"#include <tcmodel/cmodel/{relative.as_posix()}>\n"
        if relative.as_posix() == "tc_frontend/tc_frontend.hpp":
            code += ("#include <type_traits>\n"
                     "static_assert(std::is_base_of_v<sc_core::sc_module, tcmodel::TcFrontend>);\n")
        (source / f"header_{probe}.cpp").write_text(code, encoding="utf-8")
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
    run(build / "consumer", "--baseline")
    run(build / "consumer", "--eight")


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
        headers = relocated / "include/tcmodel/cmodel"
        assert (headers / "fp16_pipeline.hpp").is_file()
        assert (headers / "tc_frontend/tc_frontend.hpp").is_file()
        assert not (headers / "deprecated").exists()
        assert not (headers / "cooperative_mma.hpp").exists()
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
        assert not (standalone / "tcmodelCmodelTargets.cmake").exists()
    print("SystemC 消费者、迁移安装包、按组件加载依赖及关闭 cmodel 的构建通过")


if __name__ == "__main__":
    main(*sys.argv[1:])
