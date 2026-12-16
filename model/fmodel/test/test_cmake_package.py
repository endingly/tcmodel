"""核验平铺头文件注册、构建目录导出和可迁移安装包的消费者接口。"""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def run(*arguments, success=True):
    """执行独立消费者的配置、编译和运行，并保留失败诊断。"""
    result = subprocess.run(list(map(str, arguments)), text=True, capture_output=True)
    if success and result.returncode != 0:
        raise AssertionError(f"{arguments}\n{result.stdout}\n{result.stderr}")
    if not success and result.returncode == 0:
        raise AssertionError(f"本应失败的配置成功了：{arguments}")
    return result


def consumer(cmake, compiler, root, package_dir=None, source_dir=None, component="fmodel"):
    """通过导出包或 add_subdirectory 构建一个不手动配置 include 路径的消费者。"""
    source = root / "source"
    build = root / "build"
    source.mkdir(parents=True)
    setup = (f'add_subdirectory("{source_dir.as_posix()}" tcmodel-build)' if source_dir
             else f"find_package(tcmodel 0.1 CONFIG REQUIRED COMPONENTS {component})")
    (source / "CMakeLists.txt").write_text(
        'cmake_minimum_required(VERSION 3.24)\n'
        'project(consumer LANGUAGES CXX)\n'
        f'{setup}\n'
        'if(TARGET SystemC::systemc OR TARGET tcmodel::cmodel)\n'
        '  message(FATAL_ERROR "fmodel 消费者不应加载 SystemC 或 cmodel")\n'
        'endif()\n'
        'add_executable(consumer main.cpp)\n'
        'target_link_libraries(consumer PRIVATE tcmodel::fmodel)\n', encoding="utf-8")
    (source / "main.cpp").write_text(
        '#include <array>\n'
        '#include <tcmodel/fmodel/fmodel.hpp>\n'
        '#include <tcmodel/fmodel/tmem.hpp>\n'
        '/** @brief 核验消费者通过目标传播获得头文件路径及 C++20 要求。 */\n'
        'int main() {\n'
        '  std::array<tcmodel::Fp16Bits,128> a{}; a.fill(0x3c00);\n'
        '  tcmodel::TmemStorage tmem; (void)tmem.allocator.allocate(32, 1);\n'
        '  const auto result = tcmodel::evaluate_fp16({8,8,16},a,a,{},tcmodel::AccumulatorMode::overwrite);\n'
        '  return result == std::vector<tcmodel::Fp32Bits>(64, 0x41800000) ? 0 : 1;\n'
        '}\n', encoding="utf-8")
    arguments = [cmake, "-S", source, "-B", build, "-G", "Ninja",
                 f"-DCMAKE_CXX_COMPILER={compiler}", "-DCMAKE_BUILD_TYPE=Release",
                 "-DBUILD_TESTING=OFF", "-DTCMODEL_SOFTFLOAT_TESTS=OFF", "-DTCMODEL_BUILD_CMODEL=OFF",
                 "-DCMAKE_DISABLE_FIND_PACKAGE_SystemCLanguage=TRUE"]
    if package_dir:
        arguments.append(f"-Dtcmodel_DIR={package_dir}")
    if component != "fmodel":
        result = run(*arguments, success=False)
        assert component in result.stdout + result.stderr
        return
    run(*arguments)
    run(cmake, "--build", build, "--target", "consumer", "-j", "2")
    run(build / "consumer")


def main(cmake, binary_dir, compiler, libdir):
    """验证构建目录、带空格的迁移安装目录及嵌入子项目三种消费方式。"""
    binary = Path(binary_dir)
    source = Path(__file__).resolve().parents[3]
    assert (source / "model/fmodel/include/fmodel.hpp").is_file()
    assert not (source / "model/fmodel/include/tcmodel").exists()
    with tempfile.TemporaryDirectory(prefix="tcmodel-package-") as directory:
        root = Path(directory)
        consumer(cmake, compiler, root / "build-tree", package_dir=binary)
        prefix = root / "original-prefix"
        relocated = root / "relocated prefix"
        run(cmake, "--install", binary, "--prefix", prefix)
        shutil.move(prefix, relocated)
        header = relocated / "include/tcmodel/fmodel/fmodel.hpp"
        assert header.is_file() and not header.is_symlink()
        package_dir = relocated / libdir / "cmake/tcmodel"
        exports = "\n".join(path.read_text() for path in package_dir.glob("*.cmake"))
        assert str(source) not in exports and str(binary) not in exports
        assert "SoftFloat" not in exports
        consumer(cmake, compiler, root / "installed", package_dir=package_dir)
        consumer(cmake, compiler, root / "unsupported", package_dir=package_dir, component="missing")
        consumer(cmake, compiler, root / "subproject", source_dir=source)
    print("构建目录导出、安装迁移、组件错误及 add_subdirectory 消费者测试通过")


if __name__ == "__main__":
    main(*sys.argv[1:])
