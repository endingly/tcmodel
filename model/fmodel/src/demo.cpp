#include "tcmodel/fmodel/fmodel.hpp"

#include <array>
#include <bit>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace tcmodel;

/** @brief 生成固定位宽的十六进制编码文本。 */
std::string hex(std::uint32_t bits, unsigned width = 32) {
    std::ostringstream stream;
    stream << "0x" << std::hex << std::setfill('0') << std::setw(static_cast<int>(width / 4)) << bits;
    return stream.str();
}

/** @brief 严格解析无符号十进制配置值。 */
std::size_t size_value(std::string_view text) {
    std::size_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument("无效的十进制参数：" + std::string(text));
    }
    return value;
}

/** @brief 从输入文件读取一个限定位宽的十六进制编码。 */
std::uint32_t read_bits(std::istream& input, unsigned width) {
    std::string token;
    if (!(input >> token)) throw std::invalid_argument("输入文件中的矩阵元素不足");
    std::string_view text = token;
    if (text.starts_with("0x") || text.starts_with("0X")) text.remove_prefix(2);
    std::uint32_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (text.empty() || error != std::errc{} || end != text.data() + text.size()
        || (width == 16 && value > 0xffffU)) {
        throw std::invalid_argument("无效或超出位宽的十六进制编码：" + token);
    }
    return value;
}

/** @brief 输出可直接用于独立数值验证的 JSON 位编码值。 */
void json_value(BitValue value) {
    std::cout << "{\"bits\":\"" << hex(value.bits, value.bit_width)
              << "\",\"bit_width\":" << value.bit_width << '}';
}

/** @brief 将一个结构计算节点导出为 JSON，保留拓扑及解码字段。 */
void json_node(const TraceNode& node) {
    std::cout << "{\"id\":" << node.id << ",\"stage\":\"" << stage_name(node.stage)
              << "\",\"operation\":\"" << operation_name(node.operation)
              << "\",\"coordinate\":[" << node.coordinate.row << ',' << node.coordinate.column
              << "],\"k_index\":";
    if (node.k_index) std::cout << *node.k_index; else std::cout << "null";
    std::cout << ",\"group\":";
    if (node.group) std::cout << *node.group; else std::cout << "null";
    std::cout << ",\"level\":" << node.level << ",\"parents\":[";
    for (std::size_t i = 0; i < node.parents.size(); ++i) {
        if (i != 0) std::cout << ',';
        std::cout << node.parents[i];
    }
    std::cout << "],\"inputs\":[";
    for (std::size_t i = 0; i < node.inputs.size(); ++i) {
        if (i != 0) std::cout << ',';
        json_value(node.inputs[i]);
    }
    std::cout << "],\"output\":";
    json_value(node.output);
    if (node.decoded) {
        const auto& value = *node.decoded;
        std::cout << ",\"decoded\":{\"sign\":" << (value.sign ? "true" : "false")
                  << ",\"classification\":\"" << class_name(value.classification)
                  << "\",\"significand\":" << value.significand
                  << ",\"exponent\":" << value.exponent << '}';
    }
    if (node.product) {
        const auto& value = *node.product;
        std::cout << ",\"product\":{\"sign\":" << (value.sign ? "true" : "false")
                  << ",\"classification\":\"" << class_name(value.classification)
                  << "\",\"significand\":" << value.significand
                  << ",\"exponent\":" << value.exponent << '}';
    }
    std::cout << '}';
}

/** @brief 输出两条路径的矩阵编码及可选阶段追踪。 */
void print_json(const MmaResult& result, std::size_t width) {
    std::cout << "{\"shape\":{\"m\":" << result.shape.m << ",\"n\":" << result.shape.n
              << ",\"k\":" << result.shape.k << "},\"dp_width\":" << width;
    for (const auto exact : {true, false}) {
        std::cout << (exact ? ",\"exact\":[" : ",\"structural\":[");
        const auto& values = exact ? result.exact : result.structural;
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i != 0) std::cout << ',';
            std::cout << '"' << hex(values[i]) << '"';
        }
        std::cout << ']';
    }
    std::cout << ",\"trace\":[";
    for (std::size_t i = 0; i < result.trace.size(); ++i) {
        if (i != 0) std::cout << ',';
        json_node(result.trace[i]);
    }
    std::cout << "]}\n";
}

/** @brief 输出中文结果比较及可逐级阅读的追踪。 */
void print_text(const MmaResult& result, std::size_t width) {
    std::cout << "MMA m" << result.shape.m << 'n' << result.shape.n << 'k' << result.shape.k
              << "，DP" << width << "，RNE，保留非规格化数\n";
    std::size_t different = 0;
    for (std::size_t row = 0; row < result.shape.m; ++row) {
        for (std::size_t col = 0; col < result.shape.n; ++col) {
            const auto index = row * result.shape.n + col;
            different += result.exact[index] != result.structural[index] ? 1 : 0;
            std::cout << "D[" << row << ',' << col << "] 精确=" << hex(result.exact[index])
                      << " (" << std::bit_cast<float>(result.exact[index]) << ") 结构="
                      << hex(result.structural[index]) << " ("
                      << std::bit_cast<float>(result.structural[index]) << ")\n";
        }
    }
    std::cout << "位编码不同的输出元素：" << different << '/' << result.exact.size() << '\n';
    if (!result.trace.empty()) {
        const auto coordinate = result.trace.front().coordinate;
        std::cout << "阶段追踪 D[" << coordinate.row << ',' << coordinate.column << "]：\n";
    }
    for (const auto& node : result.trace) {
        std::cout << '#' << node.id << ' ' << stage_name(node.stage) << '/' << operation_name(node.operation);
        if (node.k_index) std::cout << " k=" << *node.k_index;
        if (node.group) std::cout << " group=" << *node.group;
        std::cout << " level=" << node.level << " parents=[";
        for (std::size_t i = 0; i < node.parents.size(); ++i) {
            if (i != 0) std::cout << ',';
            std::cout << node.parents[i];
        }
        std::cout << "] ";
        for (const auto input : node.inputs) std::cout << hex(input.bits, input.bit_width) << ' ';
        std::cout << "-> " << hex(node.output.bits, node.output.bit_width);
        if (node.decoded) {
            const auto& value = *node.decoded;
            std::cout << " sign=" << value.sign << " class=" << class_name(value.classification)
                      << " significand=" << value.significand << " exponent=" << value.exponent;
        }
        if (node.product) {
            const auto& value = *node.product;
            std::cout << " sign=" << value.sign << " class=" << class_name(value.classification)
                      << " significand=" << value.significand << " exponent=" << value.exponent;
        }
        std::cout << '\n';
    }
}

}

/** @brief 命令行示例入口；输入错误返回 2，成功返回 0。 */
int main(int argc, char** argv) {
    try {
        tcmodel::MmaConfig config;
        config.trace_element = tcmodel::Coordinate{0, 0};
        std::string input_path;
        bool json = false;
        for (int index = 1; index < argc; ++index) {
            const std::string_view option = argv[index];
            const auto argument = [&]() -> std::string_view {
                if (++index >= argc) throw std::invalid_argument("参数缺少取值：" + std::string(option));
                return argv[index];
            };
            if (option == "--m") config.shape.m = size_value(argument());
            else if (option == "--n") config.shape.n = size_value(argument());
            else if (option == "--k") config.shape.k = size_value(argument());
            else if (option == "--dp") config.dp_width = size_value(argument());
            else if (option == "--trace") {
                const auto row = size_value(argument());
                const auto col = size_value(argument());
                config.trace_element = tcmodel::Coordinate{row, col};
            } else if (option == "--no-trace") config.trace_element.reset();
            else if (option == "--input") input_path = argument();
            else if (option == "--json") json = true;
            else if (option == "--help") {
                std::cout << "用法：tcmodel_demo [--m M] [--n N] [--k K] [--dp 4|8|16]\n"
                             "                  [--trace 行 列 | --no-trace] [--input 文件] [--json]\n"
                             "输入文件依次包含行优先的 A、B、C 十六进制位编码，以空白分隔。\n"
                             "默认使用 m16n8k16 和抵消示例，追踪 D[0,0]。\n";
                return 0;
            } else throw std::invalid_argument("未知参数：" + std::string(option));
        }
        const auto [m, n, k] = config.shape;
        if (m == 0 || m > 16 || n == 0 || n > 8 || k == 0 || k > 64) {
            throw std::invalid_argument("MMA 尺寸要求 1≤M≤16、1≤N≤8、1≤K≤64");
        }
        if (config.dp_width != 4 && config.dp_width != 8 && config.dp_width != 16) {
            throw std::invalid_argument("DP 宽度必须为 4、8 或 16");
        }
        std::vector<tcmodel::Fp16Bits> a(m * k), b(k * n);
        std::vector<tcmodel::Fp32Bits> c(m * n, 0);
        if (!input_path.empty()) {
            std::ifstream input(input_path);
            if (!input) throw std::invalid_argument("无法打开输入文件：" + input_path);
            for (auto& value : a) value = static_cast<tcmodel::Fp16Bits>(read_bits(input, 16));
            for (auto& value : b) value = static_cast<tcmodel::Fp16Bits>(read_bits(input, 16));
            for (auto& value : c) value = read_bits(input, 32);
            std::string extra;
            if (input >> extra) throw std::invalid_argument("输入文件包含多余矩阵元素");
        } else {
            constexpr std::array<tcmodel::Fp16Bits, 4> a_pattern{0x6c00, 0x3c00, 0xec00, 0x3c00};
            constexpr std::array<tcmodel::Fp16Bits, 4> b_pattern{0x6c00, 0x3c00, 0x6c00, 0x3c00};
            for (std::size_t row = 0; row < m; ++row) {
                for (std::size_t index = 0; index < k; ++index) a[row * k + index] = a_pattern[index % 4];
            }
            for (std::size_t index = 0; index < k; ++index) {
                for (std::size_t col = 0; col < n; ++col) b[index * n + col] = b_pattern[index % 4];
            }
        }
        const auto result = tcmodel::evaluate_mma(a, b, c, config);
        if (json) print_json(result, config.dp_width); else print_text(result, config.dp_width);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "错误：" << error.what() << '\n';
        return 2;
    }
}
