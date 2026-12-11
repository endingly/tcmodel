#include "tcmodel/fmodel/fmodel.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

/** @brief 独立 Python 参考测试的批量驱动；每行输入一个运算并返回位编码。 */
int main() {
    try {
        std::string operation;
        while (std::cin >> operation) {
            if (operation == "dot") {
                std::size_t width{}, length{};
                tcmodel::Fp32Bits c{};
                std::cin >> std::dec >> width >> length >> std::hex >> c;
                if (length == 0 || length > 64) throw std::invalid_argument("测试长度无效");
                std::vector<tcmodel::Fp16Bits> a(length), b(length);
                unsigned bits{};
                for (auto& value : a) { std::cin >> bits; value = static_cast<tcmodel::Fp16Bits>(bits); }
                for (auto& value : b) { std::cin >> bits; value = static_cast<tcmodel::Fp16Bits>(bits); }
                const auto result = tcmodel::evaluate_dot(a, b, c, {width, false});
                std::cout << std::hex << result.exact << ' ' << result.structural << '\n';
            } else if (operation == "add") {
                tcmodel::Fp32Bits a{}, b{};
                std::cin >> std::hex >> a >> b;
                std::cout << std::hex << tcmodel::add_fp32(a, b) << '\n';
            } else throw std::invalid_argument("未知测试操作");
            if (!std::cin) throw std::invalid_argument("测试输入截断");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
