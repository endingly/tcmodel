#include "tcmodel/fmodel/fmodel.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

/** @brief 独立 Python 参考测试的批量驱动；每行输入一个运算并返回位编码。 */
int main() {
  try {
    std::string operation;
    while (std::cin >> operation) {
      if (operation == "dot" || operation == "policies" || operation == "windows" ||
          operation == "widths" || operation == "deferred") {
        std::size_t       width{}, length{};
        tcmodel::Fp32Bits c{};
        std::cin >> std::dec >> width >> length >> std::hex >> c;
        if (length == 0 || length > 64)
          throw std::invalid_argument("测试长度无效");
        std::vector<tcmodel::Fp16Bits> a(length), b(length);
        unsigned                       bits{};
        for (auto& value : a) {
          std::cin >> bits;
          value = static_cast<tcmodel::Fp16Bits>(bits);
        }
        for (auto& value : b) {
          std::cin >> bits;
          value = static_cast<tcmodel::Fp16Bits>(bits);
        }
        const auto result = tcmodel::evaluate_dot(a, b, c, {width, false});
        std::cout << std::hex << result.exact;
        if (operation == "widths") {
          for (unsigned g = 0; g <= 8; ++g)
            std::cout << ' '
                      << tcmodel::evaluate_dot(
                             a, b, c,
                             {width,
                              false,
                              {tcmodel::DpReduction::raw, g, 27, tcmodel::AlignRounding::rtz}})
                             .structural;
        } else if (operation == "windows" || operation == "deferred") {
          using namespace tcmodel;
          auto emit = [&](ReductionPolicy policy) {
            std::cout << ' ' << evaluate_dot(a, b, c, {width, false, policy}).structural;
          };
          if (operation == "deferred") {
            emit({DpReduction::raw, 4});
            emit({DpReduction::fixed, 0});
            emit({DpReduction::deferred, 4});
          } else {
            emit({DpReduction::fixed, 8});
            emit({DpReduction::shared, 8});
            for (unsigned w : {25U, 27U, 30U})
              for (auto rounding : {AlignRounding::rtz, AlignRounding::rne})
                emit({DpReduction::raw, 8, w, rounding});
          }
        } else
          std::cout << ' ' << result.structural;
        if (operation == "policies") {
          if (width != 8)
            throw std::invalid_argument("策略比较需要 DP8");
          for (auto mode : {tcmodel::DpReduction::tree, tcmodel::DpReduction::shared,
                            tcmodel::DpReduction::fixed})
            for (unsigned g : {0U, 8U, 16U})
              if (mode != tcmodel::DpReduction::tree || g)
                std::cout << ' '
                          << tcmodel::evaluate_dot(a, b, c, {8, false, {mode, g}}).structural;
        }
        std::cout << '\n';
      } else if (operation == "normalize_fixed") {
        unsigned      width{}, guard{};
        std::uint64_t low{};
        std::uint32_t high{};
        std::cin >> std::dec >> width >> guard >> std::hex >> high >> low;
        std::cout << std::hex << tcmodel::normalize_fixed_sum(low, high, width, guard) << '\n';
      } else if (operation == "add") {
        tcmodel::Fp32Bits a{}, b{};
        std::cin >> std::hex >> a >> b;
        std::cout << std::hex << tcmodel::add_fp32(a, b) << '\n';
      } else
        throw std::invalid_argument("未知测试操作");
      if (!std::cin)
        throw std::invalid_argument("测试输入截断");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
