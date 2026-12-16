#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <tcmodel/cmodel/operand_layout.hpp>
namespace tcmodel {
std::size_t operand_word_index(std::size_t word, std::size_t words, std::size_t width,
                               OperandLayout layout) {
  if (word >= words || (width != 4 && width != 8 && width != 16) ||
      (layout != OperandLayout::row_major && layout != OperandLayout::xor32))
    throw std::invalid_argument("操作数布局索引、宽度或模式无效");
  const auto block = word / 32;
  if (layout == OperandLayout::row_major || words - block * 32 < 32)
    return word;
  const auto shift = std::countr_zero(width / 2);
  return block * 32 + ((word % 32) ^ ((block << shift) & 31));
}
std::size_t operand_element_address(std::size_t base, std::size_t element, std::size_t elements,
                                    std::size_t width, OperandLayout layout, std::size_t a_stride) {
  if (element >= elements || base % 4 ||
      elements > (std::numeric_limits<std::size_t>::max() - 7) / 2 ||
      base > std::numeric_limits<std::size_t>::max() - 4 * ((elements + 1) / 2))
    throw std::invalid_argument("操作数元素地址越界或溢出");
  if (layout == OperandLayout::k_slice) {
    if (width != 4 && width != 8 && width != 16)
      throw std::invalid_argument("K 分片宽度无效");
    if (!a_stride)
      return base + 2 * element;
    if (elements % a_stride)
      throw std::invalid_argument("A 行长与元素总数不匹配");
    // 每片先按行、再按有效 lane 存放。尾片半字紧排，片间无需填充。
    const auto row = element / a_stride, k = element % a_stride;
    const auto start = k - k % width, lanes = std::min(width, a_stride - start);
    return base + 2 * (start * (elements / a_stride) + row * lanes + k % width);
  }
  return base + 4 * operand_word_index(element / 2, (elements + 1) / 2, width, layout) +
         2 * (element % 2);
}
}
