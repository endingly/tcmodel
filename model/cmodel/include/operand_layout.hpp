#pragma once
#include <cstddef>
/** @file operand_layout.hpp @brief 不增加容量的 FP16 操作数物理字布局。 */
namespace tcmodel {
/** @brief 行优先打包或完整 32 字块内的异或置换。 */
enum class OperandLayout { row_major, xor32 };
/** @brief 计算物理字索引；不足 32 字的尾块保持原序，FP16 半字位置不变。 */
std::size_t operand_word_index(std::size_t word, std::size_t words, std::size_t width,
                               OperandLayout layout);
/** @brief 将逻辑 FP16 元素映射为物理字节地址，供初始化和读取共同使用。 */
std::size_t operand_element_address(std::size_t base, std::size_t element, std::size_t elements,
                                    std::size_t width, OperandLayout layout);
}
