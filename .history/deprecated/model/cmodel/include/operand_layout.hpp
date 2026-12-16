#pragma once
#include <cstddef>
/** @file operand_layout.hpp @brief 不增加容量的 FP16 操作数物理字布局。 */
namespace tcmodel {
/** @brief 行优先、完整 32 字块内异或，或 A 按 DP 宽度分 K 片紧凑存放。 */
enum class OperandLayout { row_major, xor32, k_slice };
/** @brief 仅适用于 row_major 和 xor32 的字级置换。不足 32 字的尾块保持原序，FP16 半字位置不变。 */
std::size_t operand_word_index(std::size_t word, std::size_t words, std::size_t width,
                               OperandLayout layout);
/** @brief 将逻辑 FP16 元素映射为物理字节地址。k_slice 下 A 传行长 K，B 传零。 */
std::size_t operand_element_address(std::size_t base, std::size_t element, std::size_t elements,
                                    std::size_t width, OperandLayout layout,
                                    std::size_t a_stride = 0);
}
