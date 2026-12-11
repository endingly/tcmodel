#include "tcmodel/fmodel/fmodel.hpp"

extern "C" {
#include <softfloat.h>
}

#include <array>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
/** @brief 参考库保留 NaN 载荷，将其规范化后再进行位比较。 */
std::uint32_t canonical(std::uint32_t bits) {
    return (bits & 0x7fffffffU) > 0x7f800000U ? tcmodel::canonical_nan : bits;
}

/** @brief 报告数值原语的具体不匹配输入。 */
void compare(std::uint32_t actual, std::uint32_t expected, const char* name,
              std::uint32_t a, std::uint32_t b = 0) {
    if (actual != canonical(expected)) {
        std::cerr << name << " a=" << std::hex << a << " b=" << b
                  << " actual=" << actual << " expected=" << canonical(expected) << '\n';
        throw std::runtime_error("SoftFloat 对照不匹配");
    }
}

/** @brief 对照一次 FP32 加法，参考库明确采用最近偶数舍入。 */
void addition(std::uint32_t a, std::uint32_t b) {
    compare(tcmodel::add_fp32(a, b), f32_add(float32_t{a}, float32_t{b}).v, "add", a, b);
}
}

/** @brief 穷举 FP16 转换，并对照边界和固定种子的随机加法、乘法。 */
int main() {
    try {
        softfloat_roundingMode = softfloat_round_near_even;
        softfloat_detectTininess = softfloat_tininess_afterRounding;
        for (std::uint32_t bits = 0; bits <= 0xffff; ++bits) {
            const auto half = static_cast<std::uint16_t>(bits);
            compare(tcmodel::fp16_to_fp32(half), f16_to_f32(float16_t{half}).v, "convert", half);
            const auto decoded = tcmodel::decode_fp16(half);
            if (decoded.bits != half || decoded.bit_width != 16 || decoded.sign != ((half & 0x8000) != 0)) {
                throw std::runtime_error("FP16 解码未保留原始字段");
            }
        }
        constexpr std::array<std::uint32_t, 30> boundary{
            0, 1, 2, 0x007ffffe, 0x007fffff, 0x00800000, 0x00800001,
            0x33800000, 0x3f000000, 0x3f7fffff, 0x3f800000, 0x3f800001,
            0x4b800000, 0x4b800001, 0x7f7ffffe, 0x7f7fffff, 0x7f800000,
            0x7f800001, 0x7fc00000, 0x80000000, 0x80000001, 0x807fffff,
            0x80800000, 0xbf800000, 0xcb800000, 0xff7fffff, 0xff800000,
            0xff800001, 0xffc00000, 0xffffffff};
        for (const auto a : boundary) for (const auto b : boundary) addition(a, b);
        std::mt19937 random(0x5eed);
        for (int i = 0; i < 500000; ++i) {
            const auto a = static_cast<std::uint32_t>(random());
            const auto b = static_cast<std::uint32_t>(random());
            addition(a, b);
            addition(a, a ^ 0x80000000U);
        }
        constexpr std::array<std::uint16_t, 18> halves{
            0, 1, 0x3ff, 0x400, 0x3bff, 0x3c00, 0x3c01, 0x7bff, 0x7c00,
            0x7c01, 0x7e00, 0x8000, 0x8001, 0x83ff, 0xbc00, 0xfbff, 0xfc00, 0xffff};
        const auto product = [](std::uint16_t a, std::uint16_t b) {
            const auto expected = f32_mul(f16_to_f32(float16_t{a}), f16_to_f32(float16_t{b}));
            compare(tcmodel::multiply_fp16(a, b).bits, expected.v, "multiply", a, b);
        };
        for (const auto a : halves) for (const auto b : halves) product(a, b);
        for (int i = 0; i < 100000; ++i) {
            const auto a = static_cast<std::uint16_t>(random());
            const auto b = static_cast<std::uint16_t>(random());
            product(a, b);
        }
        std::cout << "SoftFloat：65536 个转换、1000900 次加法、100324 次乘法通过\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
