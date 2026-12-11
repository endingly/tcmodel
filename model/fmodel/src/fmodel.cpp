#include "tcmodel/fmodel/fmodel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <utility>

namespace tcmodel {
namespace {

constexpr Fp32Bits sign_mask = 0x80000000U;
constexpr Fp32Bits positive_infinity = 0x7f800000U;

/** @brief 以 2^-149 为单位的 320 位无符号整数，仅提供精确累加所需的操作。
 *  @note 最大有限 FP32 的最高有效位为第 276 位；64 个 FP16 乘积不会耗尽余量。
 */
struct Magnitude {
    std::array<std::uint64_t, 5> words{}; ///< 低位在前的五个 64 位字。

    /** @brief 将最多 32 位的整数尾数放入指定二进制位置。 */
    static Magnitude term(std::uint32_t significand, int exponent) {
        Magnitude result;
        const auto shift = static_cast<unsigned>(exponent + 149);
        const auto word = shift / 64;
        const auto offset = shift % 64;
        result.words[word] = static_cast<std::uint64_t>(significand) << offset;
        if (offset != 0 && word + 1 < result.words.size()) {
            result.words[word + 1] = static_cast<std::uint64_t>(significand) >> (64 - offset);
        }
        return result;
    }

    /** @brief 判断整数是否为零。 */
    bool zero() const {
        return std::all_of(words.begin(), words.end(), [](auto word) { return word == 0; });
    }

    /** @brief 比较两个整数的大小。 */
    int compare(const Magnitude& other) const {
        for (std::size_t i = words.size(); i-- > 0;) {
            if (words[i] != other.words[i]) return words[i] > other.words[i] ? 1 : -1;
        }
        return 0;
    }

    /** @brief 精确相加；调用者保证结果可被 320 位容纳。 */
    void add(const Magnitude& other) {
        bool carry = false;
        for (std::size_t i = 0; i < words.size(); ++i) {
            const auto sum = words[i] + other.words[i];
            const bool first_carry = sum < words[i];
            const auto result = sum + static_cast<std::uint64_t>(carry);
            carry = first_carry || result < sum;
            words[i] = result;
        }
    }

    /** @brief 精确相减；调用者保证当前值不小于减数。 */
    void subtract(const Magnitude& other) {
        bool borrow = false;
        for (std::size_t i = 0; i < words.size(); ++i) {
            const auto difference = words[i] - other.words[i];
            const bool first_borrow = words[i] < other.words[i];
            const auto result = difference - static_cast<std::uint64_t>(borrow);
            borrow = first_borrow || difference < static_cast<std::uint64_t>(borrow);
            words[i] = result;
        }
    }

    /** @brief 返回最高有效位下标；零值返回 -1。 */
    int highest_bit() const {
        for (std::size_t i = words.size(); i-- > 0;) {
            if (words[i] != 0) {
                return static_cast<int>(i * 64 + 63) - std::countl_zero(words[i]);
            }
        }
        return -1;
    }

    /** @brief 读取某一位。 */
    bool bit(unsigned index) const {
        return ((words[index / 64] >> (index % 64)) & 1U) != 0;
    }

    /** @brief 判断低 count 位是否包含非零位，用于舍入粘滞位。 */
    bool any_below(unsigned count) const {
        for (unsigned i = 0; i < count / 64; ++i) {
            if (words[i] != 0) return true;
        }
        const auto remainder = count % 64;
        return remainder != 0 && (words[count / 64] & ((std::uint64_t{1} << remainder) - 1)) != 0;
    }

    /** @brief 右移后提取低 32 位；调用者保证需要的尾数位均在此范围内。 */
    std::uint32_t shifted(unsigned shift) const {
        const auto word = shift / 64;
        const auto offset = shift % 64;
        auto value = words[word] >> offset;
        if (offset != 0 && word + 1 < words.size()) value |= words[word + 1] << (64 - offset);
        return static_cast<std::uint32_t>(value);
    }
};

/** @brief 符号与幅度分离的精确整数累加器。 */
struct SignedMagnitude {
    Magnitude magnitude; ///< 当前精确和的绝对值。
    bool sign{}; ///< 非零精确和的符号。

    /** @brief 加入一个带符号的完整整数项。 */
    void add(const Magnitude& value, bool negative) {
        if (negative == sign) {
            magnitude.add(value);
        } else if (magnitude.compare(value) >= 0) {
            magnitude.subtract(value);
        } else {
            auto next = value;
            next.subtract(magnitude);
            magnitude = next;
            sign = negative;
        }
        if (magnitude.zero()) sign = false;
    }
};

/** @brief 对精确整数执行一次 FP32 最近偶数舍入；非规格化结果直接精确编码。 */
Fp32Bits round_fp32(const SignedMagnitude& value, bool negative_zero = false) {
    int highest = value.magnitude.highest_bit();
    if (highest < 0) return negative_zero ? sign_mask : 0;
    const auto sign = value.sign ? sign_mask : 0;
    if (highest < 23) return sign | value.magnitude.shifted(0);
    const auto shift = static_cast<unsigned>(highest - 23);
    auto significand = value.magnitude.shifted(shift);
    if (shift != 0 && value.magnitude.bit(shift - 1)
        && (value.magnitude.any_below(shift - 1) || (significand & 1U) != 0)) {
        ++significand;
        if (significand == 0x1000000U) {
            significand >>= 1;
            ++highest;
        }
    }
    const auto exponent = static_cast<unsigned>(highest - 22);
    if (exponent >= 255) return sign | positive_infinity;
    return sign | (exponent << 23) | (significand & 0x7fffffU);
}

/** @brief 识别 NaN 并统一编码，不改变其他数值的位模式。 */
Fp32Bits canonicalize(Fp32Bits bits) {
    return (bits & 0x7fffffffU) > positive_infinity ? canonical_nan : bits;
}

/** @brief 根据有限数的整数尾数与指数生成 FP32 编码。 */
Fp32Bits encode_finite(std::uint32_t significand, int exponent, bool sign) {
    SignedMagnitude value;
    value.add(Magnitude::term(significand, exponent), sign);
    return round_fp32(value, sign && significand == 0);
}

/** @brief 检查首版支持的 DP 分组宽度。 */
void validate_width(std::size_t width) {
    if (width != 4 && width != 8 && width != 16) {
        throw std::invalid_argument("DP 宽度必须为 4、8 或 16");
    }
}

/** @brief 为一次结构计算收集按拓扑顺序排列的追踪节点。 */
struct TraceBuilder {
    std::vector<TraceNode>* nodes{}; ///< 空指针表示关闭追踪。
    Coordinate coordinate{}; ///< 当前输出坐标。

    /** @brief 添加一个节点并返回其编号；关闭追踪时返回零。 */
    std::size_t append(TraceNode node) const {
        if (nodes == nullptr) return 0;
        node.id = nodes->size();
        node.coordinate = coordinate;
        nodes->push_back(std::move(node));
        return nodes->back().id;
    }

    /** @brief 记录保留原始编码的解码节点。 */
    std::size_t decode(const DecodedFloat& value, Stage stage,
                       std::optional<std::size_t> k = std::nullopt,
                       std::optional<std::size_t> group = std::nullopt) const {
        TraceNode node;
        node.stage = stage;
        node.operation = Operation::decode;
        node.k_index = k;
        node.group = group;
        node.inputs = {{value.bits, value.bit_width}};
        node.output = {value.bits, value.bit_width};
        node.decoded = value;
        return append(std::move(node));
    }
};

/** @brief 归约树中的有效数据或无效补齐项。 */
struct Cell {
    bool valid{}; ///< 补齐项为假，不参与任何浮点运算。
    Fp32Bits bits{}; ///< 有效节点的 FP32 编码。
    std::size_t id{}; ///< 对应的追踪节点编号。
};

/** @brief 记录加法或无效输入旁路；旁路保持唯一有效操作数的位模式。 */
Cell combine(Cell a, Cell b, const TraceBuilder& trace, Stage stage,
             std::optional<std::size_t> group, std::size_t level) {
    if (!a.valid && !b.valid) return {};
    TraceNode node;
    node.stage = stage;
    node.group = group;
    node.level = level;
    node.operation = a.valid && b.valid ? Operation::add : Operation::forward;
    for (const auto input : {a, b}) {
        if (input.valid) {
            node.parents.push_back(input.id);
            node.inputs.push_back({input.bits, 32});
        }
    }
    const auto bits = a.valid && b.valid ? add_fp32(a.bits, b.bits) : (a.valid ? a.bits : b.bits);
    node.output = {bits, 32};
    return {true, bits, trace.append(std::move(node))};
}

/** @brief 执行固定宽度的相邻配对平衡树；缺失输入以无效项补齐。 */
Cell reduce_cells(std::vector<Cell> cells, std::size_t width, const TraceBuilder& trace,
                  Stage stage, std::optional<std::size_t> group = std::nullopt) {
    cells.resize(width);
    if (width == 1) return combine(cells[0], {}, trace, stage, group, 0);
    for (std::size_t level = 0; cells.size() > 1; ++level) {
        std::vector<Cell> next;
        next.reserve(cells.size() / 2);
        for (std::size_t i = 0; i < cells.size(); i += 2) {
            next.push_back(combine(cells[i], cells[i + 1], trace, stage, group, level));
        }
        cells = std::move(next);
    }
    return cells.front();
}

/** @brief 精确累加乘积及 C，特殊值规则独立于归约树的分组方式。 */
Fp32Bits exact_sum(std::span<const Product> products, Fp32Bits c) {
    SignedMagnitude value;
    bool nan = false;
    bool positive_inf = false;
    bool negative_inf = false;
    bool all_negative_zero = true;
    const auto add = [&](FloatClass classification, bool sign, std::uint32_t significand, int exponent) {
        if (classification == FloatClass::nan) nan = true;
        else if (classification == FloatClass::infinity) {
            (sign ? negative_inf : positive_inf) = true;
        } else {
            value.add(Magnitude::term(significand, exponent), sign);
        }
        all_negative_zero = all_negative_zero && classification == FloatClass::zero && sign;
    };
    for (const auto& product : products) {
        add(product.classification, product.sign, product.significand, product.exponent);
    }
    const auto decoded = decode_fp32(c);
    add(decoded.classification, decoded.sign, decoded.significand, decoded.exponent);
    if (nan || (positive_inf && negative_inf)) return canonical_nan;
    if (positive_inf || negative_inf) return positive_infinity | (negative_inf ? sign_mask : 0);
    return round_fp32(value, all_negative_zero);
}

/** @brief 实现一个输出元素的点积，矩阵包装层仅额外提供追踪坐标。 */
DotResult dot_impl(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                   Fp32Bits c, DotConfig config, Coordinate coordinate) {
    validate_width(config.dp_width);
    if (a.empty() || a.size() > 64 || a.size() != b.size()) {
        throw std::invalid_argument("点积输入必须等长，且长度为 1～64");
    }
    DotResult result;
    TraceBuilder trace{config.trace ? &result.trace : nullptr, coordinate};
    std::vector<std::size_t> a_ids(a.size()), b_ids(b.size());
    for (std::size_t k = 0; k < a.size(); ++k) {
        a_ids[k] = trace.decode(decode_fp16(a[k]), Stage::decode_a, k, k / config.dp_width);
        b_ids[k] = trace.decode(decode_fp16(b[k]), Stage::decode_b, k, k / config.dp_width);
    }
    const auto c_id = trace.decode(decode_fp32(c), Stage::decode_c);
    std::vector<Product> products;
    std::vector<Cell> leaves;
    products.reserve(a.size());
    leaves.reserve(a.size());
    for (std::size_t k = 0; k < a.size(); ++k) {
        const auto product = multiply_fp16(a[k], b[k]);
        products.push_back(product);
        TraceNode node;
        node.stage = Stage::multiply;
        node.operation = Operation::multiply;
        node.k_index = k;
        node.group = k / config.dp_width;
        node.parents = {a_ids[k], b_ids[k]};
        node.inputs = {{a[k], 16}, {b[k], 16}};
        node.output = {product.bits, 32};
        node.product = product;
        leaves.push_back({true, product.bits, trace.append(std::move(node))});
    }
    std::vector<Cell> partials;
    for (std::size_t start = 0; start < leaves.size(); start += config.dp_width) {
        const auto end = std::min(start + config.dp_width, leaves.size());
        std::vector<Cell> group(leaves.begin() + static_cast<std::ptrdiff_t>(start),
                                leaves.begin() + static_cast<std::ptrdiff_t>(end));
        partials.push_back(reduce_cells(std::move(group), config.dp_width, trace,
                                        Stage::reduce_dp, start / config.dp_width));
    }
    const auto partial_width = std::bit_ceil(partials.size());
    const auto root = reduce_cells(std::move(partials), partial_width, trace, Stage::reduce_partials);
    const auto final = combine(root, {true, c, c_id}, trace, Stage::accumulate, std::nullopt, 0);
    result.structural = final.bits;
    result.exact = exact_sum(products, c);
    return result;
}

}

DecodedFloat decode_fp16(Fp16Bits bits) {
    DecodedFloat value;
    value.bits = bits;
    value.bit_width = 16;
    value.sign = (bits & 0x8000U) != 0;
    const auto exponent = (bits >> 10) & 0x1fU;
    const auto fraction = bits & 0x3ffU;
    if (exponent == 31) value.classification = fraction != 0 ? FloatClass::nan : FloatClass::infinity;
    else {
        value.significand = exponent != 0 ? 0x400U | fraction : fraction;
        value.exponent = exponent != 0 ? static_cast<int>(exponent) - 25 : -24;
        value.classification = exponent != 0 ? FloatClass::normal
            : (fraction != 0 ? FloatClass::subnormal : FloatClass::zero);
    }
    return value;
}

DecodedFloat decode_fp32(Fp32Bits bits) {
    DecodedFloat value;
    value.bits = bits;
    value.bit_width = 32;
    value.sign = (bits & sign_mask) != 0;
    const auto exponent = (bits >> 23) & 0xffU;
    const auto fraction = bits & 0x7fffffU;
    if (exponent == 255) value.classification = fraction != 0 ? FloatClass::nan : FloatClass::infinity;
    else {
        value.significand = exponent != 0 ? 0x800000U | fraction : fraction;
        value.exponent = exponent != 0 ? static_cast<int>(exponent) - 150 : -149;
        value.classification = exponent != 0 ? FloatClass::normal
            : (fraction != 0 ? FloatClass::subnormal : FloatClass::zero);
    }
    return value;
}

Fp32Bits fp16_to_fp32(Fp16Bits bits) {
    const auto value = decode_fp16(bits);
    if (value.classification == FloatClass::nan) return canonical_nan;
    if (value.classification == FloatClass::infinity) return positive_infinity | (value.sign ? sign_mask : 0);
    return encode_finite(value.significand, value.exponent, value.sign);
}

Product multiply_fp16(Fp16Bits a, Fp16Bits b) {
    const auto left = decode_fp16(a);
    const auto right = decode_fp16(b);
    Product result;
    result.sign = left.sign != right.sign;
    const bool left_inf = left.classification == FloatClass::infinity;
    const bool right_inf = right.classification == FloatClass::infinity;
    if (left.classification == FloatClass::nan || right.classification == FloatClass::nan
        || (left_inf && right.classification == FloatClass::zero)
        || (right_inf && left.classification == FloatClass::zero)) {
        result.classification = FloatClass::nan;
        result.bits = canonical_nan;
    } else if (left_inf || right_inf) {
        result.classification = FloatClass::infinity;
        result.bits = positive_infinity | (result.sign ? sign_mask : 0);
    } else {
        result.significand = left.significand * right.significand;
        result.exponent = left.exponent + right.exponent;
        result.classification = result.significand != 0 ? FloatClass::normal : FloatClass::zero;
        result.bits = encode_finite(result.significand, result.exponent, result.sign);
    }
    return result;
}

Fp32Bits add_fp32(Fp32Bits a, Fp32Bits b) {
    const auto left = decode_fp32(a);
    const auto right = decode_fp32(b);
    if (left.classification == FloatClass::nan || right.classification == FloatClass::nan) return canonical_nan;
    if (left.classification == FloatClass::infinity || right.classification == FloatClass::infinity) {
        if (left.classification == FloatClass::infinity && right.classification == FloatClass::infinity
            && left.sign != right.sign) return canonical_nan;
        return left.classification == FloatClass::infinity ? a : b;
    }
    SignedMagnitude value;
    value.add(Magnitude::term(left.significand, left.exponent), left.sign);
    value.add(Magnitude::term(right.significand, right.exponent), right.sign);
    return round_fp32(value, left.classification == FloatClass::zero && left.sign
                             && right.classification == FloatClass::zero && right.sign);
}

Fp32Bits reduce_fp32(std::span<const Fp32Bits> values) {
    if (values.empty() || values.size() > 64) throw std::invalid_argument("归约长度必须为 1～64");
    std::vector<Cell> cells;
    for (const auto value : values) cells.push_back({true, canonicalize(value), 0});
    return reduce_cells(std::move(cells), std::bit_ceil(values.size()), {}, Stage::reduce_dp).bits;
}

DotResult evaluate_dot(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                       Fp32Bits c, DotConfig config) {
    return dot_impl(a, b, c, config, {});
}

MmaResult evaluate_mma(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                       std::span<const Fp32Bits> c, MmaConfig config) {
    const auto [m, n, k] = config.shape;
    validate_width(config.dp_width);
    if (m == 0 || m > 16 || n == 0 || n > 8 || k == 0 || k > 64) {
        throw std::invalid_argument("MMA 尺寸要求 1≤M≤16、1≤N≤8、1≤K≤64");
    }
    if (a.size() != m * k || b.size() != k * n || c.size() != m * n) {
        throw std::invalid_argument("矩阵输入数量与 Shape 不匹配");
    }
    if (config.trace_element && (config.trace_element->row >= m || config.trace_element->column >= n)) {
        throw std::invalid_argument("追踪坐标超出输出矩阵范围");
    }
    MmaResult result{config.shape, std::vector<Fp32Bits>(m * n), std::vector<Fp32Bits>(m * n), {}};
    std::vector<Fp16Bits> column(k);
    for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
            for (std::size_t index = 0; index < k; ++index) column[index] = b[index * n + col];
            const bool tracing = config.trace_element && config.trace_element->row == row
                && config.trace_element->column == col;
            auto dot = dot_impl(a.subspan(row * k, k), column, c[row * n + col],
                                 {config.dp_width, tracing}, {row, col});
            result.exact[row * n + col] = dot.exact;
            result.structural[row * n + col] = dot.structural;
            if (tracing) result.trace = std::move(dot.trace);
        }
    }
    return result;
}

const char* stage_name(Stage stage) {
    switch (stage) {
        case Stage::decode_a: return "decode_a";
        case Stage::decode_b: return "decode_b";
        case Stage::decode_c: return "decode_c";
        case Stage::multiply: return "multiply";
        case Stage::reduce_dp: return "reduce_dp";
        case Stage::reduce_partials: return "reduce_partials";
        case Stage::accumulate: return "accumulate";
    }
    return "unknown";
}

const char* operation_name(Operation operation) {
    switch (operation) {
        case Operation::decode: return "decode";
        case Operation::multiply: return "multiply";
        case Operation::add: return "add";
        case Operation::forward: return "forward";
    }
    return "unknown";
}

const char* class_name(FloatClass classification) {
    switch (classification) {
        case FloatClass::zero: return "zero";
        case FloatClass::subnormal: return "subnormal";
        case FloatClass::normal: return "normal";
        case FloatClass::infinity: return "infinity";
        case FloatClass::nan: return "nan";
    }
    return "unknown";
}

}
