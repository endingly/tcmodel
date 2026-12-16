#include "tcmodel/fmodel/fmodel.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>
#include <utility>

namespace tcmodel {
namespace {

constexpr Fp32Bits sign_mask         = 0x80000000U;
constexpr Fp32Bits positive_infinity = 0x7f800000U;

/** @brief 以 2^-149 为单位的 320 位无符号整数，仅提供精确累加所需的操作。
 *  @note 最大有限 FP32 的最高有效位为第 276 位；64 个 FP16 乘积不会耗尽余量。
 */
struct Magnitude {
  std::array<std::uint64_t, 5> words{};  ///< 低位在前的五个 64 位字。

  /** @brief 将最多 64 位的整数尾数放入指定二进制位置。 */
  static Magnitude term(std::uint64_t significand, int exponent) {
    Magnitude  result;
    const auto shift   = static_cast<unsigned>(exponent + 149);
    const auto word    = shift / 64;
    const auto offset  = shift % 64;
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
      if (words[i] != other.words[i])
        return words[i] > other.words[i] ? 1 : -1;
    }
    return 0;
  }

  /** @brief 精确相加；调用者保证结果可被 320 位容纳。 */
  void add(const Magnitude& other) {
    bool carry = false;
    for (std::size_t i = 0; i < words.size(); ++i) {
      const auto sum         = words[i] + other.words[i];
      const bool first_carry = sum < words[i];
      const auto result      = sum + static_cast<std::uint64_t>(carry);
      carry                  = first_carry || result < sum;
      words[i]               = result;
    }
  }

  /** @brief 精确相减；调用者保证当前值不小于减数。 */
  void subtract(const Magnitude& other) {
    bool borrow = false;
    for (std::size_t i = 0; i < words.size(); ++i) {
      const auto difference   = words[i] - other.words[i];
      const bool first_borrow = words[i] < other.words[i];
      const auto result       = difference - static_cast<std::uint64_t>(borrow);
      borrow                  = first_borrow || difference < static_cast<std::uint64_t>(borrow);
      words[i]                = result;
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
  bool bit(unsigned index) const { return ((words[index / 64] >> (index % 64)) & 1U) != 0; }

  /** @brief 判断低 count 位是否包含非零位，用于舍入粘滞位。 */
  bool any_below(unsigned count) const {
    for (unsigned i = 0; i < count / 64; ++i) {
      if (words[i] != 0)
        return true;
    }
    const auto remainder = count % 64;
    return remainder != 0 && (words[count / 64] & ((std::uint64_t{1} << remainder) - 1)) != 0;
  }

  /** @brief 右移后提取低 64 位；调用者保证需要的尾数位均在此范围内。 */
  std::uint64_t shifted(unsigned shift) const {
    const auto word   = shift / 64;
    const auto offset = shift % 64;
    auto       value  = words[word] >> offset;
    if (offset != 0 && word + 1 < words.size())
      value |= words[word + 1] << (64 - offset);
    return value;
  }
};

/** @brief 符号与幅度分离的精确整数累加器。 */
struct SignedMagnitude {
  Magnitude magnitude;  ///< 当前精确和的绝对值。
  bool      sign{};     ///< 非零精确和的符号。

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
      sign      = negative;
    }
    if (magnitude.zero())
      sign = false;
  }
};

/** @brief 对精确整数执行一次 FP32 最近偶数舍入；非规格化结果直接精确编码。 */
Fp32Bits round_fp32(const SignedMagnitude& value, bool negative_zero = false) {
  int highest = value.magnitude.highest_bit();
  if (highest < 0)
    return negative_zero ? sign_mask : 0;
  const auto sign = value.sign ? sign_mask : 0;
  if (highest < 23)
    return sign | static_cast<Fp32Bits>(value.magnitude.shifted(0));
  const auto shift       = static_cast<unsigned>(highest - 23);
  auto       significand = value.magnitude.shifted(shift);
  if (shift != 0 && value.magnitude.bit(shift - 1) &&
      (value.magnitude.any_below(shift - 1) || (significand & 1U) != 0)) {
    ++significand;
    if (significand == 0x1000000U) {
      significand >>= 1;
      ++highest;
    }
  }
  const auto exponent = static_cast<unsigned>(highest - 22);
  if (exponent >= 255)
    return sign | positive_infinity;
  return sign | (exponent << 23) | static_cast<Fp32Bits>(significand & 0x7fffffU);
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
  std::vector<TraceNode>* nodes{};       ///< 空指针表示关闭追踪。
  Coordinate              coordinate{};  ///< 当前输出坐标。

  /** @brief 添加一个节点并返回其编号；关闭追踪时返回零。 */
  std::size_t append(TraceNode node) const {
    if (nodes == nullptr)
      return 0;
    node.id         = nodes->size();
    node.coordinate = coordinate;
    nodes->push_back(std::move(node));
    return nodes->back().id;
  }

  /** @brief 记录保留原始编码的解码节点。 */
  std::size_t decode(const DecodedFloat& value, Stage stage,
                     std::optional<std::size_t> k     = std::nullopt,
                     std::optional<std::size_t> group = std::nullopt) const {
    TraceNode node;
    node.stage     = stage;
    node.operation = Operation::decode;
    node.k_index   = k;
    node.group     = group;
    node.inputs    = {{value.bits, value.bit_width}};
    node.output    = {value.bits, value.bit_width};
    node.decoded   = value;
    return append(std::move(node));
  }
};

/** @brief 归约树中的有效数据或无效补齐项。 */
struct Cell {
  bool        valid{};  ///< 补齐项为假，不参与任何浮点运算。
  Fp32Bits    bits{};   ///< 有效节点的 FP32 编码。
  std::size_t id{};     ///< 对应的追踪节点编号。
};

/** @brief 记录加法或无效输入旁路；旁路保持唯一有效操作数的位模式。 */
Cell combine(Cell a, Cell b, const TraceBuilder& trace, Stage stage,
             std::optional<std::size_t> group, std::size_t level) {
  if (!a.valid && !b.valid)
    return {};
  TraceNode node;
  node.stage     = stage;
  node.group     = group;
  node.level     = level;
  node.operation = a.valid && b.valid ? Operation::add : Operation::forward;
  for (const auto input : {a, b}) {
    if (input.valid) {
      node.parents.push_back(input.id);
      node.inputs.push_back({input.bits, 32});
    }
  }
  const auto bits = a.valid && b.valid ? add_fp32(a.bits, b.bits) : (a.valid ? a.bits : b.bits);
  node.output     = {bits, 32};
  return {true, bits, trace.append(std::move(node))};
}

/** @brief 执行固定宽度的相邻配对平衡树；缺失输入以无效项补齐。 */
Cell reduce_cells(std::vector<Cell> cells, std::size_t width, const TraceBuilder& trace,
                  Stage stage, std::optional<std::size_t> group = std::nullopt) {
  cells.resize(width);
  if (width == 1)
    return combine(cells[0], {}, trace, stage, group, 0);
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

PartialBits round_partial(const SignedMagnitude& x, unsigned g, bool negative_zero);

/** @brief 累加完整乘积。乘积均在 2⁻⁴⁸ 格点上，加入 C 的精确参考保留至 2⁻¹⁴⁹。 */
PartialBits rounded_sum(std::span<const Product> products, std::optional<Fp32Bits> c, unsigned g) {
  SignedMagnitude value;
  bool            nan               = false;
  bool            positive_inf      = false;
  bool            negative_inf      = false;
  bool            all_negative_zero = true;
  const auto      add = [&](FloatClass classification, bool sign, std::uint32_t significand,
                       int exponent) {
    if (classification == FloatClass::nan)
      nan = true;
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
  if (c) {
    const auto decoded = decode_fp32(*c);
    add(decoded.classification, decoded.sign, decoded.significand, decoded.exponent);
  }
  if (nan || (positive_inf && negative_inf))
    return PartialBits(canonical_nan) << g;
  if (positive_inf || negative_inf)
    return PartialBits(positive_infinity | (negative_inf ? sign_mask : 0)) << g;
  return round_partial(value, g, all_negative_zero);
}

/** @brief 实现一个输出元素的点积，矩阵包装层仅额外提供追踪坐标。 */
DotResult dot_impl(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                   std::optional<Fp32Bits> c, DotConfig config, Coordinate coordinate) {
  validate_width(config.dp_width);
  config.reduction.validate(config.dp_width);
  if (config.trace && !config.reduction.baseline())
    throw std::invalid_argument("扩展归约暂不支持逐节点追踪");
  if (a.empty() || a.size() > 64 || a.size() != b.size()) {
    throw std::invalid_argument("点积输入必须等长，且长度为 1～64");
  }
  DotResult                result;
  TraceBuilder             trace{config.trace ? &result.trace : nullptr, coordinate};
  std::vector<std::size_t> a_ids(a.size()), b_ids(b.size());
  for (std::size_t k = 0; k < a.size(); ++k) {
    a_ids[k] = trace.decode(decode_fp16(a[k]), Stage::decode_a, k, k / config.dp_width);
    b_ids[k] = trace.decode(decode_fp16(b[k]), Stage::decode_b, k, k / config.dp_width);
  }
  const auto           c_id = c ? trace.decode(decode_fp32(*c), Stage::decode_c) : 0;
  std::vector<Product> products;
  std::vector<Cell>    leaves;
  products.reserve(a.size());
  leaves.reserve(a.size());
  for (std::size_t k = 0; k < a.size(); ++k) {
    const auto product = multiply_fp16(a[k], b[k]);
    products.push_back(product);
    TraceNode node;
    node.stage     = Stage::multiply;
    node.operation = Operation::multiply;
    node.k_index   = k;
    node.group     = k / config.dp_width;
    node.parents   = {a_ids[k], b_ids[k]};
    node.inputs    = {{a[k], 16}, {b[k], 16}};
    node.output    = {product.bits, 32};
    node.product   = product;
    leaves.push_back({true, product.bits, trace.append(std::move(node))});
  }
  result.exact = static_cast<Fp32Bits>(rounded_sum(products, c, 0));
  if (config.reduction.mode == DpReduction::deferred) {
    // 全 K 只有一个 36 位浮点根。功能参考与周期模型的补码压缩及进位传播独立。
    const auto g      = config.reduction.guard_bits;
    result.structural = finish_partial(rounded_sum(products, std::nullopt, g), c, g);
    return result;
  }
  if (!config.reduction.baseline()) {
    const auto policy = config.reduction;
    auto       reduce = [&](std::span<PartialBits> items) {
      while (items.size() > 1) {
        for (std::size_t i = 0; i < items.size(); i += 2)
          items[i / 2] = i + 1 < items.size()
                                   ? add_partial(items[i], items[i + 1], policy.guard_bits)
                                   : items[i];
        items = items.first((items.size() + 1) / 2);
      }
      return items[0];
    };
    std::array<PartialBits, 8> roots{};
    std::size_t                count = 0;
    for (std::size_t start = 0; start < products.size(); start += 8) {
      std::array<PartialBits, 8> group{};
      auto valid = std::span(group).first(std::min<std::size_t>(8, products.size() - start));
      for (std::size_t i = 0; i < valid.size(); ++i)
        valid[i] = encode_dp_product(products[start + i], policy);
      if (policy.aligned()) {
        auto          fixed = align_products(valid, policy);
        std::uint64_t sum   = 0;
        std::uint32_t upper = 0;
        for (std::size_t i = 0; i < valid.size(); ++i) {
          sum += fixed.values[i];
          upper += fixed.upper[i] + (sum < fixed.values[i]);
        }
        roots[count++] = normalize_aligned(sum, upper, fixed.exponent, fixed.special, policy);
      } else
        roots[count++] = reduce(valid);
    }
    result.structural = finish_partial(reduce(std::span(roots).first(count)), c, policy.guard_bits);
    return result;
  }
  std::vector<Cell> partials;
  for (std::size_t start = 0; start < leaves.size(); start += config.dp_width) {
    const auto        end = std::min(start + config.dp_width, leaves.size());
    std::vector<Cell> group(leaves.begin() + static_cast<std::ptrdiff_t>(start),
                            leaves.begin() + static_cast<std::ptrdiff_t>(end));
    partials.push_back(reduce_cells(std::move(group), config.dp_width, trace, Stage::reduce_dp,
                                    start / config.dp_width));
  }
  const auto partial_width = std::bit_ceil(partials.size());
  const auto root = reduce_cells(std::move(partials), partial_width, trace, Stage::reduce_partials);
  const auto final =
      c ? combine(root, {true, *c, c_id}, trace, Stage::accumulate, std::nullopt, 0) : root;
  result.structural = final.bits;
  return result;
}

}

void validate_partial_guard(unsigned g) {
  if (g > 8 && g != 16)
    throw std::invalid_argument("部分和扩展位数须为 0～8 或 16");
}

void ReductionPolicy::validate(std::size_t width) const {
  validate_partial_guard(guard_bits);
  if ((mode != DpReduction::tree && mode != DpReduction::shared && mode != DpReduction::fixed &&
       mode != DpReduction::raw && mode != DpReduction::deferred) ||
      (!baseline() && width != 8) ||
      (mode != DpReduction::raw && mode != DpReduction::deferred && guard_bits > 0 &&
       guard_bits < 8))
    throw std::invalid_argument("研究用归约需要 DP8，扩展位数须与归约模式匹配");
  if (mode == DpReduction::deferred && guard_bits != 4)
    throw std::invalid_argument("全 K 延迟进位要求 36 位浮点根");
  if ((window_bits != 25 && window_bits != 27 && window_bits != 30) ||
      (align_rounding != AlignRounding::rtz && align_rounding != AlignRounding::rne) ||
      (mode != DpReduction::raw && (window_bits != 27 || align_rounding != AlignRounding::rtz)))
    throw std::invalid_argument("raw 窗口须为 25、27 或 30 位，对齐采用 RTZ 或 RNE");
}

namespace {
// 仅处理 FP16 乘积及其部分和。最小非零值为 2^-48，故不需要扩展格式的非规格化通路。
PartialBits round_partial(const SignedMagnitude& x, unsigned g, bool negative_zero) {
  if (!g)
    return round_fp32(x, negative_zero);
  int top = x.magnitude.highest_bit();
  if (top < 0)
    return PartialBits(negative_zero ? sign_mask : 0) << g;
  const unsigned frac = 23 + g;
  if (top < 101)
    throw std::invalid_argument("部分和低于 FP16 乘积范围");
  auto shift = static_cast<unsigned>(top) - frac;
  auto sig   = x.magnitude.shifted(shift);
  if (x.magnitude.bit(shift - 1) && (x.magnitude.any_below(shift - 1) || (sig & 1)))
    ++sig;
  if (sig == (PartialBits{2} << frac)) {
    sig >>= 1;
    ++top;
  }
  const auto sign = PartialBits(x.sign ? sign_mask : 0) << g;
  if (top >= 277)
    return sign | (PartialBits(positive_infinity) << g);
  return sign | (PartialBits(top - 22) << frac) | (sig & ((PartialBits{1} << frac) - 1));
}

PartialBits combine_partial(PartialBits a, PartialBits b, unsigned g, bool final) {
  const auto ga = g, gb = final ? 0U : g, out = final ? 0U : g;
  auto       left  = decode_fp32(static_cast<Fp32Bits>(a >> ga));
  auto       right = decode_fp32(static_cast<Fp32Bits>(b >> gb));
  if (left.classification == FloatClass::nan || right.classification == FloatClass::nan ||
      left.classification == FloatClass::infinity || right.classification == FloatClass::infinity)
    return PartialBits(add_fp32(left.bits, right.bits)) << out;
  SignedMagnitude x;
  auto            put = [&](const DecodedFloat& v, PartialBits bits, unsigned extra) {
    if (!v.significand)
      return;
    if (v.exponent - static_cast<int>(extra) < -149)
      throw std::invalid_argument("部分和指数越界");
    auto sig = (PartialBits(v.significand) << extra) | (bits & ((PartialBits{1} << extra) - 1));
    x.add(Magnitude::term(sig, v.exponent - static_cast<int>(extra)), v.sign);
  };
  put(left, a, ga);
  put(right, b, gb);
  return round_partial(x, out, !left.significand && !right.significand && left.sign && right.sign);
}
}

PartialBits add_partial(PartialBits a, PartialBits b, unsigned g) {
  if (!g)
    return add_fp32(static_cast<Fp32Bits>(a), static_cast<Fp32Bits>(b));
  validate_partial_guard(g);
  return combine_partial(a, b, g, false);
}

Fp32Bits finish_partial(PartialBits root, std::optional<Fp32Bits> c, unsigned g) {
  validate_partial_guard(g);
  // -0 是保留两个零符号的加法单位元。覆盖也要把扩展根舍入到 FP32。
  return static_cast<Fp32Bits>(combine_partial(root, c.value_or(sign_mask), g, true));
}

PartialBits encode_dp_product(const Product& product, ReductionPolicy policy) {
  if (policy.mode != DpReduction::raw && policy.mode != DpReduction::deferred)
    return PartialBits(product.bits) << policy.guard_bits;
  // 有限乘积的指数为 -48..10，未用编码可以表示特殊值。
  const auto code = product.classification == FloatClass::nan        ? 63
                    : product.classification == FloatClass::infinity ? 62
                                                                     : product.exponent + 48;
  return (PartialBits(product.sign) << 28) | (PartialBits(code) << 22) | product.significand;
}

namespace {
DecodedFloat decode_raw_product(PartialBits bits) {
  DecodedFloat v;
  const auto   code = static_cast<int>((bits >> 22) & 63);
  if ((bits >> 29) || (code > 58 && code < 62))
    throw std::invalid_argument("raw 乘积编码越界");
  v.sign           = (bits >> 28) != 0;
  v.significand    = bits & 0x3fffff;
  v.exponent       = code - 48;
  v.classification = code == 63      ? FloatClass::nan
                     : code == 62    ? FloatClass::infinity
                     : v.significand ? FloatClass::normal
                                     : FloatClass::zero;
  return v;
}
}

SharedProducts align_products(std::span<const PartialBits> products, ReductionPolicy policy) {
  policy.validate(8);
  const auto g = policy.guard_bits;
  if (products.empty() || products.size() > 8)
    throw std::invalid_argument("共享指数需要 1 到 8 个乘积");
  SharedProducts out;
  const bool     raw   = policy.mode == DpReduction::raw || policy.mode == DpReduction::deferred;
  const bool     fixed = policy.mode == DpReduction::fixed || policy.mode == DpReduction::deferred;
  // 原始指数和 = 乘积整数尾数的缩放指数 + 20。共享窗口量化单位为 2^(max_exp - extra)。
  const unsigned              extra   = raw ? policy.window_bits - 20 : g;
  int                         max_exp = raw ? -48 : -71;
  bool                        pos = false, neg = false, nan = false, negative_zero = true;
  std::array<DecodedFloat, 8> terms{};
  for (std::size_t i = 0; i < products.size(); ++i) {
    auto v   = raw ? decode_raw_product(products[i])
                   : decode_fp32(static_cast<Fp32Bits>(products[i] >> g));
    terms[i] = v;
    negative_zero &= v.sign && v.classification == FloatClass::zero;
    if (v.classification == FloatClass::nan)
      nan = true;
    else if (v.classification == FloatClass::infinity)
      (v.sign ? neg : pos) = true;
    else if (v.significand)
      max_exp = std::max(max_exp, v.exponent);
  }
  if (nan || (pos && neg))
    out.special = canonical_nan;
  else if (pos || neg)
    out.special = positive_infinity | (neg ? sign_mask : 0);
  else if (negative_zero)
    out.special = sign_mask;
  if (out.special)
    return out;
  out.exponent = fixed ? -48 : max_exp - static_cast<int>(extra);
  for (std::size_t i = 0; i < products.size(); ++i) {
    const auto& v = terms[i];
    if (!v.significand)
      continue;
    if (fixed) {
      const int shift = v.exponent + 48;
      if (shift < -23 || shift > (raw ? 58 : 56))
        throw std::invalid_argument("乘积超出 FP16 范围");
      const auto magnitude = PartialBits(v.significand);
      auto       low       = shift < 0 ? magnitude >> (-shift) : magnitude << shift;
      auto       high      = shift > 0 ? static_cast<std::uint32_t>(magnitude >> (64 - shift)) : 0U;
      out.values[i]        = v.sign ? 0 - low : low;
      out.upper[i]         = v.sign ? 0U - high - (low != 0) : high;
      continue;
    }
    auto shift = static_cast<unsigned>(max_exp - v.exponent);
    if (shift >= 64)
      continue;
    const auto full    = PartialBits(v.significand) << extra;
    auto       aligned = full >> shift;
    if (shift && (!raw || policy.align_rounding == AlignRounding::rne)) {
      const auto half = PartialBits{1} << (shift - 1);
      const auto rest = full & ((half << 1) - 1);
      if (rest > half || (rest == half && (aligned & 1)))
        ++aligned;
    }
    out.values[i] = v.sign ? 0 - aligned : aligned;
  }
  return out;
}

PartialBits normalize_fixed_sum(std::uint64_t low, std::uint32_t upper, unsigned width,
                                unsigned guard_bits) {
  validate_partial_guard(guard_bits);
  if (width != 84 && width != 87)
    throw std::invalid_argument("定点补码宽度必须是 84 或 87");
  const auto      mask     = (1U << (width - 64)) - 1;
  const bool      negative = (upper & (1U << (width - 65))) != 0;
  const auto      high     = (negative ? 0U - upper - (low != 0) : upper) & mask;
  SignedMagnitude value;
  value.add(Magnitude::term(negative ? 0 - low : low, -48), negative);
  value.add(Magnitude::term(high, 16), negative);
  return round_partial(value, guard_bits, false);
}

PartialBits normalize_aligned(std::uint64_t sum, std::uint32_t upper, int exponent,
                              Fp32Bits special, ReductionPolicy policy) {
  policy.validate(8);
  const auto g = policy.guard_bits;
  if (special)
    return PartialBits(special) << g;
  if (policy.mode == DpReduction::deferred) {
    if (exponent != -48)
      throw std::invalid_argument("全 K 延迟进位的定点单位须为 2⁻⁴⁸");
    return normalize_fixed_sum(sum, upper, 87, g);
  }
  if (exponent < -87 || exponent > 8)
    throw std::invalid_argument("对齐指数越界");
  const bool      wide     = policy.mode == DpReduction::fixed;
  const bool      negative = wide ? (upper >> 31) != 0 : (sum >> 63) != 0;
  SignedMagnitude value;
  value.add(Magnitude::term(negative ? 0 - sum : sum, exponent), negative);
  if (wide) {
    const auto high = negative ? 0U - upper - (sum != 0) : upper;
    if (high >= (1U << 19))
      throw std::overflow_error("DP8 精确和超过 84 位");
    value.add(Magnitude::term(high, exponent + 64), negative);
  }
  return round_partial(value, g, false);
}

DecodedFloat decode_fp16(Fp16Bits bits) {
  DecodedFloat value;
  value.bits          = bits;
  value.bit_width     = 16;
  value.sign          = (bits & 0x8000U) != 0;
  const auto exponent = (bits >> 10) & 0x1fU;
  const auto fraction = bits & 0x3ffU;
  if (exponent == 31)
    value.classification = fraction != 0 ? FloatClass::nan : FloatClass::infinity;
  else {
    value.significand    = exponent != 0 ? 0x400U | fraction : fraction;
    value.exponent       = exponent != 0 ? static_cast<int>(exponent) - 25 : -24;
    value.classification = exponent != 0
                               ? FloatClass::normal
                               : (fraction != 0 ? FloatClass::subnormal : FloatClass::zero);
  }
  return value;
}

DecodedFloat decode_fp32(Fp32Bits bits) {
  DecodedFloat value;
  value.bits          = bits;
  value.bit_width     = 32;
  value.sign          = (bits & sign_mask) != 0;
  const auto exponent = (bits >> 23) & 0xffU;
  const auto fraction = bits & 0x7fffffU;
  if (exponent == 255)
    value.classification = fraction != 0 ? FloatClass::nan : FloatClass::infinity;
  else {
    value.significand    = exponent != 0 ? 0x800000U | fraction : fraction;
    value.exponent       = exponent != 0 ? static_cast<int>(exponent) - 150 : -149;
    value.classification = exponent != 0
                               ? FloatClass::normal
                               : (fraction != 0 ? FloatClass::subnormal : FloatClass::zero);
  }
  return value;
}

Fp32Bits fp16_to_fp32(Fp16Bits bits) {
  const auto value = decode_fp16(bits);
  if (value.classification == FloatClass::nan)
    return canonical_nan;
  if (value.classification == FloatClass::infinity)
    return positive_infinity | (value.sign ? sign_mask : 0);
  return encode_finite(value.significand, value.exponent, value.sign);
}

Product multiply_fp16(Fp16Bits a, Fp16Bits b) {
  const auto left  = decode_fp16(a);
  const auto right = decode_fp16(b);
  Product    result;
  result.sign          = left.sign != right.sign;
  const bool left_inf  = left.classification == FloatClass::infinity;
  const bool right_inf = right.classification == FloatClass::infinity;
  if (left.classification == FloatClass::nan || right.classification == FloatClass::nan ||
      (left_inf && right.classification == FloatClass::zero) ||
      (right_inf && left.classification == FloatClass::zero)) {
    result.classification = FloatClass::nan;
    result.bits           = canonical_nan;
  } else if (left_inf || right_inf) {
    result.classification = FloatClass::infinity;
    result.bits           = positive_infinity | (result.sign ? sign_mask : 0);
  } else {
    result.significand    = left.significand * right.significand;
    result.exponent       = left.exponent + right.exponent;
    result.classification = result.significand != 0 ? FloatClass::normal : FloatClass::zero;
    result.bits           = encode_finite(result.significand, result.exponent, result.sign);
  }
  return result;
}

Fp32Bits add_fp32(Fp32Bits a, Fp32Bits b) {
  const auto left  = decode_fp32(a);
  const auto right = decode_fp32(b);
  if (left.classification == FloatClass::nan || right.classification == FloatClass::nan)
    return canonical_nan;
  if (left.classification == FloatClass::infinity || right.classification == FloatClass::infinity) {
    if (left.classification == FloatClass::infinity &&
        right.classification == FloatClass::infinity && left.sign != right.sign)
      return canonical_nan;
    return left.classification == FloatClass::infinity ? a : b;
  }
  SignedMagnitude value;
  value.add(Magnitude::term(left.significand, left.exponent), left.sign);
  value.add(Magnitude::term(right.significand, right.exponent), right.sign);
  return round_fp32(value, left.classification == FloatClass::zero && left.sign &&
                               right.classification == FloatClass::zero && right.sign);
}

Fp32Bits reduce_fp32(std::span<const Fp32Bits> values) {
  if (values.empty() || values.size() > 64)
    throw std::invalid_argument("归约长度必须为 1～64");
  std::vector<Cell> cells;
  for (const auto value : values)
    cells.push_back({true, canonicalize(value), 0});
  return reduce_cells(std::move(cells), std::bit_ceil(values.size()), {}, Stage::reduce_dp).bits;
}

DotResult evaluate_dot(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b, Fp32Bits c,
                       DotConfig config) {
  return dot_impl(a, b, c, config, {});
}

MmaResult evaluate_mma(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                       std::span<const Fp32Bits> c, MmaConfig config) {
  return evaluate_mma(a, b, c, config, AccumulatorMode::accumulate);
}
static MmaResult evaluate_matrix(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                                 std::span<const Fp32Bits> c, MmaConfig config,
                                 AccumulatorMode mode, bool instruction) {
  if (mode != AccumulatorMode::accumulate && mode != AccumulatorMode::overwrite)
    throw std::invalid_argument("未知累加模式");
  const bool use_c     = mode == AccumulatorMode::accumulate;
  const auto [m, n, k] = config.shape;
  validate_width(config.dp_width);
  if (instruction) {
    if (!is_tcgen05_fp16(config.shape))
      throw std::invalid_argument("单 CTA tcgen05 FP16 尺寸不合法");
  } else if (m == 0 || m > 16 || n == 0 || n > 8 || k == 0 || k > 64) {
    throw std::invalid_argument("MMA 尺寸要求 1≤M≤16、1≤N≤8、1≤K≤64");
  }
  if (a.size() != m * k || b.size() != k * n || c.size() != (use_c ? m * n : 0)) {
    throw std::invalid_argument("矩阵输入数量与 Shape 不匹配");
  }
  if (config.trace_element &&
      (config.trace_element->row >= m || config.trace_element->column >= n)) {
    throw std::invalid_argument("追踪坐标超出输出矩阵范围");
  }
  MmaResult result{config.shape, std::vector<Fp32Bits>(m * n), std::vector<Fp32Bits>(m * n), {}};
  std::vector<Fp16Bits> column(k);
  for (std::size_t row = 0; row < m; ++row) {
    for (std::size_t col = 0; col < n; ++col) {
      for (std::size_t index = 0; index < k; ++index)
        column[index] = b[index * n + col];
      const bool tracing = config.trace_element && config.trace_element->row == row &&
                           config.trace_element->column == col;
      auto dot                         = dot_impl(a.subspan(row * k, k), column,
                          use_c ? std::optional{c[row * n + col]} : std::nullopt,
                                                  {config.dp_width, tracing, config.reduction}, {row, col});
      result.exact[row * n + col]      = dot.exact;
      result.structural[row * n + col] = dot.structural;
      if (tracing)
        result.trace = std::move(dot.trace);
    }
  }
  return result;
}

MmaResult evaluate_mma(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                       std::span<const Fp32Bits> c, MmaConfig config, AccumulatorMode mode) {
  return evaluate_matrix(a, b, c, config, mode, false);
}
MmaResult evaluate_tcgen05_fp16(std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                                std::span<const Fp32Bits> c, Shape shape, AccumulatorMode mode) {
  return evaluate_matrix(a, b, c, {shape, 8, {}, {DpReduction::deferred, 4}}, mode, true);
}

const char* stage_name(Stage stage) {
  switch (stage) {
    case Stage::decode_a:
      return "decode_a";
    case Stage::decode_b:
      return "decode_b";
    case Stage::decode_c:
      return "decode_c";
    case Stage::multiply:
      return "multiply";
    case Stage::reduce_dp:
      return "reduce_dp";
    case Stage::reduce_partials:
      return "reduce_partials";
    case Stage::accumulate:
      return "accumulate";
  }
  return "unknown";
}

const char* operation_name(Operation operation) {
  switch (operation) {
    case Operation::decode:
      return "decode";
    case Operation::multiply:
      return "multiply";
    case Operation::add:
      return "add";
    case Operation::forward:
      return "forward";
  }
  return "unknown";
}

const char* class_name(FloatClass classification) {
  switch (classification) {
    case FloatClass::zero:
      return "zero";
    case FloatClass::subnormal:
      return "subnormal";
    case FloatClass::normal:
      return "normal";
    case FloatClass::infinity:
      return "infinity";
    case FloatClass::nan:
      return "nan";
  }
  return "unknown";
}

}
