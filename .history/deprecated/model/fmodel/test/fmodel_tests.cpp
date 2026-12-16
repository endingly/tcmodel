#include "tcmodel/fmodel/fmodel.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace tcmodel;

/** @brief 与构建类型无关的测试断言，失败时抛出错误。 */
void check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

/** @brief 核验操作拒绝不符合接口约束的输入。 */
template <class Function>
  requires requires(Function function) { function(); }
void rejects(Function function) {
  try {
    function();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("未拒绝非法参数");
}

/** @brief 核验特殊值、RNE 中点、溢出、渐进下溢及完整乘积。 */
void primitives() {
  check(fp16_to_fp32(1) == 0x33800000U, "最小 FP16 非规格化数");
  check(fp16_to_fp32(0x8000) == 0x80000000U, "转换负零");
  check(fp16_to_fp32(0x7bff) == 0x477fe000U, "最大有限 FP16");
  check(fp16_to_fp32(0x7c01) == canonical_nan, "转换 signaling NaN");
  check(multiply_fp16(1, 1).bits == 0x27800000U, "完整乘积 2^-48");
  check(multiply_fp16(0x7c00, 0).bits == canonical_nan, "0×Inf");
  check(multiply_fp16(0xfc00, 0x3c00).bits == 0xff800000U, "负无穷乘法");
  check(multiply_fp16(0x8000, 0x3c00).bits == 0x80000000U, "负零乘法");
  const auto maximum = multiply_fp16(0x7bff, 0x7bff);
  check(maximum.significand == 2047U * 2047U && maximum.exponent == 10, "完整 22 位乘积");
  check(add_fp32(0x4b800000, 0x3f800000) == 0x4b800000, "偶数中点向下舍入");
  check(add_fp32(0x4b800001, 0x3f800000) == 0x4b800002, "奇数中点向上舍入");
  check(add_fp32(0x7f7fffff, 0x7f7fffff) == 0x7f800000, "正溢出");
  check(add_fp32(0xff7fffff, 0xff7fffff) == 0xff800000, "负溢出");
  check(add_fp32(0x007fffff, 1) == 0x00800000, "非规格化数向规格化数过渡");
  check(add_fp32(1, 1) == 2, "非规格化数不清零");
  check(add_fp32(0x00800000, 0x807fffff) == 1, "抵消到最小非规格化数");
  check(add_fp32(0x3f800000, 0xbf800000) == 0, "精确抵消为正零");
  check(add_fp32(0x80000000, 0x80000000) == 0x80000000, "两个负零");
  check(add_fp32(0x80000000, 0) == 0, "异号零");
  check(add_fp32(0x7f800000, 0xff800000) == canonical_nan, "异号无穷");
  check(add_fp32(0xffa12345, 0) == canonical_nan, "NaN 规范编码");
  check(add_fp32(0x7f7fffff, 1) == 0x7f7fffff, "巨大指数差的粘滞位");

  const std::array<Fp32Bits, 1> nan{0xff812345};
  check(reduce_fp32(nan) == canonical_nan, "单项归约规范 NaN");
  const std::array<Fp32Bits, 3> zeros{0x80000000, 0x80000000, 0x80000000};
  check(reduce_fp32(zeros) == 0x80000000, "奇数长度不引入正零");
}

/** @brief 从输入节点逐项重放结构追踪，验证拓扑、阶段字段与结果一致。 */
void replay(const DotResult& result, std::size_t k, Coordinate coordinate = {}) {
  check(!result.trace.empty(), "缺少阶段追踪");
  std::vector<BitValue> outputs;
  std::size_t           additions = 0;
  std::size_t           products  = 0;
  std::size_t           decodes   = 0;
  for (const auto& node : result.trace) {
    check(node.id == outputs.size(), "节点编号不连续");
    check(node.coordinate.row == coordinate.row && node.coordinate.column == coordinate.column,
          "追踪坐标");
    if (node.operation != Operation::decode) {
      check(node.parents.size() == node.inputs.size(), "连接与输入数量");
      for (std::size_t i = 0; i < node.parents.size(); ++i) {
        check(node.parents[i] < node.id, "追踪必须满足拓扑顺序");
        const auto parent = outputs[node.parents[i]];
        check(parent.bits == node.inputs[i].bits && parent.bit_width == node.inputs[i].bit_width,
              "输入编码与父节点输出不一致");
      }
    }
    Fp32Bits expected{};
    switch (node.operation) {
      case Operation::decode: {
        ++decodes;
        check(node.decoded.has_value() && node.parents.empty(), "解码字段");
        check(node.inputs.size() == 1, "解码输入数量");
        const auto input   = node.inputs.front();
        const auto decoded = input.bit_width == 16 ? decode_fp16(static_cast<Fp16Bits>(input.bits))
                                                   : decode_fp32(input.bits);
        check(decoded.sign == node.decoded->sign && decoded.exponent == node.decoded->exponent &&
                  decoded.significand == node.decoded->significand &&
                  decoded.classification == node.decoded->classification,
              "解码字段无法重建");
        expected = input.bits;
        break;
      }
      case Operation::multiply: {
        ++products;
        check(node.product.has_value() && node.k_index && node.group, "乘积字段");
        check(node.inputs.size() == 2, "乘法输入数量");
        const auto product = multiply_fp16(static_cast<Fp16Bits>(node.inputs[0].bits),
                                           static_cast<Fp16Bits>(node.inputs[1].bits));
        check(product.significand == node.product->significand &&
                  product.exponent == node.product->exponent,
              "完整乘积无法重建");
        expected = product.bits;
        break;
      }
      case Operation::add:
        ++additions;
        check(node.inputs.size() == 2, "加法输入数量");
        expected = add_fp32(node.inputs[0].bits, node.inputs[1].bits);
        break;
      case Operation::forward:
        check(node.inputs.size() == 1, "旁路必须只有一个有效输入");
        expected = node.inputs.front().bits;
        break;
    }
    check(expected == node.output.bits, "阶段结果无法重放");
    outputs.push_back(node.output);
  }
  check(products == k && decodes == 2 * k + 1 && additions == k, "有效节点数量");
  check(result.trace.back().stage == Stage::accumulate, "C 必须最后加入");
  check(outputs.back().bits == result.structural, "追踪末级不是结构结果");
}

/** @brief 验证精确与逐级舍入的差异，以及宽度变化、尾项和特殊值的不变量。 */
void dots() {
  const std::array<Fp16Bits, 4> a{0x6c00, 0x3c00, 0xec00, 0x3c00};
  const std::array<Fp16Bits, 4> b{0x6c00, 0x3c00, 0x6c00, 0x3c00};
  for (const auto width : {4U, 8U, 16U}) {
    const auto result = evaluate_dot(a, b, 0, {width, true});
    check(result.exact == 0x40000000 && result.structural == 0x3f800000,
          "抵消示例必须显示舍入误差");
    replay(result, 4);
  }
  const std::array<Fp16Bits, 1> negative_zero{0x8000};
  const std::array<Fp16Bits, 1> one{0x3c00};
  for (const auto width : {4U, 8U, 16U}) {
    const auto result = evaluate_dot(negative_zero, one, 0x80000000, {width, true});
    check(result.exact == 0x80000000 && result.structural == 0x80000000, "尾部旁路保留负零");
    replay(result, 1);
  }
  const std::array<Fp16Bits, 2> infinities{0x7c00, 0xfc00};
  const std::array<Fp16Bits, 2> ones{0x3c00, 0x3c00};
  const auto                    invalid = evaluate_dot(infinities, ones, 0);
  check(invalid.exact == canonical_nan && invalid.structural == canonical_nan, "点积异号无穷");

  std::mt19937 random(0x542147);
  for (std::size_t length = 1; length <= 64; ++length) {
    for (int iteration = 0; iteration < 8; ++iteration) {
      std::vector<Fp16Bits> left(length), right(length);
      std::vector<Fp32Bits> product_bits;
      for (std::size_t index = 0; index < length; ++index) {
        left[index]  = static_cast<Fp16Bits>(random());
        right[index] = static_cast<Fp16Bits>(random());
        product_bits.push_back(multiply_fp16(left[index], right[index]).bits);
      }
      const Fp32Bits c        = static_cast<Fp32Bits>(random());
      const auto     baseline = evaluate_dot(left, right, c);
      check(baseline.structural == add_fp32(reduce_fp32(product_bits), c),
            "分组必须保持完整归约树");
      for (const auto width : {4U, 8U, 16U}) {
        const auto result = evaluate_dot(left, right, c, {width, true});
        check(result.exact == baseline.exact && result.structural == baseline.structural,
              "DP 宽度改变了数值语义");
        replay(result, length);
      }
      check(baseline.trace.empty(), "关闭追踪仍产生记录");
    }
  }
}

/** @brief 验证非方形行优先映射、上下界、不同 DP 宽度及指定输出追踪。 */
void matrices() {
  std::mt19937 random(0x1234);
  for (const auto shape : {Shape{1, 1, 1}, Shape{16, 8, 16}, Shape{16, 8, 64}, Shape{3, 5, 17},
                           Shape{2, 3, 63}, Shape{7, 6, 5}}) {
    const auto [m, n, k] = shape;
    std::vector<Fp16Bits> a(m * k), b(k * n);
    std::vector<Fp32Bits> c(m * n);
    for (auto& value : a)
      value = static_cast<Fp16Bits>(random());
    for (auto& value : b)
      value = static_cast<Fp16Bits>(random());
    for (auto& value : c)
      value = static_cast<Fp32Bits>(random());
    std::vector<Fp32Bits> previous;
    for (const auto width : {4U, 8U, 16U}) {
      const Coordinate coordinate{m - 1, n - 1};
      const auto       result = evaluate_mma(a, b, c, {shape, width, coordinate});
      if (!previous.empty())
        check(previous == result.structural, "MMA 跨宽度不一致");
      previous = result.structural;
      for (std::size_t row = 0; row < m; ++row) {
        for (std::size_t col = 0; col < n; ++col) {
          std::vector<Fp16Bits> left(k), right(k);
          for (std::size_t index = 0; index < k; ++index) {
            left[index]  = a[row * k + index];
            right[index] = b[index * n + col];
          }
          const auto dot = evaluate_dot(left, right, c[row * n + col], {width, false});
          check(dot.exact == result.exact[row * n + col] &&
                    dot.structural == result.structural[row * n + col],
                "行优先映射错误");
        }
      }
      replay({result.exact.back(), result.structural.back(), result.trace}, k, coordinate);
    }
    check(evaluate_mma(a, b, c, {shape, 4, std::nullopt}).trace.empty(), "MMA 关闭追踪");
  }
}

/** @brief 组根只在全 K 末尾形成，C 在 36 位根之后参与最终舍入。 */
void deferred_reduction() {
  constexpr ReductionPolicy     policy{DpReduction::deferred, 4};
  const DotConfig               dot{8, false, policy};
  const std::array<Fp16Bits, 9> a{0x7bff, 1, 0, 0, 0, 0, 0, 0, 0xfbff};
  const std::array<Fp16Bits, 9> b{0x7bff, 1, 0, 0, 0, 0, 0, 0, 0x7bff};
  check(evaluate_dot(a, b, 0, dot).structural == 0x27800000, "跨组抵消应保留最小乘积");
  check(evaluate_dot(a, b, 0, {8, false, {DpReduction::fixed, 0}}).structural == 0,
        "逐组舍入对照失效");
  const std::array<Fp16Bits, 2> half{0x3c00, 0x0400};
  const auto                    tie = evaluate_dot(half, half, 0xbf800000, dot);
  check(tie.exact == 0x31800000 && !tie.structural, "根舍入应在加入 C 之前");
  const std::vector<Fp16Bits> zeros(17, 0x8000), ones(17, 0x3c00);
  const auto neg = evaluate_mma(zeros, ones, {}, {{1, 1, 17}, 8, std::nullopt, policy},
                                AccumulatorMode::overwrite);
  check(neg.structural.at(0) == 0x80000000, "覆盖须保留全负零符号");
  const std::array products{encode_dp_product(multiply_fp16(0x7bff, 0x7bff), policy),
                            encode_dp_product(multiply_fp16(1, 1), policy)};
  const auto       terms = align_products(products, policy);
  check(terms.exponent == -48 && terms.values[1] == 1 && terms.upper[0] == (2047U * 2047U >> 6),
        "定点乘积对齐首尾移位错误");
  check(normalize_aligned(1, 0, -48, 0, policy) == (PartialBits(0x27800000) << 4),
        "全 K 规格化错误");
  rejects([&] { policy.validate(16); });
  rejects([&] { ReductionPolicy{DpReduction::deferred, 0}.validate(8); });
  rejects([&] { ReductionPolicy{DpReduction::deferred, 8}.validate(8); });
  rejects([&] { (void)normalize_fixed_sum(0, 0, 88, 4); });
  rejects([&] { (void)normalize_fixed_sum(0, 0, 87, 12); });
}

/** @brief 检查所有公开入口的尺寸、长度和坐标错误。 */
void invalid_inputs() {
  const std::vector<Fp16Bits> one{0x3c00};
  const std::vector<Fp16Bits> large(65, 0);
  const std::vector<Fp32Bits> c{0};
  rejects([&] { (void)evaluate_dot({}, {}, 0); });
  rejects([&] { (void)evaluate_dot(one, {}, 0); });
  rejects([&] { (void)evaluate_dot(large, large, 0); });
  rejects([&] { (void)reduce_fp32({}); });
  rejects([&] { (void)reduce_fp32(std::vector<Fp32Bits>(65)); });
  for (const auto width : {0U, 1U, 3U, 5U, 32U}) {
    rejects([&] { (void)evaluate_dot(one, one, 0, {width, false}); });
    rejects([&] { (void)evaluate_mma(one, one, c, {{1, 1, 1}, width, std::nullopt}); });
  }
  for (const auto shape :
       {Shape{0, 1, 1}, Shape{17, 1, 1}, Shape{1, 0, 1}, Shape{1, 9, 1}, Shape{1, 1, 0},
        Shape{1, 1, 65}, Shape{std::numeric_limits<std::size_t>::max(), 8, 64}}) {
    rejects([&] { (void)evaluate_mma(one, one, c, {shape, 4, std::nullopt}); });
  }
  rejects([&] { (void)evaluate_mma({}, one, c, {{1, 1, 1}, 4, std::nullopt}); });
  rejects([&] { (void)evaluate_mma(one, {}, c, {{1, 1, 1}, 4, std::nullopt}); });
  rejects([&] { (void)evaluate_mma(one, one, {}, {{1, 1, 1}, 4, std::nullopt}); });
  rejects([&] { (void)evaluate_mma(one, one, c, {{1, 1, 1}, 4, Coordinate{1, 0}}); });
  rejects([&] { (void)evaluate_mma(one, one, c, {{1, 1, 1}, 4, Coordinate{0, 1}}); });
}
}

/** @brief 执行功能、拓扑、映射与非法输入测试。 */
int main() {
  try {
    primitives();
    dots();
    matrices();
    deferred_reduction();
    invalid_inputs();
    std::cout << "功能、逐级追踪、全部 K 长度及 MMA 映射测试通过\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
