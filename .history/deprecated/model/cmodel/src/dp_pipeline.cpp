#include <tcmodel/cmodel/dp_pipeline.hpp>

#include <algorithm>
#include <bit>
#include <numeric>
#include <ostream>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "deprecated/dp_reduction.hpp"
#include "dp_stage.hpp"

namespace tcmodel {

using dp_detail::Register;
using dp_detail::Step;
using dp_detail::Unit;

std::ostream& operator<<(std::ostream& stream, const DpInput& value) {
  return stream << "{tag=" << value.tag << ", active_lanes=" << value.active_lanes << '}';
}

std::ostream& operator<<(std::ostream& stream, const DpOutput& value) {
  return stream << "{tag=" << value.tag << ", partial=" << value.partial << '}';
}

void sc_trace(sc_core::sc_trace_file* file, const DpInput& value, const std::string& name) {
  sc_core::sc_trace(file, value.active_lanes, name + ".active_lanes");
  sc_core::sc_trace(file, value.tag, name + ".tag");
  for (std::size_t lane = 0; lane < value.a.size(); ++lane) {
    sc_core::sc_trace(file, value.a[lane], name + ".a_" + std::to_string(lane));
    sc_core::sc_trace(file, value.b[lane], name + ".b_" + std::to_string(lane));
  }
}

namespace {
void trace_pair(sc_core::sc_trace_file* file, const CarrySavePair& pair, const std::string& name) {
  sc_core::sc_trace(file, pair.sum.low, name + ".sum_low");
  sc_core::sc_trace(file, pair.sum.high, name + ".sum_high");
  sc_core::sc_trace(file, pair.carry.low, name + ".carry_low");
  sc_core::sc_trace(file, pair.carry.high, name + ".carry_high");
  sc_core::sc_trace(file, pair.nan, name + ".nan");
  sc_core::sc_trace(file, pair.pos_inf, name + ".pos_inf");
  sc_core::sc_trace(file, pair.neg_inf, name + ".neg_inf");
  sc_core::sc_trace(file, pair.all_neg_zero, name + ".all_neg_zero");
}
}

void sc_trace(sc_core::sc_trace_file* file, const DpOutput& value, const std::string& name) {
  sc_core::sc_trace(file, value.partial, name + ".partial");
  sc_core::sc_trace(file, value.tag, name + ".tag");
  trace_pair(file, value.pair, name + ".pair");
}

std::vector<unsigned> DpPipelineConfig::stage_bits() const {
  if (!fused_csa())
    throw std::invalid_argument("逐拍算术预算仅适用集中负号修正路径");
  (void)latency();
  if (fixed_k16()) {
#ifdef TCMODEL_DP16_HISTORY
    if (!carry_first)
      return dp_detail::historical_stage_bits(*this);
#endif
    return {dp16_register_bits.begin() + 1, dp16_register_bits.end()};
  }
  const bool     deferred = reduction.mode == DpReduction::deferred;
  const bool     raw      = topology == DpTopology::raw_csa;
  const unsigned width    = raw ? 33U : deferred ? 87U : 84U;
  const unsigned flags    = 4U + (raw ? 8U : 0U);
  // S1 乘积为 29 位，控制副本另加 6 位。S2 可压缩重复高位，另存四位负号计数。
  const unsigned        product = csa_layout == CsaLayout::replicated ? 35 : 29;
  const unsigned        row     = csa_layout == CsaLayout::full ? width : 81;
  std::vector<unsigned> bits{8 * product, 8 * row + 4 + flags};
  if (dual_row()) {
    // 原网表 r0 包含低两位的四选一预译码，r8 已含补偿。分类标志由本工程另计。
    const unsigned cut = csa_layout == CsaLayout::h31_l32 ? 726U : 798U;
    bits               = {408U, cut + flags};
  }
  if (csa_cycles == 2)
    bits.push_back(4 * width + flags);
  bits.push_back(2 * width + flags);
  if (!deferred) {
    bits.push_back(width + flags);
    bits.push_back(reduction.partial_bits() + 2);
    bits.push_back(reduction.partial_bits());
  }
  return bits;
}

std::size_t DpPipelineConfig::data_bits() const {
  if (fused_csa()) {
    const auto bits = stage_bits();
    return std::accumulate(bits.begin(), bits.end(), std::size_t{});
  }
  return dp_detail::legacy::data_bits(*this);
}

std::size_t DpPipelineConfig::latency() const {
  reduction.validate(reference_width());
  if (carry_first && (!native16 || k16_bits != 85))
    throw std::invalid_argument("x2_r13 只支持原生 85 位 K16");
  if (native16 && !fixed_k16())
    throw std::invalid_argument("原生树需要指定 K16 行宽");
  if (fixed_k16()) {
    if ((k16_bits != 85 && k16_bits != 87) || dp_width != 16 || topology != DpTopology::fixed_csa ||
        reduction.mode != DpReduction::deferred || reduction.guard_bits != 4 ||
        csa_layout != CsaLayout::full || csa_cycles != 1 || multiplier_latency != 1 ||
        align_latency != 1 || multiplier_ii != 1 || adder_ii != 1)
      throw std::invalid_argument("K16 专用树要求 16 路乘积、85/87 位定点和及 36 位根");
#ifdef TCMODEL_DP16_HISTORY
    if (!carry_first)
      return native16 ? 5 : 6;
#else
    if (!carry_first)
      throw std::invalid_argument(
          "仅支持原生 85 位 x2_r13，请使用 fp16_dp16()。历史对照需启用 TCMODEL_DP16_HISTORY");
#endif
    return dp16_register_bits.size();
  }
  if (dual_row() && (topology != DpTopology::fixed_csa || csa_cycles != 1))
    throw std::invalid_argument("双行 Dadda 仅支持单拍集中压缩的精确定点 DP8");
  if (!dual_row() && csa_layout != CsaLayout::full &&
      (topology != DpTopology::fixed_csa ||
       (csa_layout != CsaLayout::compact && csa_layout != CsaLayout::replicated)))
    throw std::invalid_argument("紧凑与复制布局仅用于精确定点 CSA");
  const bool deferred = reduction.mode == DpReduction::deferred;
  if (fused_csa()) {
    const bool fixed = reduction.mode == DpReduction::fixed && !reduction.guard_bits;
    if (dp_width != 8 || multiplier_latency != 1 || align_latency != 1 || !multiplier_ii ||
        !adder_ii || !csa_cycles || csa_cycles > 2 ||
        !(topology == DpTopology::fixed_csa ? (fixed || deferred)
                                            : dp_detail::legacy::raw_policy(reduction)))
      throw std::invalid_argument(
          "集中负号修正需要 DP8、单拍乘法与对齐、一至两拍压缩和匹配的数值策略");
    return (deferred ? 3U : 6U) + csa_cycles;
  }
  return dp_detail::legacy::latency(*this);
}

namespace dp_detail {

/** @brief 为寄存器信号提供简洁的诊断文本。 */
std::ostream& operator<<(std::ostream& stream, const Register& value) {
  return stream << "{valid=" << value.valid << ", tag=" << value.request.tag << '}';
}

/** @brief 注册一个寄存级的有效位、输入、掩码及所有中间结果。 */
void sc_trace(sc_core::sc_trace_file* file, const Register& value, const std::string& name) {
  sc_core::sc_trace(file, value.valid, name + ".valid");
  tcmodel::sc_trace(file, value.request, name + ".request");
  sc_core::sc_trace(file, value.mask, name + ".mask");
  sc_core::sc_trace(file, value.exponent, name + ".shared_scale");
  sc_core::sc_trace(file, value.special, name + ".special");
  sc_core::sc_trace(file, value.carry, name + ".carry");
  sc_core::sc_trace(file, value.negative, name + ".negative");
  trace_pair(file, value.pair, name + ".pair");
  sc_core::sc_trace(file, value.guard, name + ".guard");
  sc_core::sc_trace(file, value.sticky, name + ".sticky");
  for (std::size_t i = 0; i < value.upper.size(); ++i)
    sc_core::sc_trace(file, value.upper[i], name + ".upper_" + std::to_string(i));
  for (std::size_t lane = 0; lane < value.values.size(); ++lane) {
    sc_core::sc_trace(file, value.values[lane], name + ".value_" + std::to_string(lane));
  }
}

}  // namespace dp_detail

namespace {
// 所有操作先在 87 位环内完成。33/84 位路径每一层只保留其低位，
// 多个 DP8 接续时，从条件取反开始即使用全宽，以免两行分开符号扩展。
constexpr WideWord mask87{~std::uint64_t{}, (1U << 23) - 1};
constexpr WideWord mask84{~std::uint64_t{}, (1U << 20) - 1};
constexpr WideWord mask_raw{dp_detail::legacy::mask33, 0};

WideWord complement(WideWord value, WideWord mask) {
  return {~value.low & mask.low, ~value.high & mask.high};
}

WideWord propagate(WideWord a, WideWord b, WideWord mask) {
  const auto low = a.low + b.low;
  return {low & mask.low, (a.high + b.high + (low < a.low)) & mask.high};
}

// 每三个输入生成两行，未配满的行直接带到下一层。高字第 0 位接低字 bit63 的进位。
void compress_layer(std::span<WideWord> rows, WideWord mask) {
  std::size_t n = 0, i = 0;
  for (; i + 2 < rows.size(); i += 3) {
    const auto x = rows[i], y = rows[i + 1], z = rows[i + 2];
    const auto lo = (x.low & y.low) | ((x.low ^ y.low) & z.low);
    const auto hi = (x.high & y.high) | ((x.high ^ y.high) & z.high);
    rows[n++]     = {(x.low ^ y.low ^ z.low) & mask.low, (x.high ^ y.high ^ z.high) & mask.high};
    rows[n++]     = {(lo << 1) & mask.low,
                     ((hi << 1) | static_cast<std::uint32_t>(lo >> 63)) & mask.high};
  }
  for (; i < rows.size(); ++i)
    rows[n++] = rows[i];
}

Fp32Bits special_value(const CarrySavePair& flags) {
  if (flags.nan || (flags.pos_inf && flags.neg_inf))
    return canonical_nan;
  if (flags.pos_inf || flags.neg_inf)
    return flags.neg_inf ? 0xff800000U : 0x7f800000U;
  return flags.all_neg_zero ? 0x80000000U : 0;
}

}

CarrySavePair merge_csa87(const CarrySavePair& a, const CarrySavePair& b) {
  std::array<WideWord, 4> rows{a.sum, a.carry, b.sum, b.carry};
  compress_layer(rows, mask87);
  compress_layer(std::span(rows).first(3), mask87);
  return {rows[0],
          rows[1],
          a.nan || b.nan,
          a.pos_inf || b.pos_inf,
          a.neg_inf || b.neg_inf,
          a.all_neg_zero && b.all_neg_zero};
}

WideWord cpa87(const CarrySavePair& pair) {
  return propagate(pair.sum, pair.carry, mask87);
}

PartialBits round_csa87(WideWord value, const CarrySavePair& flags) {
  if (const auto special = special_value(flags))
    return PartialBits(special) << 4;
  return normalize_fixed_sum(value.low, value.high, 87, 4);
}

namespace {

// 22 位幅值最多左移 58 位。六级移位的有效列数为 23/25/29/37/53/80。
// 除第一级外，高半列使用独立的控制寄存副本。副本仅存在于乘法与对齐之间。
WideWord align_compact(std::uint64_t mantissa, unsigned code, bool sign, unsigned replica) {
  WideWord row{mantissa, 0};
  for (unsigned distance = 1; distance <= 32; distance <<= 1) {
    const unsigned columns  = std::min(80U, 21 + 2 * distance);
    const unsigned split    = distance == 1 ? columns : columns / 2;
    const auto     low_mask = (std::uint64_t{1} << split) - 1;
    const auto     shifted  = row.low << distance;
    const auto     low      = (code & distance ? shifted : row.low) & low_mask;
    if (replica & distance) {
      // 最后一级输入至多 53 位，只有这一级可能越过 bit63。
      row.high = static_cast<std::uint32_t>(row.low >> (64 - distance));
      row.low  = shifted;
    }
    row.low = (row.low & ~low_mask) | low;
  }
  // 低 40 列由原符号控制，高 40 列和 bit80 由副本控制。
  constexpr auto low_half = (std::uint64_t{1} << 40) - 1;
  if (sign)
    row.low ^= low_half;
  if (replica & 64) {
    row.low ^= ~low_half;
    row.high ^= 0x1ffffU;
  }
  return row;
}

void align_nine(Register& v, WideWord mask, bool raw, CsaLayout layout) {
  auto& flags        = v.pair;
  flags.all_neg_zero = true;
  // 乘积的偏置码为 exponent+48，有限项取 0～58，62、63 为无穷和 NaN。
  v.exponent = raw ? dp_detail::legacy::raw_exponent(v) : -48;
  for (unsigned i = 0; i < v.request.active_lanes; ++i) {
    const auto product  = v.values[i];
    const bool sign     = ((product >> 28) & 1) != 0;
    const auto code     = static_cast<unsigned>((product >> 22) & 63);
    const auto mantissa = product & 0x3fffff;
    flags.nan |= code == 63;
    flags.pos_inf |= code == 62 && !sign;
    flags.neg_inf |= code == 62 && sign;
    flags.all_neg_zero &= !mantissa && sign && code <= 58;
    if (code > 58) {
      v.values[i] = 0;
      continue;
    }
    WideWord row{};
    if (raw) {
      row.low = dp_detail::legacy::align_raw(mantissa, code, v.exponent);
    } else if (layout != CsaLayout::full) {
      // S1 的 [34:29] 为符号和移位码 [5:1] 的副本。紧凑对照直接从原字段分支。
      const unsigned replica = layout == CsaLayout::replicated
                                   ? static_cast<unsigned>(product >> 29) << 1
                                   : (static_cast<unsigned>(sign) << 6) | code;
      row                    = align_compact(mantissa, code, sign, replica);
    } else {
      row.low = mantissa << code;
      if (code)
        row.high = static_cast<std::uint32_t>(mantissa >> (64 - code));
    }
    if (sign) {
      if (layout == CsaLayout::full)
        row = complement(row, mask);
      ++v.values[8];  // 九行中的最后一行只需保存 0～8 的修正项。
    }
    v.values[i] = row.low;
    v.upper[i]  = row.high;
  }
  v.mask = 0x1ff;
}

void compress_nine(Register& v, WideWord mask, bool first, bool last, CsaLayout layout) {
  std::array<WideWord, 9> rows{};
  for (unsigned i = 0; i < (first ? 8U : 4U); ++i) {
    rows[i] = {v.values[i], v.upper[i]};
    // 首次压缩前展开条件取反后的重复高位。后续四行均为全宽，不能再扩展。
    if (first && layout != CsaLayout::full && (rows[i].high & 0x10000U))
      rows[i].high |= mask.high & ~0x1ffffU;
  }
  rows[8].low = v.values[8];
  v.values.fill(0);
  v.upper.fill(0);
  if (first) {
    compress_layer(rows, mask);
    compress_layer(std::span(rows).first(6), mask);
  }
  if (last) {
    compress_layer(std::span(rows).first(4), mask);
    compress_layer(std::span(rows).first(3), mask);
    v.pair.sum   = rows[0];
    v.pair.carry = rows[1];
    v.mask       = 3;
  } else {
    for (unsigned i = 0; i < 4; ++i) {
      v.values[i] = rows[i].low;
      v.upper[i]  = rows[i].high;
    }
    v.mask = 15;
  }
}

// 将幅值规格化到隐藏位，在寄存边界保留未舍入的符号、指数、尾数和 guard/sticky。
// 精确路径非零绝对值至少 2^-48，raw27 路径至少 2^-55，无需处理 FP32 下溢。
WideNormalized normalize_csa(WideWord x, WideWord mask, const CarrySavePair& flags, int scale,
                             unsigned guard_bits) {
  if (const auto special = special_value(flags))
    return {PartialBits(special) << guard_bits};
  if (!x.low && !x.high)
    return {};
  const bool sign = mask.high ? (x.high & std::bit_floor(mask.high)) != 0
                              : (x.low & std::bit_floor(mask.low)) != 0;
  if (sign)
    x = propagate(complement(x, mask), {1, 0}, mask);
  const int      top   = x.high ? 63 + static_cast<int>(std::bit_width(x.high))
                                : static_cast<int>(std::bit_width(x.low)) - 1;
  const int      frac  = 23 + static_cast<int>(guard_bits);
  const int      shift = top - frac;  // 84 位→24 位和 87 位→28 位最多右移 60 位。
  WideNormalized out;
  auto           significand = x.low;
  if (shift > 0) {
    const auto half = std::uint64_t{1} << (shift - 1);
    out.guard       = (x.low & half) != 0;
    out.sticky      = (x.low & (half - 1)) != 0;
    significand     = (x.low >> shift) | (PartialBits(x.high) << (64 - shift));
  } else
    significand <<= -shift;
  const auto exponent = static_cast<PartialBits>(top + scale + 127);
  out.unrounded       = (PartialBits(sign) << (31 + guard_bits)) | (exponent << frac) |
                  (significand & ((PartialBits{1} << frac) - 1));
  return out;
}

}

WideNormalized normalize_csa87(WideWord value, const CarrySavePair& flags) {
  return normalize_csa(value, mask87, flags, -48, 4);
}

PartialBits pack_csa87(WideNormalized value) {
  return value.unrounded + (value.guard && (value.sticky || (value.unrounded & 1)));
}

namespace {

void execute_fused(Register& v, const Step& step, const DpPipelineConfig& config) {
  const bool raw  = config.topology == DpTopology::raw_csa;
  const auto mask = raw                                              ? mask_raw
                    : config.reduction.mode == DpReduction::deferred ? mask87
                                                                     : mask84;
  if (config.dual_row() && step.level == 0) {
    if (step.unit == Unit::multiply)
      dp_detail::multiply_dual(v);
    else if (step.unit == Unit::align)
      dp_detail::align_dual(v, config.csa_layout);
    else
      dp_detail::compress_dual(v, config.csa_layout, mask);
    return;
  }
  if (step.unit == Unit::multiply) {
    for (unsigned i = 0; i < v.request.active_lanes; ++i) {
      const auto product =
          encode_dp_product(multiply_fp16(v.request.a[i], v.request.b[i]), {DpReduction::raw});
      v.values[i] = product;
      if (config.csa_layout == CsaLayout::replicated)
        v.values[i] |= (std::uint64_t{product} >> 23) << 29;
    }
  } else if (step.unit == Unit::align)
    align_nine(v, mask, raw, config.csa_layout);
  else if (step.level == 0)
    compress_nine(v, mask, step.cycle == 0, step.cycle + 1 == config.csa_cycles, config.csa_layout);
  else if (step.level == 1) {
    const auto sum = propagate(v.pair.sum, v.pair.carry, mask);
    v.values[0]    = sum.low;
    v.upper[0]     = sum.high;
    v.mask         = 1;
    v.pair.sum = v.pair.carry = {};
  } else if (step.level == 2) {
    const auto out = normalize_csa({v.values[0], v.upper[0]}, mask, v.pair, v.exponent,
                                   config.reduction.guard_bits);
    v.values[0]    = out.unrounded;
    v.guard        = out.guard;
    v.sticky       = out.sticky;
    v.upper[0]     = 0;
    v.pair         = {};
  } else
    v.values[0] = pack_csa87({v.values[0], v.guard, v.sticky});
}

/** @brief 弹性级接收新值时执行对应的组合逻辑。 */
Register execute(Register value, const Step& step, const DpPipelineConfig& config) {
  if (!value.valid)
    return value;
  if (config.fixed_k16()) {
#ifdef TCMODEL_DP16_HISTORY
    if (!config.carry_first)
      dp_detail::execute_k16(value, step, config.k16_bits, config.native16, false);
    else
#endif
      dp_detail::execute_dp16(value, step);
  } else if (config.fused_csa())
    execute_fused(value, step, config);
  else
    dp_detail::legacy::execute(value, step, config);
  return value;
}

}

/** @brief 每个寄存级保存一个信号，确保所有进程在同一时钟沿读取更新前的状态。 */
struct DpPipeline::Impl {
  DpPipelineConfig                                    config;     ///< 实例固定配置。
  sc_core::sc_vector<sc_core::sc_signal<Register>>    registers;  ///< 固定数量的物理寄存级。
  sc_core::sc_vector<sc_core::sc_signal<std::size_t>> cooldown;   ///< 各运算入口的启动间隔计数。
  std::vector<Step>                                   steps;      ///< 与寄存级逐项对应的算术描述。

  /** @brief 根据配置建立输入、乘法和逐层归约寄存级。 */
  explicit Impl(DpPipelineConfig value)
      : config(value), registers("stage", value.latency()), cooldown("cooldown", value.latency()) {
    steps.push_back({Unit::input, 0, 0});
    for (std::size_t cycle = 0; cycle < config.multiplier_latency; ++cycle) {
      steps.push_back({Unit::multiply, 0, cycle});
    }
    if (config.reduction.aligned())
      for (std::size_t cycle = 0; cycle < config.align_latency; ++cycle)
        steps.push_back({Unit::align, 0, cycle});
    if (config.fixed_k16()) {
      for (unsigned i = 0; i < (config.native16 ? 2 : 3); ++i)
        steps.push_back({Unit::reduce, i, 0});
      return;
    }
    if (config.fused_csa()) {
      for (std::size_t cycle = 0; cycle < config.csa_cycles; ++cycle)
        steps.push_back({Unit::reduce, 0, cycle});
      if (config.reduction.mode != DpReduction::deferred)
        for (std::size_t level = 1; level <= 3; ++level)
          steps.push_back({Unit::reduce, level, 0});
      return;
    }
    dp_detail::legacy::append_reduction(steps, config);
  }

  /** @brief 空间与入口接收分别计算；启动间隔阻止新输入，但不阻止旧输出离开。 */
  std::pair<std::vector<bool>, std::vector<bool>> ready(bool downstream) const {
    std::vector<bool> space(registers.size()), accept(registers.size());
    for (std::size_t i = registers.size(); i-- > 0;) {
      space[i]   = !registers[i].read().valid || downstream;
      accept[i]  = space[i] && cooldown[i].read() == 0;
      downstream = accept[i];
    }
    return {space, accept};
  }
};

DpPipeline::DpPipeline(sc_core::sc_module_name name, DpPipelineConfig config)
    : sc_module(name), impl_(std::make_unique<Impl>(config)) {
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(update_interfaces);
  sensitive << reset << out_ready;
  for (const auto& stage : impl_->registers)
    sensitive << stage;
  for (const auto& counter : impl_->cooldown)
    sensitive << counter;
}

DpPipeline::~DpPipeline() = default;

std::size_t DpPipeline::latency() const noexcept {
  return impl_->registers.size();
}

std::vector<DpPipeline::K16Stage> DpPipeline::k16_stages() const {
  if (!impl_->config.fixed_k16())
    throw std::logic_error("逐级 K16 观测仅用于固定 K16");
  const auto            ready = impl_->ready(out_ready.read()).second;
  std::vector<K16Stage> stages;
  stages.reserve(latency());
  for (std::size_t i = 0; i < latency(); ++i) {
    const auto& r = impl_->registers[i].read();
    stages.push_back({r.valid, !reset.read() && ready[i], r.request.tag, r.mask});
  }
  return stages;
}

void DpPipeline::tick() {
  if (reset.read()) {
    for (auto& stage : impl_->registers)
      stage.write(Register{});
    for (auto& counter : impl_->cooldown)
      counter.write(0);
    return;
  }
  const auto [space, ready] = impl_->ready(out_ready.read());
  for (std::size_t index = 0; index < impl_->registers.size(); ++index) {
    const auto count = impl_->cooldown[index].read();
    if (count)
      impl_->cooldown[index].write(count - 1);
    if (!space[index])
      continue;
    Register value;
    if (index == 0) {
      if (ready[index] && in_valid.read()) {
        value.request = input.read();
        if (value.request.active_lanes == 0 ||
            value.request.active_lanes > impl_->config.dp_width ||
            (impl_->config.fixed_k16() && value.request.active_lanes != 16)) {
          SC_REPORT_ERROR("tcmodel/DpPipeline", impl_->config.fixed_k16()
                                                    ? "固定 K16 要求 active_lanes=16"
                                                    : "active_lanes 必须为 1～实例宽度");
          return;
        }
        value.valid = true;
        value.mask  = static_cast<std::uint16_t>((1U << value.request.active_lanes) - 1);
      }
    } else if (ready[index]) {
      value = execute(impl_->registers[index - 1].read(), impl_->steps[index], impl_->config);
    }
    if (value.valid && impl_->steps[index].cycle == 0) {
      const auto unit = impl_->steps[index].unit;
      const auto ii   = unit == Unit::multiply ? impl_->config.multiplier_ii
                        : unit == Unit::reduce ? impl_->config.adder_ii
                                               : std::size_t{1};
      impl_->cooldown[index].write(ii - 1);
    }
    impl_->registers[index].write(value);
  }
}

void DpPipeline::update_interfaces() {
  if (reset.read()) {
    in_ready.write(false);
    out_valid.write(false);
    output.write(DpOutput{});
    return;
  }
  const auto  ready = impl_->ready(out_ready.read());
  const auto& last  = impl_->registers[impl_->registers.size() - 1].read();
  in_ready.write(ready.second.front());
  out_valid.write(last.valid);
  output.write(last.valid ? DpOutput{last.values[0], last.request.tag, last.pair} : DpOutput{});
}

void DpPipeline::trace(sc_core::sc_trace_file* file, const std::string& prefix) const {
  if (file == nullptr)
    throw std::invalid_argument("波形文件不能为空");
  const auto root = prefix.empty() ? std::string(name()) : prefix;
  sc_core::sc_trace(file, clk, root + ".clk");
  sc_core::sc_trace(file, reset, root + ".reset");
  sc_core::sc_trace(file, in_valid, root + ".in_valid");
  sc_core::sc_trace(file, in_ready, root + ".in_ready");
  sc_core::sc_trace(file, input, root + ".input");
  sc_core::sc_trace(file, out_valid, root + ".out_valid");
  sc_core::sc_trace(file, out_ready, root + ".out_ready");
  sc_core::sc_trace(file, output, root + ".output");
  for (std::size_t index = 0; index < impl_->registers.size(); ++index) {
    const auto& step  = impl_->steps[index];
    const auto  unit  = step.unit == Unit::input      ? "input"
                        : step.unit == Unit::multiply ? "multiply"
                        : step.unit == Unit::align    ? "align"
                                                      : "reduce";
    const auto  label = root + ".stage_" + std::to_string(index) + "_" + unit + "_" +
                       std::to_string(step.level) + "_" + std::to_string(step.cycle);
    sc_trace(file, impl_->registers[index].read(), label);
    sc_core::sc_trace(file, impl_->cooldown[index], label + ".cooldown");
  }
}

}
