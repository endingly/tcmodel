#include "dp_reduction.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <span>
#include <stdexcept>

namespace tcmodel {

std::array<unsigned, 6> DpPipelineConfig::reduction_stage_bits() const {
  if (fused_csa() || !reduction.aligned() || adder_latency != 2 || dp_width != 8)
    throw std::invalid_argument("逐拍预算需要 DP8 定点树和六拍归约");
  const auto out  = reduction.partial_bits();
  const auto w    = reduction.aligned_bits();
  const auto meta = reduction.mode == DpReduction::fixed ? 3U : 11U;
  if (topology == DpTopology::csa4)
    return {6 * 33 + meta, 4 * 33 + meta, 3 * 33 + meta, 2 * 33 + meta, 33 + meta, out};
  if (topology == DpTopology::csa2)
    return {4 * 33 + meta, 2 * 33 + meta, 16 + 1 + 2 * 17 + meta, 33 + meta, 33 + meta, out};
  const auto l1 = 4 * (w + 1) + meta, l2 = 2 * (w + 2) + meta;
  return {l1, l1, l2, l2, out, out};
}

namespace dp_detail::legacy {

std::size_t data_bits(const DpPipelineConfig& config) {
  // raw 保存未规格化乘积，其他模式保存 FP32。共享定点树逐级多一位，末级存规格化部分和。
  auto bits = config.reduction.product_bits() * config.dp_width * config.multiplier_latency;
  if (!config.reduction.aligned())
    return bits + (config.dp_width - 1) * config.reduction.partial_bits() * config.adder_latency;
  if (config.adder_latency == 2) {
    bits += (8 * config.reduction.aligned_bits() +
             (config.reduction.mode == DpReduction::fixed ? 3 : 11)) *
            config.align_latency;
    for (auto stage : config.reduction_stage_bits())
      bits += stage;
    return bits;
  }
  if (config.reduction.mode == DpReduction::fixed)
    return bits + (8 * 81 + 3) * config.align_latency +
           (4 * 82 + 2 * 83 + 6 + config.reduction.partial_bits()) * config.adder_latency;
  auto p = config.reduction.aligned_bits() - 1;
  // 8 位有符号刻度和 3 位特殊值分类，FP16 乘积对齐后最多 p 位幅值。
  return bits + (8 * (p + 1) + 11) * config.align_latency +
         (4 * (p + 2) + 2 * (p + 3) + 22 + config.reduction.partial_bits()) * config.adder_latency;
}

std::size_t latency(const DpPipelineConfig& config) {
  if (config.reduction.mode == DpReduction::deferred || config.csa_cycles != 1)
    throw std::invalid_argument("延迟进位和可选压缩拍数需要集中负号修正拓扑");
  if (config.topology != DpTopology::binary &&
      ((config.topology != DpTopology::csa2 && config.topology != DpTopology::csa4) ||
       config.reduction.mode != DpReduction::raw || config.reduction.window_bits != 27 ||
       config.adder_latency != 2))
    throw std::invalid_argument("CSA 仅支持 raw27 DP8 和六拍归约");
  if (config.align_latency < 1 || config.align_latency > 8)
    throw std::invalid_argument("对齐延迟范围为 1～8");
  const auto extra = config.reduction.aligned() ? config.align_latency : 0;
  if (config.dp_width != 4 && config.dp_width != 8 && config.dp_width != 16) {
    throw std::invalid_argument("DP 宽度必须为 4、8 或 16");
  }
  if (config.multiplier_latency == 0 || config.adder_latency == 0 || config.multiplier_ii == 0 ||
      config.adder_ii == 0) {
    throw std::invalid_argument("乘法及加法延迟必须至少为一拍");
  }
  const auto levels  = static_cast<std::size_t>(std::countr_zero(config.dp_width));
  const auto maximum = std::numeric_limits<std::size_t>::max();
  if (config.multiplier_latency >= maximum - extra ||
      config.adder_latency > (maximum - 1 - extra - config.multiplier_latency) / levels) {
    throw std::invalid_argument("DP 流水线总延迟溢出");
  }
  return 1 + extra + config.multiplier_latency + levels * config.adder_latency;
}

void append_reduction(std::vector<Step>& steps, const DpPipelineConfig& config) {
  const auto levels = static_cast<std::size_t>(std::countr_zero(config.dp_width));
  for (std::size_t level = 0; level < levels; ++level) {
    for (std::size_t cycle = 0; cycle < config.adder_latency; ++cycle) {
      steps.push_back({Unit::reduce, level, cycle});
    }
  }
}

namespace {

// 对齐级已将无效 lane 清零。每层在模 2^33 的环中保存和，最后一次解释符号。
void compress(Register& v, unsigned rows) {
  const auto in = v.values;
  v.values.fill(0);
  unsigned i = 0, n = 0;
  for (; i + 2 < rows; i += 3) {
    const auto x = in[i], y = in[i + 1], z = in[i + 2];
    v.values[n++] = (x ^ y ^ z) & mask33;
    v.values[n++] = (((x & y) | ((x ^ y) & z)) << 1) & mask33;
  }
  for (; i < rows; ++i)
    v.values[n++] = in[i] & mask33;
  v.mask = static_cast<std::uint16_t>((1U << n) - 1);
}

void magnitude33(Register& v) {
  v.negative = (v.values[0] & sign33) != 0;
  if (v.negative)
    v.values[0] = (0 - v.values[0]) & mask33;
}

void execute_csa(Register& v, std::size_t stage, const DpPipelineConfig& config) {
  const bool         split  = config.topology == DpTopology::csa2;
  constexpr unsigned rows[] = {8, 6, 4, 3};
  const unsigned     layers = split ? 2 : 1;
  if (stage * layers < 4) {
    for (unsigned i = 0; i < layers; ++i)
      compress(v, rows[stage * layers + i]);
    return;
  }
  auto& a = v.values[0];
  auto& b = v.values[1];
  if (stage == 5) {
    if (!split)
      magnitude33(v);
    const auto policy = config.reduction;
    a                 = normalize_aligned(a, 0, v.exponent, v.special, policy);
    if (!v.special && v.negative)
      a |= PartialBits{1} << (31 + policy.guard_bits);
    v.negative = false;
  } else if (!split) {
    a      = (a + b) & mask33;
    b      = 0;
    v.mask = 1;
  } else if (stage == 2) {
    const auto sum = (a & 0xffff) + (b & 0xffff);
    v.carry        = (sum >> 16) != 0;
    a              = (a & ~PartialBits{0xffff}) | (sum & 0xffff);
    b >>= 16;
  } else if (stage == 3) {
    const auto hi = (a >> 16) + b + v.carry;
    a             = ((hi << 16) & mask33) | (a & 0xffff);
    v.carry       = false;
    b             = 0;
    v.mask        = 1;
  } else {
    magnitude33(v);
  }
}

}  // namespace

void execute(Register& value, const Step& step, const DpPipelineConfig& config) {
  const auto width  = config.dp_width;
  const auto policy = config.reduction;
  if (step.unit == Unit::reduce && config.topology != DpTopology::binary) {
    execute_csa(value, 2 * step.level + step.cycle, config);
    return;
  }
  if (step.cycle != 0)
    return;
  if (step.unit == Unit::multiply) {
    for (std::size_t lane = 0; lane < width; ++lane) {
      if ((value.mask & (1U << lane)) != 0) {
        value.values[lane] =
            encode_dp_product(multiply_fp16(value.request.a[lane], value.request.b[lane]), policy);
      }
    }
  } else if (step.unit == Unit::align) {
    auto aligned =
        align_products(std::span(value.values).first(value.request.active_lanes), policy);
    std::copy(aligned.upper.begin(), aligned.upper.end(), value.upper.begin());
    std::copy(aligned.values.begin(), aligned.values.end(), value.values.begin());
    value.exponent = aligned.exponent;
    value.special  = aligned.special;
  } else if (step.unit == Unit::reduce) {
    const auto previous = value;
    value.values.fill(0);
    value.upper.fill(0);
    value.mask = 0;
    for (std::size_t lane = 0; lane < (width >> (step.level + 1)); ++lane) {
      const bool left  = (previous.mask & (1U << (2 * lane))) != 0;
      const bool right = (previous.mask & (1U << (2 * lane + 1))) != 0;
      if (left || right) {
        value.mask |= static_cast<std::uint16_t>(1U << lane);
        const auto a = previous.values[2 * lane], b = previous.values[2 * lane + 1];
        if (policy.mode == DpReduction::fixed) {
          const auto sum     = a + b;
          value.upper[lane]  = previous.upper[2 * lane] + previous.upper[2 * lane + 1] + (sum < a);
          value.values[lane] = sum;
        } else if (!left || !right)
          value.values[lane] = left ? a : b;
        else if (policy.aligned())
          value.values[lane] = a + b;
        else
          value.values[lane] = MmaArithmetic::add(a, b, policy.guard_bits);
      }
    }
    if (policy.aligned() && step.level == 2)
      value.values[0] =
          normalize_aligned(value.values[0], value.upper[0], value.exponent, value.special, policy);
  }
}

// raw27 RTZ 仅由非零有限项决定基准指数，保留七位额外移位空间。
int raw_exponent(const Register& v) {
  unsigned maximum = 0;
  for (unsigned i = 0; i < v.request.active_lanes; ++i) {
    const auto code = static_cast<unsigned>((v.values[i] >> 22) & 63);
    if (code <= 58 && (v.values[i] & 0x3fffff))
      maximum = std::max(maximum, code);
  }
  return static_cast<int>(maximum) - 48 - raw_extra;
}

}  // namespace dp_detail::legacy
}  // namespace tcmodel
