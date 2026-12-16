#include <tcmodel/cmodel/dp_pipeline.hpp>

#include <deque>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace tcmodel;

/** @brief 不依赖 NDEBUG 的测试断言。 */
void check(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

/** @brief 验证配置在创建 SystemC 对象前拒绝非法宽度及延迟。 */
void configurations() {
  for (const auto& config :
       {DpPipelineConfig{3, 1, 1}, DpPipelineConfig{4, 0, 1}, DpPipelineConfig{4, 1, 0},
        DpPipelineConfig{16, 1, std::numeric_limits<std::size_t>::max()}}) {
    bool rejected = false;
    try {
      (void)config.latency();
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "非法流水线配置未被拒绝");
  }
  DpPipelineConfig config{8, 1, 2};
  config.topology  = DpTopology::fixed_csa;
  config.reduction = {DpReduction::fixed, 0};
  auto reject      = [](const DpPipelineConfig& c) {
    try {
      (void)c.latency();
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("非法集中负号修正配置未被拒绝");
  };
  config.csa_cycles = 0;
  reject(config);
  config.csa_cycles = 3;
  reject(config);
  config.csa_cycles = 1;
  config.topology   = DpTopology::raw_csa;
  reject(config);
  config.reduction = {DpReduction::raw, 4, 27, AlignRounding::rne};
  reject(config);
  config.topology  = DpTopology::binary;
  config.reduction = {DpReduction::deferred, 4};
  reject(config);
}

// 参考路径逐项用 96 位补码加减，不使用被测压缩器。
void accumulate(CarrySavePair& expected, const DpInput& input) {
  for (unsigned i = 0; i < input.active_lanes; ++i) {
    const auto p = multiply_fp16(input.a[i], input.b[i]);
    expected.all_neg_zero &= p.classification == FloatClass::zero && p.sign;
    expected.nan |= p.classification == FloatClass::nan;
    expected.neg_inf |= p.classification == FloatClass::infinity && p.sign;
    expected.pos_inf |= p.classification == FloatClass::infinity && !p.sign;
    if (!p.significand)
      continue;
    const auto shift = p.exponent + 48;
    const auto lo    = std::uint64_t(p.significand) << shift;
    const auto hi =
        shift ? static_cast<std::uint32_t>(std::uint64_t(p.significand) >> (64 - shift)) : 0U;
    auto& value = expected.sum;
    if (p.sign) {
      value.high -= hi + (value.low < lo);
      value.low -= lo;
    } else {
      value.low += lo;
      value.high += hi + (value.low < lo);
    }
    value.high &= 0x7fffff;
  }
}

CarrySavePair collapse(CarrySavePair v) {
  check(!(v.carry.low & 1) && ((v.sum.high | v.carry.high) < (1U << 23)),
        "CSA 未保持 87 位或进位未左移");
  v.sum   = cpa87(v);
  v.carry = {};
  check(pack_csa87(normalize_csa87(v.sum, v)) == round_csa87(v.sum, v),
        "规格化或舍入与独立参考不符");
  return v;
}

/** @brief 用数值原语构造部分和参考；不加入 C，以保留负零。 */
DpOutput reference(const DpInput& input, ReductionPolicy policy) {
  if (policy.mode == DpReduction::deferred) {
    CarrySavePair expected;
    expected.all_neg_zero = true;
    accumulate(expected, input);
    return {0, input.tag, expected};
  }
  if (policy.mode == DpReduction::fixed) {
    const auto d =
        evaluate_dot(std::span(input.a).first(input.active_lanes),
                     std::span(input.b).first(input.active_lanes), 0x80000000U, {8, false, policy});
    return {d.exact, input.tag};
  }
  if (policy.aligned()) {
    std::array<PartialBits, 8> lanes{};
    for (unsigned i = 0; i < input.active_lanes; ++i)
      lanes[i] = encode_dp_product(multiply_fp16(input.a[i], input.b[i]), policy);
    auto        aligned = align_products(std::span(lanes).first(input.active_lanes), policy);
    PartialBits sum     = 0;
    for (auto x : aligned.values)
      sum += x;
    return {normalize_aligned(sum, 0, aligned.exponent, aligned.special, policy), input.tag};
  }
  std::vector<Fp32Bits> products;
  for (unsigned index = 0; index < input.active_lanes; ++index) {
    products.push_back(multiply_fp16(input.a[index], input.b[index]).bits);
  }
  return {reduce_fp32(products), input.tag};
}

/** @brief 生成有效数量、特殊值及随机位编码组合，未使用位置放置 0×Inf。 */
DpInput request(std::uint64_t tag, std::size_t width, std::mt19937& random) {
  DpInput value;
  value.tag          = tag;
  value.active_lanes = static_cast<unsigned>(tag % width + 1);
  value.b.fill(0x7c00);
  const auto scenario = (tag / width) % 10;
  for (unsigned lane = 0; lane < value.active_lanes; ++lane) {
    value.a[lane] = static_cast<Fp16Bits>(random());
    value.b[lane] = static_cast<Fp16Bits>(random());
    switch (scenario) {
      case 0:
        value.a[lane] = 0x3c00;
        value.b[lane] = 0x3c00;
        break;
      case 1:
        value.a[lane] = 0x8000;
        value.b[lane] = 0x3c00;
        break;
      case 2:
        value.a[lane] = 0;
        value.b[lane] = 0x7c00;
        break;
      case 3:
        value.a[lane] = lane % 2 == 0 ? 0x7c00 : 0xfc00;
        value.b[lane] = 0x3c00;
        break;
      case 4:
        value.a[lane] = 0x7c01;
        value.b[lane] = 0x3c00;
        break;
      case 5:
        value.a[lane] = 1;
        value.b[lane] = 1;
        break;
      case 6:
        value.a[lane] = 0x7bff;
        value.b[lane] = 0x7bff;
        break;
      case 7: {
        constexpr Fp16Bits a[]{0x6c00, 0x3c00, 0xec00, 0x3c00};
        constexpr Fp16Bits b[]{0x6c00, 0x3c00, 0x6c00, 0x3c00};
        value.a[lane] = a[lane % 4];
        value.b[lane] = b[lane % 4];
        break;
      }
      default:
        break;
    }
  }
  return value;
}

/** @brief 在时钟沿之前采样的端口与握手结果。 */
struct Sample {
  std::size_t cycle{};        ///< 从零开始的测试时钟沿编号。
  bool        ready{};        ///< 输入就绪状态。
  bool        valid{};        ///< 输出有效状态。
  bool        accepted{};     ///< 本拍是否接收输入。
  bool        transferred{};  ///< 本拍是否输出结果。
  DpOutput    output{};       ///< 时钟沿前的响应数据。
};

/** @brief 以三个仿真时间步完成驱动、上升沿和下降沿，消除测试平台的采样竞争。 */
struct Harness {
  sc_core::sc_signal<bool>     clk{"clk"};
  sc_core::sc_signal<bool>     reset{"reset"};
  sc_core::sc_signal<bool>     in_valid{"in_valid"};
  sc_core::sc_signal<bool>     in_ready{"in_ready"};
  sc_core::sc_signal<DpInput>  input{"input"};
  sc_core::sc_signal<bool>     out_valid{"out_valid"};
  sc_core::sc_signal<bool>     out_ready{"out_ready"};
  sc_core::sc_signal<DpOutput> output{"output"};
  DpPipeline                   pipeline;
  std::size_t                  cycle{};

  /** @brief 创建并绑定被测模块，整个进程只创建一个测试平台。 */
  ReductionPolicy policy;
  DpOutput reference(const DpInput& v) const { return ::reference(v, policy); }
  explicit Harness(DpPipelineConfig config) : pipeline("dp", config), policy(config.reduction) {
    pipeline.clk(clk);
    pipeline.reset(reset);
    pipeline.in_valid(in_valid);
    pipeline.in_ready(in_ready);
    pipeline.input(input);
    pipeline.out_valid(out_valid);
    pipeline.out_ready(out_ready);
    pipeline.output(output);
  }

  /** @brief 驱动一拍并返回上升沿前的握手，不读取该沿尚未提交的寄存器新值。 */
  Sample step(const std::optional<DpInput>& value, bool sink_ready, bool resetting = false) {
    reset.write(resetting);
    in_valid.write(value.has_value());
    if (value)
      input.write(*value);
    out_ready.write(sink_ready);
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    Sample sample{cycle++,
                  in_ready.read(),
                  out_valid.read(),
                  !resetting && value.has_value() && in_ready.read(),
                  !resetting && out_valid.read() && sink_ready,
                  output.read()};
    if (resetting)
      check(!sample.ready && !sample.valid, "复位期间仍允许握手");
    clk.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    return sample;
  }

  /** @brief 使用一个有效时钟沿清空全部在途任务。 */
  void clear() { (void)step(std::nullopt, true, true); }
};

/** @brief 记录一个已接收请求的参考结果和接收拍号。 */
struct Expected {
  DpOutput    output{};  ///< 数值与标记参考。
  std::size_t cycle{};   ///< 输入握手拍号。
};

/** @brief 核验输出顺序、最早完成拍及数值，并移除已完成项。 */
void retire(const Sample& sample, std::deque<Expected>& expected, std::size_t latency,
            bool fixed_latency) {
  if (!sample.transferred)
    return;
  check(!expected.empty(), "出现无对应输入的输出");
  auto out = sample.output;
  if (out.pair != CarrySavePair{})
    out.pair = collapse(out.pair);
  check(out == expected.front().output, "部分和或请求标记与参考不一致");
  const auto elapsed = sample.cycle - expected.front().cycle;
  check(fixed_latency ? elapsed == latency : elapsed >= latency, "流水线握手延迟错误");
  expected.pop_front();
}

/** @brief 无反压时检查逐拍发射、全部有效输入数量、特殊值及空泡的固定延迟。 */
void timing(Harness& harness, std::size_t width, bool bubbles, std::mt19937& random) {
  harness.clear();
  std::deque<Expected>   expected;
  const auto             count    = width * 12;
  std::size_t            sent     = 0;
  std::size_t            received = 0;
  std::optional<DpInput> pending;
  for (std::size_t tick = 0; tick < count * 3 + harness.pipeline.latency(); ++tick) {
    if (!pending && sent < count && (!bubbles || tick % 3 != 1)) {
      pending = request(sent, width, random);
    }
    const auto sample = harness.step(pending, true);
    check(sample.ready, "无反压时未能保持每拍接收能力");
    retire(sample, expected, harness.pipeline.latency(), true);
    if (sample.transferred)
      ++received;
    if (sample.accepted) {
      expected.push_back({harness.reference(*pending), sample.cycle});
      pending.reset();
      ++sent;
    }
    if (sent == count && received == count)
      break;
  }
  check(sent == count && received == count && expected.empty(), "连续输入或空泡测试未完成");
}

/** @brief 全部 256 个符号排列、低位抵消和连续 64 项极值。逐次验证跨组两行之和。 */
void signed_groups(Harness& h, std::mt19937& random) {
  h.clear();
  std::deque<DpInput> queue;
  CarrySavePair       state, exact;
  for (unsigned tick = 0; tick < 4096 + h.pipeline.latency(); ++tick) {
    std::optional<DpInput> input;
    if (tick < 4096) {
      auto& x        = input.emplace();
      x.tag          = tick;
      x.active_lanes = 8;
      for (unsigned i = 0; i < 8; ++i) {
        if (tick < 256) {
          // 正负极值与非正规数构成跨字进位，低位在大数抵消后参与舍入。
          constexpr Fp16Bits base[]{0x7bff, 0x7bff, 0x3c00, 0x3c00, 0x0400, 0x0400, 1, 1};
          x.a[i] = static_cast<Fp16Bits>(base[i] | (((tick >> i) & 1U) << 15));
          x.b[i] = base[i];
        } else if (tick < 272) {
          x.a[i] = tick < 264 ? 0x7bff : 0xfbff;
          x.b[i] = 0x7bff;
        } else if (tick < 280) {
          x.a[i] = x.b[i] = i == 0 ? 0x3c00 : i == 1 ? 0x0c00 : 0;
          if (tick & 1)
            x.a[2] = x.b[2] = 1;
          if (tick & 2) {
            x.a[3] = 0x1000;
            x.b[3] = 0x0c00;
          }
          if (tick & 4)
            for (auto& lane : x.a)
              lane ^= 0x8000;
        } else if (tick < 280 + 2 * 59) {
          // 两种符号逐一覆盖偏置移位码 0..58，包括跨字进位和最高有效位 bit79。
          const unsigned offset = (tick - 280) / 2;
          const unsigned a      = std::min(29U, offset);
          x.a[i] = static_cast<Fp16Bits>(((a + 1) << 10) | 0x3ff | ((tick & 1) << 15));
          x.b[i] = static_cast<Fp16Bits>(((offset - a + 1) << 10) | (0x3ff - i));
        } else {
          x.a[i] = static_cast<Fp16Bits>(random());
          x.b[i] = static_cast<Fp16Bits>(random());
        }
      }
    }
    const auto sample = h.step(input, true);
    check(sample.accepted == input.has_value(), "连续发射受到阻塞");
    if (input)
      queue.push_back(*input);
    check(sample.transferred == (tick >= h.pipeline.latency()), "连续发射延迟错误");
    if (!sample.transferred)
      continue;
    const auto& x   = queue.front();
    auto        out = sample.output;
    if (h.policy.mode == DpReduction::deferred) {
      if (x.tag % 8 == 0) {
        state              = out.pair;
        exact              = {};
        exact.all_neg_zero = true;
      } else
        state = merge_csa87(state, out.pair);
      accumulate(exact, x);
      check(collapse(state) == exact, "在线 CSA 跨组值错误");
      out.pair = collapse(out.pair);
    }
    check(out == h.reference(x), "集中补偿数值或标记错误");
    queue.pop_front();
  }
  check(queue.empty(), "符号组合测试未排空");
}

/** @brief 输出阻塞后仍填满剩余空闲级，验证逐级反压而非全流水线冻结。 */
void elasticity(Harness& harness, std::size_t width, std::mt19937& random) {
  harness.clear();
  std::deque<Expected> expected;
  const auto           capacity = harness.pipeline.latency();
  auto                 first    = request(1000, width, random);
  const auto           accepted = harness.step(first, false);
  check(accepted.accepted, "空流水线未接收首项");
  expected.push_back({harness.reference(first), accepted.cycle});
  for (std::size_t tick = 0; tick < capacity; ++tick)
    (void)harness.step(std::nullopt, false);
  const auto held = harness.output.read();
  check(harness.out_valid.read(), "首项未推进到输出级");
  for (std::size_t index = 1; index < capacity; ++index) {
    auto       value  = request(1000 + index, width, random);
    const auto sample = harness.step(value, false);
    check(sample.valid && sample.output == held, "阻塞时输出改变");
    check(sample.accepted, "输出阻塞后未利用其余空闲寄存级");
    expected.push_back({harness.reference(value), sample.cycle});
  }
  const auto extra = request(2000, width, random);
  for (int tick = 0; tick < 6; ++tick) {
    const auto sample = harness.step(extra, false);
    check(!sample.ready && !sample.accepted, "满流水线仍接收请求");
    check(sample.valid && sample.output == held, "持续反压时输出不稳定");
  }
  auto sample = harness.step(extra, true);
  check(sample.accepted && sample.transferred, "满流水线不能同拍送出并接收");
  retire(sample, expected, capacity, false);
  expected.push_back({harness.reference(extra), sample.cycle});
  while (!expected.empty()) {
    sample = harness.step(std::nullopt, true);
    check(sample.transferred, "解除反压后满流水线出现非预期空泡");
    retire(sample, expected, capacity, false);
  }
  check(!harness.step(std::nullopt, true).valid, "排空后仍有额外输出");
}

/** @brief 随机组合输入空泡、持续反压及运行中复位，检查无丢失、无重复和稳定输出。 */
void random_traffic(Harness& harness, std::size_t width, std::mt19937& random, std::size_t ii = 1) {
  harness.clear();
  std::deque<Expected>    expected;
  std::optional<DpInput>  pending;
  std::optional<DpOutput> blocked;
  std::uint64_t           tag     = 10000;
  std::size_t             flushed = 0;
  for (std::size_t tick = 0; tick < 2000; ++tick) {
    const bool resetting = tick == 67 || tick == 83 || tick == 400 || tick == 700 || tick == 1500;
    if (!pending && random() % 5 != 0)
      pending = request(tag++, width, random);
    const bool sink_ready = tick % 100 >= 20 && random() % 3 != 0;
    const auto sample     = harness.step(pending, sink_ready, resetting);
    if (resetting) {
      flushed += expected.size();
      expected.clear();
      pending.reset();
      blocked.reset();
      continue;
    }
    if (blocked)
      check(sample.valid && sample.output == *blocked, "反压保持的数据或标记变化");
    blocked = sample.valid && !sink_ready ? std::optional<DpOutput>(sample.output) : std::nullopt;
    retire(sample, expected, harness.pipeline.latency(), false);
    if (sample.accepted) {
      expected.push_back({harness.reference(*pending), sample.cycle});
      pending.reset();
    }
  }
  check(flushed != 0, "运行中复位未覆盖在途数据");
  for (std::size_t tick = 0; tick < 2 * harness.pipeline.latency() * ii; ++tick) {
    const auto sample = harness.step(pending, true);
    retire(sample, expected, harness.pipeline.latency(), false);
    if (sample.accepted) {
      expected.push_back({harness.reference(*pending), sample.cycle});
      pending.reset();
    }
  }
  check(expected.empty(), "排空后仍缺少已接收请求的结果");
  check(!harness.step(std::nullopt, true).valid, "排空后出现重复输出");

  harness.clear();
  auto value = request(50000, width, random);
  check(harness.step(value, false).accepted, "复位测试输入未接收");
  for (std::size_t tick = 0; tick < harness.pipeline.latency(); ++tick) {
    (void)harness.step(std::nullopt, false);
  }
  check(harness.out_valid.read(), "复位未覆盖被反压阻塞的输出");
  harness.clear();
  for (std::size_t tick = 0; tick < 2 * harness.pipeline.latency() * ii; ++tick) {
    check(!harness.step(std::nullopt, true).valid, "复位前的任务在复位后重新输出");
  }
}

/** @brief 持续输入下各运算入口遵循启动间隔，且反压后数值与标记仍正确。 */
void initiation(Harness& harness, const DpPipelineConfig& config, std::mt19937& random) {
  harness.clear();
  std::deque<Expected>       expected;
  std::size_t                sent = 0, received = 0;
  std::optional<DpInput>     pending;
  std::optional<std::size_t> last;
  for (std::size_t tick = 0; tick < 3000 && received < 80; ++tick) {
    if (!pending && sent < 80)
      pending = request(sent, config.dp_width, random);
    const auto sample = harness.step(pending, true);
    retire(sample, expected, harness.pipeline.latency(), false);
    if (sample.transferred) {
      if (last)
        check(sample.cycle - *last >= std::max(config.multiplier_ii, config.adder_ii),
              "运算启动间隔未限制持续吞吐");
      last = sample.cycle;
      ++received;
    }
    if (sample.accepted) {
      expected.push_back({harness.reference(*pending), sample.cycle});
      pending.reset();
      ++sent;
    }
  }
  check(sent == 80 && received == 80, "启动间隔配置下流水线未排空");
}

}

/** @brief 每次进程验证一种宽度与算术延迟配置，覆盖完整流水线协议。 */
int sc_main(int argc, char** argv) {
  try {
    if (argc != 4 && argc != 6 && argc != 8 && argc != 9)
      throw std::invalid_argument("需要宽度、乘法延迟和加法延迟");
    DpPipelineConfig config{std::stoul(argv[1]), std::stoul(argv[2]), std::stoul(argv[3])};
    if (argc == 9) {
      const std::string layout = argv[8];
      if (layout == "h31_l32")
        config.csa_layout = CsaLayout::h31_l32;
      else if (layout == "h15_l24")
        config.csa_layout = CsaLayout::h15_l24;
      else if (layout != "compact" && layout != "replicated")
        throw std::invalid_argument("未知 CSA 布局");
      else
        config.csa_layout = layout == "compact" ? CsaLayout::compact : CsaLayout::replicated;
    }
    if (argc == 8 && (std::string(argv[6]) == "native" || std::string(argv[6]) == "carry" ||
                      std::string(argv[6]) == "pair")) {
      config.k16_bits    = static_cast<unsigned>(std::stoul(argv[7]));
      config.carry_first = std::string(argv[6]) == "carry";
      config.native16    = std::string(argv[6]) == "native" || config.carry_first;
      config.topology    = DpTopology::fixed_csa;
      config.reduction   = {DpReduction::deferred, 4};
      if (config.carry_first) {
        config = DpPipelineConfig::fp16_dp16();
        check(config.dp_width == 16 && config.native16 && config.carry_first &&
                  config.k16_bits == 85 && config.multiplier_ii == 1 && config.adder_ii == 1 &&
                  config.input_copy_bits() == 64 &&
                  config.stage_bits() == std::vector<unsigned>{800, 908, 492, 172} &&
                  512 + config.input_copy_bits() + config.data_bits() == 2948,
              "DP16 基线配置漂移");
      }
      Harness h(config);
      h.clear();
      std::mt19937 rng(165);
      const auto   latency = config.native16 ? 5U : 6U;
      check(h.pipeline.latency() == latency && config.stage_bits().size() + 1 == latency,
            "K16 延迟错误");
      DpInput probe{};
      probe.active_lanes = 16;
      for (unsigned i = 1; i <= latency; ++i) {
        probe.tag = i;
        check(h.step(probe, false).accepted, "K16 空槽未能吸收输入");
      }
      probe.tag = 99;
      for (unsigned wait = 0; wait < 9; ++wait) {
        const auto step = h.step(probe, false);
        check(!step.ready && step.valid && step.output.tag == 1, "K16 满流水反压错误");
        const auto stages = h.pipeline.k16_stages();
        check(stages.size() == latency, "K16 级数错误");
        for (unsigned i = 0; i < latency; ++i) {
          const auto& s    = stages[i];
          const auto  mask = i < 3 ? 0xffff : i == 3 ? 63 : i + 1 == latency ? 3 : 15;
          check(s.valid && !s.ready && s.tag == latency - i && s.mask == mask,
                "K16 停顿时级间状态错误");
        }
      }
      const auto resume = h.step(probe, true);
      check(resume.accepted && resume.transferred && resume.output.tag == 1, "K16 满流水恢复错误");
      const auto moved = h.pipeline.k16_stages();
      for (unsigned i = 0; i < latency; ++i)
        check(moved[i].valid && moved[i].tag == (i ? latency + 1 - i : 99), "K16 恢复后标签错误");
      h.clear();
      for (const auto& stage : h.pipeline.k16_stages())
        check(!stage.valid, "K16 复位未冲刷所有级");
      std::deque<Expected>    q;
      std::optional<DpInput>  pending;
      std::optional<DpOutput> held;
      unsigned                sent = 0;
      for (unsigned t = 0; t < 10000 && (sent < 4096 || !q.empty()); ++t) {
        if (t == 177) {
          h.clear();
          q.clear();
          held.reset();
        }
        if (!pending && sent < 4096) {
          auto& x        = pending.emplace();
          x.active_lanes = 16;
          x.tag          = sent;
          for (unsigned i = 0; i < 16; ++i) {
            x.a[i] = static_cast<Fp16Bits>(rng());
            x.b[i] = static_cast<Fp16Bits>(rng());
            if (sent < 4) {
              x.a[i] = sent < 2 ? 0x7bff : 0x8000;
              x.b[i] = sent == 1 ? 0xfbff : 0x7bff;
            }
          }
        }
        auto sample = h.step(pending, t < 128 || rng() % 4);
        if (t < 128)
          check(sample.ready && sample.transferred == (t >= latency), "连续发射或延迟错误");
        if (held)
          check(sample.valid && sample.output == *held, "反压结果变化");
        held.reset();
        if (sample.valid && !sample.transferred)
          held = sample.output;
        if (sample.transferred) {
          auto& p = sample.output.pair;
          check(!(p.carry.low & 1), "Carry 列权错误");
          check((p.sum.high | p.carry.high) < (1U << (config.k16_bits - 64)), "高位越界");
          auto value = cpa87(p);
          if (config.k16_bits == 85) {
            value.high &= 0x1fffffU;
            if (value.high & 0x100000U)
              value.high |= 0x600000U;
          }
          p.sum   = value;
          p.carry = {};
          retire(sample, q, latency, t < 128);
        }
        if (sample.accepted) {
          q.push_back({h.reference(*pending), sample.cycle});
          ++sent;
          pending.reset();
        }
      }
      check(q.empty() && sent == 4096, "未排空 K16");
      return 0;
    }
    if (argc >= 8) {
      const std::string name = argv[6];
      if (name == "fixed-csa" || name == "raw-csa" || name == "deferred-cpa") {
        config.csa_cycles = std::stoul(argv[7]);
        config.topology   = name == "raw-csa" ? DpTopology::raw_csa : DpTopology::fixed_csa;
        config.reduction  = name == "raw-csa"        ? ReductionPolicy{DpReduction::raw, 4}
                            : name == "deferred-cpa" ? ReductionPolicy{DpReduction::deferred, 4}
                                                     : ReductionPolicy{DpReduction::fixed, 0};
      } else {
        config.align_latency = 2;
        config.reduction     = {DpReduction::raw, static_cast<unsigned>(std::stoul(argv[7]))};
        config.topology      = name == "binary" ? DpTopology::binary
                               : name == "csa4" ? DpTopology::csa4
                                                : DpTopology::csa2;
      }
    }
    if (argc >= 6) {
      config.multiplier_ii = std::stoul(argv[4]);
      config.adder_ii      = std::stoul(argv[5]);
    }
    configurations();
    Harness    harness(config);
    const auto levels = config.dp_width == 4 ? 2 : config.dp_width == 8 ? 3 : 4;
    if (config.fused_csa()) {
      const auto ticks =
          config.csa_cycles + (config.reduction.mode == DpReduction::deferred ? 3U : 6U);
      check(harness.pipeline.latency() == ticks && config.stage_bits().size() + 1 == ticks,
            "集中修正延迟错误");
    } else
      check(harness.pipeline.latency() ==
                1 + config.multiplier_latency +
                    (config.reduction.aligned() ? config.align_latency : 0) +
                    static_cast<std::size_t>(levels) * config.adder_latency,
            "实例总延迟错误");
    bool rejected = false;
    try {
      harness.pipeline.trace(nullptr);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    check(rejected, "空波形文件未被拒绝");
    std::mt19937 random(0xd016);
    if (config.adder_ii > 1 || config.multiplier_ii > 1) {
      initiation(harness, config, random);
      random_traffic(harness, config.dp_width, random,
                     std::max(config.multiplier_ii, config.adder_ii));
      return 0;
    }
    if (config.fused_csa())
      signed_groups(harness, random);
    timing(harness, config.dp_width, false, random);
    timing(harness, config.dp_width, true, random);
    elasticity(harness, config.dp_width, random);
    random_traffic(harness, config.dp_width, random);
    std::cout << "DP" << config.dp_width << "，延迟=" << harness.pipeline.latency()
              << "：数值、逐拍时序、弹性反压及复位测试通过\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
