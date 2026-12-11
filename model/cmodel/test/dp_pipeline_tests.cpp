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
  for (const auto config :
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
}

/** @brief 用数值原语构造部分和参考；不加入 C，以保留负零。 */
DpOutput reference(const DpInput& input) {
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
  explicit Harness(DpPipelineConfig config) : pipeline("dp", config) {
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
  check(sample.output == expected.front().output, "部分和或请求标记与参考不一致");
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
      expected.push_back({reference(*pending), sample.cycle});
      pending.reset();
      ++sent;
    }
    if (sent == count && received == count)
      break;
  }
  check(sent == count && received == count && expected.empty(), "连续输入或空泡测试未完成");
}

/** @brief 输出阻塞后仍填满剩余空闲级，验证逐级反压而非全流水线冻结。 */
void elasticity(Harness& harness, std::size_t width, std::mt19937& random) {
  harness.clear();
  std::deque<Expected> expected;
  const auto           capacity = harness.pipeline.latency();
  auto                 first    = request(1000, width, random);
  const auto           accepted = harness.step(first, false);
  check(accepted.accepted, "空流水线未接收首项");
  expected.push_back({reference(first), accepted.cycle});
  for (std::size_t tick = 0; tick < capacity; ++tick)
    (void)harness.step(std::nullopt, false);
  const auto held = harness.output.read();
  check(harness.out_valid.read(), "首项未推进到输出级");
  for (std::size_t index = 1; index < capacity; ++index) {
    auto       value  = request(1000 + index, width, random);
    const auto sample = harness.step(value, false);
    check(sample.valid && sample.output == held, "阻塞时输出改变");
    check(sample.accepted, "输出阻塞后未利用其余空闲寄存级");
    expected.push_back({reference(value), sample.cycle});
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
  expected.push_back({reference(extra), sample.cycle});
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
      expected.push_back({reference(*pending), sample.cycle});
      pending.reset();
    }
  }
  check(flushed != 0, "运行中复位未覆盖在途数据");
  for (std::size_t tick = 0; tick < 2 * harness.pipeline.latency() * ii; ++tick) {
    const auto sample = harness.step(pending, true);
    retire(sample, expected, harness.pipeline.latency(), false);
    if (sample.accepted) {
      expected.push_back({reference(*pending), sample.cycle});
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
      expected.push_back({reference(*pending), sample.cycle});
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
    if (argc != 4 && argc != 6)
      throw std::invalid_argument("需要宽度、乘法延迟和加法延迟");
    DpPipelineConfig config{std::stoul(argv[1]), std::stoul(argv[2]), std::stoul(argv[3])};
    if (argc == 6) {
      config.multiplier_ii = std::stoul(argv[4]);
      config.adder_ii      = std::stoul(argv[5]);
    }
    configurations();
    Harness    harness(config);
    const auto levels = config.dp_width == 4 ? 2 : config.dp_width == 8 ? 3 : 4;
    check(harness.pipeline.latency() == 1 + config.multiplier_latency +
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
    if (argc == 6) {
      initiation(harness, config, random);
      random_traffic(harness, config.dp_width, random,
                     std::max(config.multiplier_ii, config.adder_ii));
      return 0;
    }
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
