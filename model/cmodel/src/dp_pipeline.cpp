#include <tcmodel/cmodel/dp_pipeline.hpp>

#include <bit>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tcmodel {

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

void sc_trace(sc_core::sc_trace_file* file, const DpOutput& value, const std::string& name) {
  sc_core::sc_trace(file, value.partial, name + ".partial");
  sc_core::sc_trace(file, value.tag, name + ".tag");
}

std::size_t DpPipelineConfig::latency() const {
  if (dp_width != 4 && dp_width != 8 && dp_width != 16) {
    throw std::invalid_argument("DP 宽度必须为 4、8 或 16");
  }
  if (multiplier_latency == 0 || adder_latency == 0 || multiplier_ii == 0 || adder_ii == 0) {
    throw std::invalid_argument("乘法及加法延迟必须至少为一拍");
  }
  const auto levels  = static_cast<std::size_t>(std::countr_zero(dp_width));
  const auto maximum = std::numeric_limits<std::size_t>::max();
  if (multiplier_latency == maximum ||
      adder_latency > (maximum - 1 - multiplier_latency) / levels) {
    throw std::invalid_argument("DP 流水线总延迟溢出");
  }
  return 1 + multiplier_latency + levels * adder_latency;
}

namespace {

/** @brief 物理流水级的算术归属。 */
enum class Unit { input, multiply, reduce };

/** @brief 一个寄存级对应的运算单元、归约层及单元内拍号。 */
struct Step {
  Unit        unit{};   ///< 所属单元。
  std::size_t level{};  ///< 归约层下标，其他单元忽略。
  std::size_t cycle{};  ///< 单元内拍号；只有第零拍执行运算，后续拍保持已计算的数据。
};

/** @brief 一项在途请求的寄存器内容，无效槽不参与运算。 */
struct Register {
  bool                     valid{};    ///< 当前寄存级是否保存有效请求。
  DpInput                  request{};  ///< 原始操作数、有效数量及标记。
  std::array<Fp32Bits, 16> values{};   ///< 当前层的有效乘积或部分和。
  std::uint16_t            mask{};     ///< values 中有效位置的位掩码。

  /** @brief 比较寄存器全部状态以触发 SystemC 信号更新。 */
  bool operator==(const Register&) const = default;
};

/** @brief 为寄存器信号提供简洁的诊断文本。 */
std::ostream& operator<<(std::ostream& stream, const Register& value) {
  return stream << "{valid=" << value.valid << ", tag=" << value.request.tag << '}';
}

/** @brief 注册一个寄存级的有效位、输入、掩码及所有中间结果。 */
void sc_trace(sc_core::sc_trace_file* file, const Register& value, const std::string& name) {
  sc_core::sc_trace(file, value.valid, name + ".valid");
  tcmodel::sc_trace(file, value.request, name + ".request");
  sc_core::sc_trace(file, value.mask, name + ".mask");
  for (std::size_t lane = 0; lane < value.values.size(); ++lane) {
    sc_core::sc_trace(file, value.values[lane], name + ".value_" + std::to_string(lane));
  }
}

/** @brief 在运算单元入口完成对应运算；单元后续寄存级直接传递结果。 */
Register execute(Register value, const Step& step, std::size_t width) {
  if (!value.valid || step.cycle != 0)
    return value;
  if (step.unit == Unit::multiply) {
    for (std::size_t lane = 0; lane < width; ++lane) {
      if ((value.mask & (1U << lane)) != 0) {
        value.values[lane] = multiply_fp16(value.request.a[lane], value.request.b[lane]).bits;
      }
    }
  } else if (step.unit == Unit::reduce) {
    const auto previous = value;
    value.values.fill(0);
    value.mask = 0;
    for (std::size_t lane = 0; lane < (width >> (step.level + 1)); ++lane) {
      const bool left  = (previous.mask & (1U << (2 * lane))) != 0;
      const bool right = (previous.mask & (1U << (2 * lane + 1))) != 0;
      if (left || right) {
        value.mask |= static_cast<std::uint16_t>(1U << lane);
        value.values[lane] =
            left && right ? add_fp32(previous.values[2 * lane], previous.values[2 * lane + 1])
                          : previous.values[2 * lane + (left ? 0 : 1)];
      }
    }
  }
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
    const auto levels = static_cast<std::size_t>(std::countr_zero(config.dp_width));
    for (std::size_t level = 0; level < levels; ++level) {
      for (std::size_t cycle = 0; cycle < config.adder_latency; ++cycle) {
        steps.push_back({Unit::reduce, level, cycle});
      }
    }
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
            value.request.active_lanes > impl_->config.dp_width) {
          SC_REPORT_ERROR("tcmodel/DpPipeline", "active_lanes 必须为 1～实例宽度");
          return;
        }
        value.valid = true;
        value.mask  = static_cast<std::uint16_t>((1U << value.request.active_lanes) - 1);
      }
    } else if (ready[index]) {
      value =
          execute(impl_->registers[index - 1].read(), impl_->steps[index], impl_->config.dp_width);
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
  output.write(last.valid ? DpOutput{last.values[0], last.request.tag} : DpOutput{});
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
                                                      : "reduce";
    const auto  label = root + ".stage_" + std::to_string(index) + "_" + unit + "_" +
                       std::to_string(step.level) + "_" + std::to_string(step.cycle);
    sc_trace(file, impl_->registers[index].read(), label);
    sc_core::sc_trace(file, impl_->cooldown[index], label + ".cooldown");
  }
}

}
