#include <tcmodel/cmodel/dp_pipeline.hpp>

#include <deque>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

/** @brief 返回示例请求的数值参考，不执行额外的 C 累加。 */
tcmodel::DpOutput expected(const tcmodel::DpInput& input) {
  std::vector<tcmodel::Fp32Bits> products;
  for (unsigned index = 0; index < input.active_lanes; ++index) {
    products.push_back(tcmodel::multiply_fp16(input.a[index], input.b[index]).bits);
  }
  return {tcmodel::reduce_fp32(products), input.tag};
}

/** @brief 生成全宽、尾部、负零及无穷相关的四项示例请求。 */
std::vector<tcmodel::DpInput> requests(std::size_t width) {
  std::vector<tcmodel::DpInput> values(4);
  for (std::size_t index = 0; index < values.size(); ++index) {
    values[index].tag          = index;
    values[index].active_lanes = static_cast<unsigned>(width);
    values[index].a.fill(0x3c00);
    values[index].b.fill(0x3c00);
  }
  values[1].active_lanes = 3;
  values[1].a[0]         = 0x6c00;
  values[1].b[0]         = 0x6c00;
  values[1].a[2]         = 0xec00;
  values[1].b[2]         = 0x6c00;
  values[2].active_lanes = 1;
  values[2].a[0]         = 0x8000;
  values[3].a[0]         = 0;
  values[3].b[0]         = 0x7c00;
  return values;
}

// 只在示例的校验端合并两行。四个定向向量分别为 16、14、全负零和 0×∞。
bool check_pair(const tcmodel::DpOutput& out, std::uint64_t tag) {
  const auto& p = out.pair;
  if (out.tag != tag || out.partial || p.pos_inf || p.neg_inf || p.nan != (tag == 3) ||
      p.all_neg_zero != (tag == 2) || (p.carry.low & 1) || (p.sum.high | p.carry.high) >= 1U << 21)
    return false;
  if (p.nan)
    return true;
  const auto sum     = tcmodel::cpa87(p);
  const auto integer = tag == 0 ? 16ULL : tag == 1 ? 14ULL : 0ULL;
  return !(sum.high & 0x1fffffU) && sum.low == (integer << 48);
}

}

/** @brief 演示逐拍握手与反压，可通过 --vcd 前缀导出全部级间波形。 */
int sc_main(int argc, char** argv) {
  try {
    tcmodel::DpPipelineConfig config;
    bool                      native = true;
    std::string               waveform;
    for (int index = 1; index < argc; ++index) {
      const std::string option = argv[index];
      if (option == "--help") {
        std::cout
            << "用法：cmodel_demo [--dp fp16-k16|4|8|16] [--mul-latency 拍数] [--add-latency 拍数] "
               "[--vcd 文件前缀]\n";
        return 0;
      }
      if (++index >= argc)
        throw std::invalid_argument("参数缺少取值");
      if (option == "--vcd")
        waveform = argv[index];
      else if (option == "--dp") {
        native = std::string(argv[index]) == "fp16-k16";
        if (!native)
          config.dp_width = std::stoul(argv[index]);
      } else if (option == "--mul-latency")
        config.multiplier_latency = std::stoul(argv[index]);
      else if (option == "--add-latency")
        config.adder_latency = std::stoul(argv[index]);
      else
        throw std::invalid_argument("未知参数：" + option);
    }
    if (native) {
      if (config.multiplier_latency != 1 || config.adder_latency != 1)
        throw std::invalid_argument("原生 DP16 固定五拍，请为通用树显式指定数字宽度");
      config = tcmodel::DpPipelineConfig::fp16_dp16();
    }
    sc_core::sc_signal<bool> clk("clk"), reset("reset"), in_valid("in_valid"), in_ready("in_ready");
    sc_core::sc_signal<bool> out_valid("out_valid"), out_ready("out_ready");
    sc_core::sc_signal<tcmodel::DpInput>  input("input");
    sc_core::sc_signal<tcmodel::DpOutput> output("output");
    tcmodel::DpPipeline                   pipeline("dp", config);
    pipeline.clk(clk);
    pipeline.reset(reset);
    pipeline.in_valid(in_valid);
    pipeline.in_ready(in_ready);
    pipeline.input(input);
    pipeline.out_valid(out_valid);
    pipeline.out_ready(out_ready);
    pipeline.output(output);
    std::unique_ptr<sc_core::sc_trace_file, decltype(&sc_core::sc_close_vcd_trace_file)> trace(
        waveform.empty() ? nullptr : sc_core::sc_create_vcd_trace_file(waveform.c_str()),
        sc_core::sc_close_vcd_trace_file);
    if (trace) {
      trace->set_time_unit(1, sc_core::SC_NS);
      pipeline.trace(trace.get());
    }

    reset.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    reset.write(false);
    auto values = requests(config.dp_width);
    if (native) {
      for (auto& v : values)
        v.active_lanes = 16;
      values[2].a.fill(0x8000);
      std::cout << "FP16 x2_r13, II=1, Sum/Carry 85 bit\n";
    }
    std::deque<tcmodel::DpOutput> scoreboard;
    std::size_t                   sent     = 0;
    std::size_t                   received = 0;
    std::cout << "DP" << config.dp_width << "，无停顿握手延迟=" << pipeline.latency() << " 拍\n";
    const auto limit = 10 * pipeline.latency() + 100;
    for (std::size_t cycle = 0; cycle < limit && received < values.size(); ++cycle) {
      in_valid.write(sent < values.size());
      if (sent < values.size())
        input.write(values[sent]);
      out_ready.write(cycle % 7 != 4 && cycle % 7 != 5);
      sc_core::sc_start(1, sc_core::SC_NS);
      std::cout << "拍 " << cycle << "：in_ready=" << in_ready.read()
                << " out_valid=" << out_valid.read() << " out_ready=" << out_ready.read();
      if (out_valid.read() && out_ready.read()) {
        if (scoreboard.empty() || (native ? !check_pair(output.read(), scoreboard.front().tag)
                                          : output.read() != scoreboard.front())) {
          throw std::runtime_error("流水线输出与数值参考不一致");
        }
        scoreboard.pop_front();
        ++received;
        std::cout << "，输出 tag=" << output.read().tag;
        if (native) {
          const auto& p = output.read().pair;
          std::cout << std::hex << std::setfill('0') << " sum=0x" << p.sum.high << std::setw(16)
                    << p.sum.low << " carry=0x" << p.carry.high << std::setw(16) << p.carry.low
                    << std::dec << " nan=" << p.nan << " all_neg_zero=" << p.all_neg_zero;
        } else
          std::cout << " partial=0x" << std::hex << std::setw(8) << std::setfill('0')
                    << output.read().partial << std::dec;
      }
      if (in_valid.read() && in_ready.read()) {
        scoreboard.push_back(native ? tcmodel::DpOutput{0, values[sent].tag}
                                    : expected(values[sent]));
        std::cout << "，接收 tag=" << values[sent++].tag;
      }
      std::cout << '\n';
      clk.write(true);
      sc_core::sc_start(1, sc_core::SC_NS);
      clk.write(false);
      sc_core::sc_start(1, sc_core::SC_NS);
    }
    if (received != values.size() || !scoreboard.empty())
      throw std::runtime_error("示例未能排空流水线");
    std::cout << "全部 4 项请求验证通过\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "错误：" << error.what() << '\n';
    return 1;
  }
}
