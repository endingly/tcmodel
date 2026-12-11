#include <tcmodel/cmodel/mma_pipeline.hpp>

#include <algorithm>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace tcmodel;

/** @brief 与构建类型无关的验证断言。 */
void check(bool value, const std::string& message) {
  if (!value)
    throw std::runtime_error(message);
}

/** @brief 生成有限数、舍入抵消、负零及 NaN 的矩阵。 */
MmaRequest make_request(Shape shape, std::uint64_t tag, unsigned pattern = 0) {
  MmaRequest r;
  r.shape = shape;
  r.tag   = tag;
  r.a.resize(shape.m * shape.k);
  r.b.resize(shape.k * shape.n);
  r.c.resize(shape.m * shape.n);
  std::mt19937 random(static_cast<unsigned>(tag));
  for (auto& value : r.a)
    value = static_cast<Fp16Bits>((random() % 0x7c00U) | (random() & 0x8000U));
  for (auto& value : r.b)
    value = static_cast<Fp16Bits>((random() % 0x7c00U) | (random() & 0x8000U));
  if (pattern == 1) {
    std::fill(r.a.begin(), r.a.end(), 0x8000);
    std::fill(r.b.begin(), r.b.end(), 0x3c00);
    std::fill(r.c.begin(), r.c.end(), 0x80000000);
  }
  if (pattern == 2) {
    std::fill(r.a.begin(), r.a.end(), 0);
    std::fill(r.b.begin(), r.b.end(), 0x7c00);
  }
  if (pattern == 3) {
    constexpr Fp16Bits a[]{0x6c00, 0x3c00, 0xec00, 0x3c00};
    constexpr Fp16Bits b[]{0x6c00, 0x3c00, 0x6c00, 0x3c00};
    for (std::size_t i = 0; i < shape.m; ++i)
      for (std::size_t k = 0; k < shape.k; ++k)
        r.a[i * shape.k + k] = a[k % 4];
    for (std::size_t k = 0; k < shape.k; ++k)
      for (std::size_t j = 0; j < shape.n; ++j)
        r.b[k * shape.n + j] = b[k % 4];
  }
  if (pattern == 4) {
    std::fill(r.a.begin(), r.a.end(), 0x3c00);
    std::fill(r.b.begin(), r.b.end(), 0x3c00);
  }
  return r;
}

/** @brief 时钟沿前采样的请求和响应。 */
struct Sample {
  bool          accepted{}, retired{}, valid{};
  MmaResponse   response;
  std::uint64_t cycle{};
};

/** @brief 手工驱动时钟以明确区分端口采样和状态提交。 */
struct Harness {
  MmaPipelineConfig        config;
  sc_core::sc_signal<bool> clk{"clk"}, reset{"reset"}, iv{"iv"}, ir{"ir"}, ov{"ov"}, ready{"ready"};
  sc_core::sc_signal<MmaRequest>  input{"input"};
  sc_core::sc_signal<MmaResponse> output{"output"};
  MmaPipeline                     pipeline;
  /** @brief 创建并绑定被测子系统。 */
  explicit Harness(MmaPipelineConfig c) : config(c), pipeline("mma", c) {
    pipeline.clk(clk);
    pipeline.reset(reset);
    pipeline.in_valid(iv);
    pipeline.in_ready(ir);
    pipeline.input(input);
    pipeline.out_valid(ov);
    pipeline.out_ready(ready);
    pipeline.output(output);
  }
  /** @brief 运行一拍并逐拍核验物理带宽及资源上界。 */
  Sample step(const std::optional<MmaRequest>& request, bool sink = true, bool resetting = false) {
    const auto before = pipeline.statistics();
    reset.write(resetting);
    iv.write(request.has_value());
    if (request)
      input.write(*request);
    ready.write(sink);
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    Sample s{request.has_value() && ir.read() && !resetting, ov.read() && sink && !resetting,
             ov.read(), output.read(), before.cycles};
    if (resetting)
      check(!ir.read() && !ov.read(), "复位期间仍发生传输");
    clk.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    const auto after = pipeline.statistics();
    if (!resetting) {
      check(
          after.shared_read_words - before.shared_read_words <= config.shared.read_bandwidth &&
              after.shared_write_words - before.shared_write_words <= config.shared.write_bandwidth,
          "统一存储读写带宽超限");
      for (std::size_t i = 0; i < after.local.size(); ++i) {
        check(after.local[i].reads - before.local[i].reads <= 2 &&
                  after.local[i].writes - before.local[i].writes <= 2,
              "局部 2R2W 超限");
        check(after.local[i].peak_reserved <= config.local_slots() &&
                  after.local[i].peak_occupied <= config.local_slots() &&
                  after.local[i].occupied + after.local[i].free_slots == config.local_slots(),
              "局部预留或占用超限");
      }
      if (config.shared.bank.mode == BankPortMode::shared)
        check(after.shared_read_words - before.shared_read_words + after.shared_write_words -
                      before.shared_write_words <=
                  config.shared.bank.banks,
              "局部存储读写合计超限");
      check(after.dp_tasks - before.dp_tasks <= config.engine_count(), "阵列每拍发射数超限");
      check(after.useful_products - before.useful_products <= config.multiplier_count(),
            "有效乘积超出物理预算");
    }
    check(after.peak_contexts <= config.contexts && after.peak_commands <= config.queues.commands &&
              after.peak_operands <= config.queues.operands &&
              after.peak_reductions <= config.queues.reductions &&
              after.peak_completions <= config.queues.completions,
          "队列或上下文容量超限");
    check(after.peak_storage.shared <= config.shared.capacity &&
              after.peak_storage.local <= 4 * config.local_slots() * config.engine_count(),
          "物理存储字节容量超限");
    return s;
  }
  /** @brief 同步清空所有模块和统计。 */
  void clear() {
    (void)step(std::nullopt, true, true);
    check(pipeline.statistics().accepted == 0, "复位未清空统计");
  }

  /** @brief 运行混合 Shape 流并按数值而非完成顺序匹配，可覆盖重复用户标记。 */
  std::vector<std::uint64_t> run(const std::vector<MmaRequest>& requests, bool stalls = true) {
    std::vector<MmaResponse> reference;
    for (const auto& r : requests)
      reference.push_back(
          {r.shape,
           evaluate_mma(r.a, r.b, r.c, {r.shape, config.dp.dp_width, std::nullopt}).structural,
           r.tag});
    std::vector<bool>          accepted(requests.size()), done(requests.size());
    std::size_t                sent = 0, received = 0;
    std::vector<std::uint64_t> order;
    std::optional<MmaResponse> blocked;
    std::mt19937               random(613);
    std::optional<MmaRequest>  pending;
    for (std::size_t tick = 0; tick < 15000 && received < requests.size(); ++tick) {
      if (!pending && sent < requests.size() && (!stalls || random() % 5 != 0))
        pending = requests[sent];
      const bool sink = !stalls || (tick % 70 >= 11 && random() % 4 != 0);
      const auto s    = step(pending, sink);
      if (blocked)
        check(s.valid && s.response == *blocked, "响应反压期间数据变化");
      blocked = s.valid && !sink ? std::optional<MmaResponse>(s.response) : std::nullopt;
      if (s.retired) {
        std::optional<std::size_t> found;
        for (std::size_t i = 0; i < requests.size(); ++i)
          if (accepted[i] && !done[i] && s.response == reference[i]) {
            found = i;
            break;
          }
        check(found.has_value(), "MMA 输出重复、串上下文或数值错误");
        done[*found] = true;
        ++received;
        order.push_back(s.response.tag);
      }
      if (s.accepted) {
        accepted[sent++] = true;
        pending.reset();
      }
    }
    if (sent != requests.size() || received != requests.size()) {
      const auto st = pipeline.statistics();
      std::cerr << "sent=" << sent << " received=" << received << " dp=" << st.dp_tasks
                << " adds=" << st.add_tasks << " reads=" << st.partial_reads
                << " writes=" << st.partial_writes << " d=" << st.d_writes
                << " wake=" << st.wakeup_events << " peakwake=" << st.peak_wakeups
                << " peakwrite=" << st.peak_writebacks << '\n';
    }
    check(sent == requests.size() && received == requests.size(), "MMA 路径死锁或丢失结果");
    for (std::size_t i = 0; i < 20; ++i)
      check(!step(std::nullopt).valid, "排空后出现多余响应");
    return order;
  }
};

/** @brief 核验广播读取量和算术操作数量，避免以正确结果掩盖重复读写。 */
void counts(const MmaStatistics& s, const std::vector<MmaRequest>& requests,
            const MmaPipelineConfig& c) {
  std::uint64_t products = 0, tasks = 0, a = 0, b = 0, outputs = 0;
  for (const auto& r : requests) {
    const auto [m, n, k] = r.shape;
    products += m * n * k;
    tasks += m * n * ((k + c.dp.dp_width - 1) / c.dp.dp_width);
    const auto group = c.operand_group_shape(r.shape);
    a += m * k * ((n + group.n - 1) / group.n);
    b += k * n * ((m + group.m - 1) / group.m);
    outputs += m * n;
  }
  check(s.accepted == requests.size() && s.retired == requests.size() &&
            s.timings.size() == requests.size(),
        "命令统计错误");
  check(s.useful_products == products && s.dp_tasks == tasks && s.operand_uses == 2 * products,
        "发射统计错误");
  check(s.a_reads == a && s.b_reads == b, "广播复用计数错误");
  check(s.c_reads == outputs && s.d_writes == outputs && s.binary_adds == tasks,
        "共享归约或 C 加法计数错误");
  check(s.partial_reads == s.partial_writes, "部分和没有恰好读写一次");
  check(s.reservation_requests == s.dp_tasks && s.reservation_grants == s.dp_tasks,
        "预留请求、授权与发射不守恒");
  check(s.peak_reservation_window <= c.reservation_window, "预留窗口占用超限");
  for (const auto& timing : s.timings)
    check(timing.accepted < timing.first_issue && timing.first_issue < timing.compute_done &&
              timing.compute_done < timing.retired,
          "请求时序记录错误");
}

/** @brief 验证满容量时的准入反压以及已完成但尚未返回的数据占用。 */
void capacity(Harness& h) {
  h.clear();
  const auto large = make_request({16, 8, 64}, 99, 4);
  const auto small = make_request({1, 1, 1}, 100, 4);
  check(h.step(large, false).accepted, "空系统未接收合法命令");
  bool completed = false;
  for (std::size_t i = 0; i < 100000; ++i) {
    const auto s = h.step(small, false);
    check(!s.accepted, "超过存储预留容量仍接收命令");
    if (s.valid) {
      completed = true;
      break;
    }
  }
  check(completed, "满容量测试未完成计算");
  for (int i = 0; i < 8; ++i)
    check(!h.step(small, false).accepted, "响应未接收即释放存储");
  check(h.step(small, true).retired, "完成响应无法返回");
  h.run({small}, false);
  check(h.pipeline.statistics().peak_contexts == 1, "容量限制未生效");
}

/** @brief 覆盖执行中及输出阻塞状态下的复位。 */
void resetting(Harness& h) {
  h.clear();
  const auto large = make_request({16, 8, 64}, 1, 3);
  check(h.step(large, false).accepted, "复位测试未接收请求");
  for (int i = 0; i < 50; ++i)
    (void)h.step(std::nullopt, false);
  check(h.pipeline.statistics().dp_tasks != 0, "未覆盖在途 DP");
  h.clear();
  h.run({make_request({3, 5, 7}, 1, 1)}, false);
  h.clear();
  const auto small = make_request({1, 1, 1}, 2, 4);
  check(h.step(small, false).accepted, "输出复位未接收请求");
  bool blocked = false;
  for (int i = 0; i < 1000; ++i)
    if (h.step(std::nullopt, false).valid) {
      blocked = true;
      break;
    }
  check(blocked, "没有覆盖阻塞完成响应");
  h.clear();
  h.run({small}, false);
}
}

/** @brief 对指定阵列配置运行端到端、资源、乱序和复位验证。 */
int sc_main(int argc, char** argv) {
  try {
    const auto        width  = argc > 1 ? std::stoul(argv[1]) : 4;
    const std::string mode   = argc > 2 ? argv[2] : "normal";
    auto              config = MmaPipelineConfig::profile(width);
    if (mode == "pressure" || mode == "tiny") {
      config.adders                = 2;
      config.adder_latency         = 3;
      config.dp.multiplier_latency = 2;
      config.dp.adder_latency      = 3;
      config.shared.read_latency = config.local.read_latency = 2;
      config.shared.write_latency = config.local.write_latency = 2;
      config.broadcast_latency                                 = 2;
      config.queues                                            = {1, 1, 1, 1};
      config.shared.read_bandwidth = config.shared.write_bandwidth = 1;
      config.reduction_credits                                     = 0;
    }
    if (mode == "tiny") {
      config.writeback_queue        = 2;
      config.reduction_credits      = 1;
      config.reduction.return_width = 1;
      config.local.control_latency  = 2;
      config.engine_queue           = 1;
      config.link_depth             = 1;
      config.broadcast_fanout       = 3;
      config.adder_ii               = 2;
      config.dp.multiplier_ii       = 3;
      config.dp.adder_ii            = 2;
    }
    if (mode == "capacity")
      config.shared.capacity = 4096;
    if (mode == "invalid")
      config.shared.capacity = 12;
    Harness h(config);
    h.clear();
    if (mode == "invalid") {
      try {
        (void)h.step(make_request({2, 1, 1}, 0));
      } catch (const sc_core::sc_report& report) {
        check(std::string(report.get_msg()).find("永久存储容量") != std::string::npos,
              "非法请求诊断错误");
        std::cout << "无法装入总容量的请求已立即报错\n";
        return 0;
      }
      throw std::runtime_error("永久无法装入的请求没有报错");
    }
    h.run({make_request({1, 1, 1}, 42, 1)}, false);
    const auto timing = h.pipeline.statistics().timings.at(0);
    /** @brief 单元素手算：入口、调度、读队列、存储响应、片段与寄存广播树。 */
    auto depth = [&](std::size_t leaves) {
      std::size_t levels = 1;
      while (leaves > 1) {
        leaves = (leaves + config.broadcast_fanout - 1) / config.broadcast_fanout;
        ++levels;
      }
      return levels;
    };
    const auto a_path = depth(config.columns) * config.broadcast_latency;
    const auto b_path =
        (config.shared.read_bandwidth == 1 ? 1 : 0) + depth(config.rows) * config.broadcast_latency;
    const auto first = 12 + config.shared.read_latency +
                       (config.operand_reuse
                            ? std::max(a_path, b_path) + 1
                            : std::max(std::max(a_path, b_path) + 1, std::min(a_path, b_path) + 3));
    check(timing.first_issue == first, "单元素帧准入、供数与结果槽预留时序不符");
    const auto expected_done =
        timing.first_issue + config.dp.latency() + 17 + 2 * config.writeback_latency +
        config.local.write_latency + config.local.control_latency + config.local.read_latency +
        config.shared.read_latency + config.adder_latency + config.shared.write_latency;
    check(timing.compute_done == expected_done, "单元素直接提交、局部根读取、C 和 D 路径时序不符");
    check(timing.retired == timing.compute_done + 4, "完成确认及返回时序与手算不符");
    h.clear();
    if (mode == "capacity") {
      capacity(h);
      resetting(h);
    } else {
      std::vector<MmaRequest> requests{make_request({1, 1, 1}, 0),    make_request({3, 5, 7}, 1, 3),
                                       make_request({7, 3, 17}, 2),   make_request({4, 8, 4}, 3, 4),
                                       make_request({2, 3, 5}, 4, 1), make_request({3, 2, 3}, 5, 2),
                                       make_request({16, 8, 16}, 6),  make_request({16, 8, 8}, 7)};
      if (mode == "tiny")
        requests.erase(std::remove_if(requests.begin(), requests.end(),
                                      [](const auto& r) { return r.shape.m == 16; }),
                       requests.end());
      if (mode == "normal")
        requests.push_back(make_request({16, 8, 64}, 8));
      requests.push_back(make_request({2, 2, 1}, 8, 1));
      h.run(requests);
      counts(h.pipeline.statistics(), requests, config);
      if (mode == "normal") {
        h.clear();
        const auto order =
            h.run({make_request({16, 8, 64}, 101, 4), make_request({1, 1, 1}, 102, 4)}, false);
        check(order.front() == 102, "小请求被先提交的大请求阻挡，未按完成顺序返回");
        resetting(h);
      }
    }
    std::cout << "MMA DP" << width << ' ' << mode << "：数值、周期、广播、带宽、容量及复位通过\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
