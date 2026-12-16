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
      if (config.use_tmem) {
        auto nr = after.tmem_reads - before.tmem_reads, nw = after.tmem_writes - before.tmem_writes;
        check(nr <= config.cd_reads() && nw <= config.cd_writes() &&
                  (config.tmem.mode == BankPortMode::separate || nr + nw <= config.tmem.banks),
              "TMEM 端口超发");
        check(!after.shared_write_words &&
                  after.shared_read_words == after.a_read_words + after.b_read_words,
              "C/D 仍经过共享存储");
      }
      if (config.hierarchical()) {
        const auto  width = 4 * config.final_ports();
        const auto& b     = after.bounded;
        check(b.peak_l0_tail <= config.hierarchy.l0_tail_fifo &&
                  b.peak_l0_order <= config.l0_order_depth() &&
                  b.l0_tail_sent - before.bounded.l0_tail_sent <= 16 &&
                  b.l0_tail_enqueued - before.bounded.l0_tail_enqueued <= 16 &&
                  b.l0_tail_enqueued - b.l0_tail_sent <= 16 * config.hierarchy.l0_tail_fifo,
              "独立末项容量或端口超限");
        check(b.peak_l0_physical <= config.hierarchy.cells(0) &&
                  b.peak_l0_output <= config.engine_queue + config.hierarchy.l0_output_extra,
              "L0 物理数据槽超限");
        if (config.hierarchy.l0_tail_share) {
          auto reads = after.levels[0].reads - before.levels[0].reads + b.l0_reuse_reads -
                       before.bounded.l0_reuse_reads;
          auto writes = after.levels[0].writes - before.levels[0].writes + b.l0_reuse_writes -
                        before.bounded.l0_reuse_writes;
          auto dual = b.l0_dual_access - before.bounded.l0_dual_access;
          check(reads <= 16 && writes <= 16 && reads + writes <= 16 + dual &&
                    dual <= std::min(reads, writes) &&
                    (config.hierarchy.l0_tail_share == 2 || !dual),
                "L0 复用读写端口超发");
        }
        check(b.peak_root_bank <= config.queues.reductions / config.hierarchy.root_banks(),
              "根 bank 容量超限");
        if (config.tmem.tag_ack) {
          check(b.live_tags <= config.hierarchy.write_tags &&
                    b.tag_grants - b.tag_acks == b.live_tags &&
                    b.peak_write_fifo <= config.writeback_queue / width &&
                    b.tag_grants - before.bounded.tag_grants <= config.cd_writes() &&
                    b.tag_acks - before.bounded.tag_acks <= config.cd_writes(),
                "写回通道或标签超限");
        }
        if (config.deferred())
          check(b.csa_updates - before.bounded.csa_updates <= 16 &&
                    b.cpa_issued - before.bounded.cpa_issued <= 4 * config.cpa_ports() &&
                    b.csa_merges - before.bounded.csa_merges <= 16,
                "在线归约端口超发");
        check(after.final_issues - before.final_issues <= width &&
                  after.d_selected - before.d_selected <= width &&
                  after.roots_accepted - before.roots_accepted <=
                      (config.deferred() ? 4 * config.cpa_ports() : width),
              "根入口、最终加法或 D 汇入超出端口数");
        check(after.borrowed_l1 - before.borrowed_l1 <=
                      after.levels[1].issued - before.levels[1].issued &&
                  after.borrowed_l2 - before.borrowed_l2 <=
                      after.levels[2].issued - before.levels[2].issued,
              "借用超过实际加法握手");
        for (std::size_t i = 0; i < 4; ++i) {
          const auto& st   = after.levels[i];
          const auto& prev = before.levels[i];
          check(st.issued - prev.issued <= config.level_adders(i), "分层加法器超发");
          if (i < 3)
            check(after.bounded.peak_cells[i] <= config.hierarchy.cells(i) &&
                      (config.hierarchy.pair_ports == BankPortMode::separate ||
                       st.reads - prev.reads + st.writes - prev.writes <= 16) &&
                      st.peak_paired <= 16 * config.hierarchy.cells(i) &&
                      st.peak_queued <= 16 * config.hierarchy.fifo[i] &&
                      st.reads - prev.reads <= 16 && st.writes - prev.writes <= 16,
                  "分层缓冲容量或读写端口超限");
        }
      }
      for (std::size_t i = 0; i < after.local.size(); ++i) {
        const auto ports = config.deferred() ? 1U : config.hierarchical() ? 3U : 2U;
        check(after.local[i].reads - before.local[i].reads <= ports &&
                  after.local[i].writes - before.local[i].writes <= ports,
              "局部端口超限");
        const auto bound = config.hierarchical()
                               ? config.dp.latency() + config.engine_queue +
                                     config.reservation_window + config.hierarchy.fifo[0]
                               : config.local_slots();
        check(after.local[i].peak_reserved <= bound &&
                  after.local[i].frames <= config.frame_capacity() &&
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
              after.peak_storage.local <=
                  config.local_word_bytes() * config.local_slots() * config.engine_count(),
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
           evaluate_mma(r.a, r.b, r.c,
                        {r.shape, config.dp.reference_width(), std::nullopt, config.dp.reduction})
               .structural,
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
  std::uint64_t products = 0, tasks = 0, a = 0, b = 0, outputs = 0, direct = 0;
  std::size_t   tails = 0;
  for (const auto& r : requests) {
    const auto [m, n, k] = r.shape;
    const auto groups    = (k + 7) / 8;
    if (c.hierarchy.l0_tail_fifo && groups > 1 && groups % 2)
      tails += m * n;
    products += m * n * k;
    tasks += m * n * ((k + c.dp.dp_width - 1) / c.dp.dp_width);
    const auto group = c.operand_group_shape(r.shape);
    a += m * k * ((n + group.n - 1) / group.n);
    b += k * n * ((m + group.m - 1) / group.m);
    outputs += m * n;
    if (c.direct_short(r.shape))
      direct += m * n;
  }
  if (c.dp.fixed_k16()) {
    const auto& b = s.bounded;
    check(b.peak_finalizer <= 4 * c.cpa_ports() * c.finalizer_stages && b.sum_cycles >= outputs &&
              b.pack_cycles >= outputs &&
              (c.finalizer_stages == 4 ? b.low_cycles >= outputs : b.low_cycles == 0) &&
              (c.finalizer_stages >= 3 ? b.norm_cycles >= outputs : b.norm_cycles == 0),
          "最终化占用统计错误");
  }
  check(s.accepted == requests.size() && s.retired == requests.size() &&
            s.timings.size() == requests.size(),
        "命令统计错误");
  check(s.front.size() == (c.front_profile ? requests.size() : 0), "首组观测记录数错误");
  if (c.front_profile)
    for (const auto& t : s.timings) {
      const auto& f      = s.front.at(t.sequence);
      const auto  start  = f.seen + 1;
      const bool  bypass = c.direct_short(t.shape);
      check(t.accepted < f.seen && f.dispatch < f.collected && f.collected < f.roots &&
                f.roots < t.first_issue && f.dispatch <= f.last_dispatch &&
                f.last_dispatch < t.compute_done,
            "首发事件乱序");
      if (bypass)
        check(f.budget == no_cycle && f.admitted == no_cycle && !f.pending_wait && !f.credit_wait,
              "直达请求不应申请帧");
      else
        check(start + f.pending_wait + f.credit_wait <= f.budget && f.budget < f.admitted,
              "首组准入等待重复计数");
      check(
          (bypass ? start : f.admitted) + f.lock_wait + f.panel_wait + f.channel_wait <= f.dispatch,
          "首组派发等待重复计数");
    }
  check(s.useful_products == products && s.dp_tasks == tasks && s.operand_uses == 2 * products,
        "发射统计错误");
  check(s.a_reads == a && s.b_reads == b, "广播复用计数错误");
  check(s.c_reads == outputs && s.d_writes == outputs &&
            s.binary_adds == (c.deferred() ? outputs : tasks),
        "共享归约或 C 加法计数错误");
  if (c.hierarchical()) {
    if (c.deferred()) {
      check(s.bounded.csa_updates == (c.dp.fixed_k16() ? 0 : tasks) &&
                s.bounded.csa_merges == tasks - outputs && s.bounded.cpa_issued == outputs &&
                !s.borrowed_l1 && !s.borrowed_l2 && s.add_tasks == outputs &&
                (c.hierarchy.feedback_forward || !s.bounded.csa_forwarded),
            "延迟 CPA 的更新、进位或最终加法数量错误");
    }
    check(s.bounded.l0_tail_enqueued == tails && s.bounded.l0_tail_sent == tails &&
              (!c.hierarchy.l0_tail_fifo ||
               (!s.levels[0].bypasses && s.levels[0].issued == s.levels[0].reads)),
          "独立末项与二元发射不守恒");
    const auto reused = c.hierarchy.l0_tail_share ? tails : 0;
    check(s.bounded.l0_reuse_reads == reused && s.bounded.l0_reuse_writes == reused,
          "末项数据槽不守恒");
    check(s.frame_requests == outputs - direct && s.frame_acks == s.frame_requests &&
              s.frame_releases == s.frame_requests,
          "完整帧申请、确认、释放不守恒");
    check(s.short_requests == direct && s.short_grants == direct && s.short_releases == direct &&
              !s.short_live && s.peak_short_per_dp <= c.short_entries,
          "轻量标签数量或回收错误");
    check(s.scheduler_frame_wait ==
              s.frame_credit_wait + s.frame_port_wait + s.frame_ack_wait + s.frame_group_wait,
          "准入阻塞分类不守恒");
    check(!s.hierarchy_pending && s.partial_reads == tasks - outputs, "分层归约读写次数或排空错误");
    check(s.levels[3].issued + s.borrowed_l1 + s.borrowed_l2 == outputs &&
              s.final_issues == outputs && s.d_selected == outputs && s.roots_accepted == outputs,
          "最终 C 加法计数错误");
  }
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
    if (mode == "pressure" || mode == "tiny" || mode == "group_pressure") {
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
    if (mode == "group" || mode == "group_4k" || mode == "group_pressure" || mode == "group_tile") {
      config.operand_group_rows    = mode == "group_pressure" ? config.rows : 8;
      config.operand_group_columns = mode == "group_pressure" ? config.columns : 8;
      config.panel_round_robin     = true;
      config.balanced_writeback    = true;
      config.early_frame_release   = true;
      config.tile_round_robin      = mode == "group_tile";
      if (mode == "group_4k")
        config.local.slots_per_dp = 128;
    }
    if (mode.starts_with("reconfig_tmem")) {
      config.use_tmem     = true;
      config.tmem.mapping = TmemMapping::xor_lane;
      if (mode.ends_with("_pressure")) {
        config.tmem.mode          = BankPortMode::shared;
        config.tmem.pending       = 2;
        config.tmem.read_latency  = 4;
        config.tmem.write_latency = 3;
      }
    }
    if (mode.starts_with("hierarchy") || mode.starts_with("reconfig")) {
      config.architecture    = mode.starts_with("reconfig") ? ReductionArchitecture::reconfigurable
                                                            : ReductionArchitecture::hierarchical;
      config.queues.operands = 24;
      config.operand_group_rows    = 8;
      config.operand_group_columns = 8;
      if (mode.ends_with("_pressure")) {
        config.queues.reductions    = 1;
        config.writeback_queue      = 2;
        config.hierarchy            = {4, {1, 1, 1}};
        config.adder_latency        = 3;
        config.adder_ii             = 2;
        config.shared.read_latency  = 4;
        config.shared.write_latency = 5;
        config.engine_queue         = 1;
        config.tile_round_robin     = true;
      }
    }
    if (mode.starts_with("reconfig_tmem_direct")) {
      config.frame_admission  = FrameAdmissionPolicy::direct_short_k;
      config.short_entries    = mode.ends_with("_pressure") ? 1 : 12;
      config.short_group_rows = 16;
      config.contexts         = 6;
    }
    if (mode.starts_with("reconfig_tmem_streaming"))
      config.frame_admission = FrameAdmissionPolicy::streaming;
    if (mode.starts_with("reconfig_tmem_direct_bounded")) {
      const bool pressure     = mode.ends_with("_pressure");
      config.contexts         = 7;
      config.tile_round_robin = false;
      config.tmem.tag_ack     = true;
      config.tmem.mma_width   = pressure ? 8 : 16;
      config.short_entries    = pressure ? 1 : 16;
      config.dp.adder_latency = 2;
      config.adder_latency    = pressure ? 3 : 2;
      config.hierarchy.frames = pressure ? 4 : 22;
      config.hierarchy.pair_slots =
          pressure ? std::array<std::size_t, 3>{4, 4, 4} : std::array<std::size_t, 3>{8, 8, 8};
      config.hierarchy.pair_ports    = BankPortMode::shared;
      config.hierarchy.pair_latency  = pressure ? 2 : 1;
      config.hierarchy.group_demand  = true;
      config.hierarchy.root_layout   = RootLayout::banked;
      config.hierarchy.write_tags    = pressure ? 16 : 128;
      config.hierarchy.acks_per_lane = pressure ? 1 : 2;
      config.writeback_queue         = pressure ? 16 : 32;
      config.queues.reductions       = pressure ? 16 : 160;
      if (!pressure)
        config.hierarchy.fifo = {2, 3, 3};
    }
    if (mode.starts_with("reconfig_tmem_direct_bounded_slice")) {
      config.operand_layout    = OperandLayout::k_slice;
      config.ordered_broadcast = true;
      if (mode.ends_with("_pressure")) {
        config.broadcast_width    = 3;
        config.reservation_window = 1;
      }
    }
    const bool raw = mode.find("_slice_raw") != std::string::npos;
    if (raw || mode.find("_slice_shared") != std::string::npos ||
        mode.find("_slice_fixed") != std::string::npos || mode.ends_with("_slice_wide")) {
      config.dp.reduction = {raw                                               ? DpReduction::raw
                             : mode.find("_slice_fixed") != std::string::npos  ? DpReduction::fixed
                             : mode.find("_slice_shared") != std::string::npos ? DpReduction::shared
                                                                               : DpReduction::tree,
                             mode.ends_with("_pressure") ? 16U : 8U};
      if (raw && mode.ends_with("_pressure"))
        config.dp.reduction = {DpReduction::raw, 8, 25, AlignRounding::rne};
      config.dp.align_latency     = 2;
      config.hierarchy.pair_slots = {4, 4, 4};
    }
    if (mode.find("_raw_half") != std::string::npos) {
      config.adders         = 24;
      config.dp.topology    = DpTopology::csa2;
      config.dp.reduction   = {DpReduction::raw, 4};
      config.hierarchy.fifo = {2, 1, 1};
    }
    if (mode.find("_half_split") != std::string::npos) {
      const auto pressure           = mode.ends_with("_pressure");
      config.hierarchy.l0_burst     = 4;
      config.hierarchy.l0_tail_fifo = pressure ? 1 : 4;
      if (!pressure) {
        config.hierarchy.fifo   = {5, 2, 2};
        config.hierarchy.frames = 24;
      }
    }
    if (mode.find("_split_age") != std::string::npos) {
      config.front_profile = true;
      config.group_order   = mode.ends_with("_pressure") ? 6 : 3;
      if (config.group_order == 3) {
        config.hierarchy.fifo            = {5, 1, 1};
        config.hierarchy.l0_output_extra = 4;
      }
    }
    if (mode.find("_split_share") != std::string::npos ||
        mode.find("_split_dual") != std::string::npos) {
      const auto pressure              = mode.ends_with("_pressure");
      config.hierarchy.l0_tail_share   = mode.ends_with("_share_pressure") ? 1 : 2;
      config.hierarchy.pair_latency    = 1;
      config.hierarchy.l0_priority     = pressure ? config.hierarchy.l0_tail_share + 1 : 1;
      config.hierarchy.l0_output_extra = pressure ? 1 : 2;
      if (!pressure)
        config.hierarchy.fifo[1] = 4;
    }
    if (mode.find("_slice_deferred") != std::string::npos) {
      const bool pressure          = mode.ends_with("_pressure");
      const bool allocated         = mode.find("_slots") != std::string::npos;
      config.architecture          = ReductionArchitecture::deferred_cpa;
      config.dp.multiplier_latency = 1;
      config.dp.topology           = DpTopology::fixed_csa;
      config.dp.reduction          = {DpReduction::deferred, 4};
      config.dp.csa_cycles         = pressure ? 2 : 1;
      auto& h                      = config.hierarchy;
      h.pair_slots                 = {};
      h.pair_ports                 = BankPortMode::separate;
      h.pair_latency               = 1;
      h.fifo[0]                    = 2;
      h.group_demand               = false;
      h.frames                     = allocated ? 24 : 8;
      h.state_slots                = allocated ? (pressure ? 4 : 8) : 0;
      h.feedback_latency           = pressure ? 5 : 4;
      h.feedback_forward           = allocated;
      h.final_ports                = pressure ? 1 : 4;
      config.adders                = 4 * h.final_ports;
      config.group_order           = 5;
      config.front_profile         = true;
    }
    if (mode == "chain_tile" || mode == "chain_forward" || mode == "chain_pressure" ||
        mode == "chain_root9") {
      auto c         = MmaPipelineConfig::fp16_k16();
      c.chain_policy = mode == "chain_tile" ? ChainPolicy::tile : ChainPolicy::tile_forward;
      c.hierarchy.root_layout = RootLayout::k16_banked;
      c.queues.reductions     = 64;
      if (mode == "chain_root9") {
        c                  = MmaPipelineConfig::fp16_root9();
        c.chain_policy     = ChainPolicy::tile_forward;
        c.tmem.mode        = BankPortMode::shared;
        c.tmem.arbitration = TmemArbitration::direction;
      }
      if (mode == "chain_pressure") {
        c.tmem.mode          = BankPortMode::shared;
        c.tmem.mapping       = TmemMapping::linear;
        c.tmem.mma_width     = 4;
        c.tmem.pending       = 12;
        c.tmem.write_latency = 7;
      }
      Harness h(c);
      h.clear();
      auto first  = make_request({16, 8, 16}, 0);
      first.steps = 2;
      check(h.step(first, false).accepted, "链首接收失败");
      while (h.pipeline.statistics().tile_releases == 0 && h.pipeline.statistics().cycles < 1000)
        h.step(std::nullopt, false);
      check(h.pipeline.statistics().tile_releases > 0, "写确认未放行子块");
      first.step = 1;
      first.c.clear();
      check(h.step(first, false).accepted, "首个子块放行后未接收后继");
      h.clear();
      check(h.pipeline.statistics().tile_releases == 0 &&
                !h.pipeline.statistics().tmem_allocated_bytes,
            "在途链复位失败");
      std::vector<MmaRequest>            jobs;
      std::vector<std::vector<Fp32Bits>> expected;
      std::size_t                        releases = 0, words = 0, skip = 0;
      for (unsigned batch = 0; batch < 6; ++batch) {
        const unsigned                     width = 1 + batch % 3;
        std::vector<std::vector<Fp32Bits>> d(width);
        for (unsigned step = 0; step < 5; ++step)
          for (unsigned id = 0; id < width; ++id) {
            const Shape shape = id == 0   ? Shape{16, 8, 16}
                                : id == 1 ? Shape{13, 5, 16}
                                          : Shape{1, 1, 16};
            auto        r = make_request(shape, jobs.size(), step == 2 && batch == 3 ? id + 1 : 0);
            r.steps       = 5;
            r.step        = step;
            r.chain_id    = id;
            if (!step && batch % 2) {
              r.mode = AccumulatorMode::overwrite;
              skip += shape.m * shape.n;
            }
            if (step || r.mode == AccumulatorMode::overwrite)
              r.c.clear();
            if (!step)
              d[id] = r.c;
            d[id] = evaluate_mma(r.a, r.b, d[id],
                                 {shape, c.dp.reference_width(), {}, c.dp.reduction}, r.mode)
                        .structural;
            expected.push_back(step == 4 ? d[id] : std::vector<Fp32Bits>{});
            words += shape.m * shape.n;
            if (step != 4)
              releases += ((shape.m + 3) / 4) * ((shape.n + 1) / 2);
            jobs.push_back(r);
          }
      }
      std::size_t       sent = 0, received = 0;
      std::vector<bool> seen(jobs.size());
      for (unsigned t = 0; t < 100000 && received < jobs.size(); ++t) {
        auto r =
            h.step(sent < jobs.size() ? std::optional{jobs[sent]} : std::nullopt, t % 137 > 68);
        sent += r.accepted;
        if (r.retired) {
          auto tag = r.response.tag;
          check(tag < sent && !seen[tag] && r.response.d == expected[tag], "后继读取了错误的 D");
          seen[tag] = true;
          ++received;
        }
      }
      const auto s = h.pipeline.statistics();
      if (mode == "chain_root9")
        check(!s.bounded.root_write_conflicts && s.bounded.root_c_second_writes &&
                  s.bounded.c_return_commits == s.tmem_reads,
              "固定 CPA 或双写口计数不符");
      check(received == jobs.size() && s.tile_releases == releases && s.chain_overlap &&
                s.tmem_reads + s.bounded.d_forward_hits + skip == words && s.tmem_writes == words &&
                !s.bounded.live_tags && !s.hierarchy_pending && !s.tmem_allocated_bytes &&
                (c.forward_d() == (s.bounded.d_forward_hits > 0)),
            "子块依赖或前递不守恒");
      return 0;
    }
    if (mode.starts_with("k16_")) {
      config.dp.k16_bits        = mode.ends_with("85") ? 85 : 87;
      config.dp.native16        = mode.starts_with("k16_native");
      config.dp.carry_first     = mode.find("carry") != std::string::npos;
      config.early_k16_dispatch = mode.find("early") != std::string::npos;
      config.finalizer_stages   = mode.find("split") != std::string::npos   ? 4
                                  : mode.find("fused") != std::string::npos ? 2
                                                                            : 3;
      config.architecture       = ReductionArchitecture::deferred_cpa;
      config.dp.topology        = DpTopology::fixed_csa;
      config.dp.reduction       = {DpReduction::deferred, 4};
      config.rows               = 4;
      config.columns            = 2;
      config.operand_group_rows = config.operand_group_columns = 8;
      config.operand_layout                                    = OperandLayout::k_slice;
      config.ordered_broadcast = config.use_tmem = config.tmem.tag_ack = true;
      config.hierarchy.root_layout                                     = RootLayout::banked;
      config.hierarchy.frames                                          = 48;
      config.group_order                                               = 6;
      config.front_profile                                             = true;
      config.hierarchy.final_ports                                     = config.dp.native16 ? 1 : 2;
      config.k16_cpa_ports                                             = config.dp.native16 ? 2 : 1;
      config.adders                                                    = 4 * config.final_ports();
      config.queues.operands                                           = 12;
      config.queues.reductions                                         = 160;
      if (mode.find("compact") != std::string::npos) {
        config.hierarchy.root_layout = RootLayout::k16_banked;
        config.queues.reductions     = 56;
      }
      if (mode.find("return_") != std::string::npos) {
        config.c_return = mode.find("window") != std::string::npos   ? CReturnPolicy::window
                          : mode.find("banked") != std::string::npos ? CReturnPolicy::banked
                                                                     : CReturnPolicy::staged;
      }
      config.writeback_queue = 32;
      config.tmem.mma_width  = 16;
      config.broadcast_width = config.dp.k16_bits == 85 ? 16 : 8;
      bool rejected          = false;
      try {
        (void)config.operand_group_shape({16, 8, 8});
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      check(rejected, "错误接收 K8");
      Harness h(config);
      h.clear();
      for (unsigned i = 0; i < 4; ++i)
        check(h.step(make_request({16, 8, 16}, i), false).accepted, "复位前未接收");
      for (unsigned i = 0; i < 45; ++i)
        (void)h.step(std::nullopt, false);
      check(h.pipeline.statistics().dp_tasks > 0, "复位前阵列未启动");
      if (config.c_return_slots()) {
        for (unsigned i = 0; i < 200 && !h.pipeline.statistics().bounded.c_return_buffered; ++i)
          (void)h.step(std::nullopt, false);
        const auto stats = h.pipeline.statistics().bounded;
        check(stats.c_return_buffered > stats.c_return_commits, "复位未覆盖 C 返回暂存");
      }
      h.clear();
      std::vector<MmaRequest> cases;
      for (unsigned i = 0; i < 28; ++i)
        cases.push_back(make_request({16, 8, 16}, i % 9, i < 5 ? i : 0));
      for (unsigned i = 1; i <= 15; ++i)
        cases.push_back(make_request({i, 1 + i % 8, 16}, i));
      for (auto sign : {0x7bff, 0xfbff}) {
        auto x = make_request({1, 1, 16}, 2);
        std::fill(x.a.begin(), x.a.end(), sign);
        std::fill(x.b.begin(), x.b.end(), 0x7bff);
        cases.push_back(x);
        std::fill(x.a.begin() + 8, x.a.end(), sign ^ 0x8000);
        cases.push_back(x);
      }
      auto tie = make_request({1, 1, 16}, 9);
      tie.a.assign(16, 0);
      tie.b.assign(16, 0x3c00);
      tie.a[0]  = 0x3c00;
      tie.a[15] = 1;
      tie.b[15] = 0x2800;
      cases.push_back(tie);
      tie.a[7] = tie.b[7] = 1;
      cases.push_back(tie);
      h.run(cases);
      counts(h.pipeline.statistics(), cases, config);
      if (config.c_return_slots()) {
        const auto stats = h.pipeline.statistics();
        check(stats.bounded.c_return_buffered == stats.tmem_reads &&
                  stats.bounded.c_return_commits == stats.tmem_reads,
              "C 返回标签不守恒");
      }
      if (config.early_k16_dispatch) {
        const auto  stats = h.pipeline.statistics();
        const auto& f     = stats.front.at(0);
        check(f.dispatch == f.budget + 2, "首子块没有在确认后立即派发");
      }
      return 0;
    }
    Harness h(config);
    h.clear();
    if (config.deferred()) {
      auto full = make_request({16, 8, 64}, 0, 4);
      check(h.step(full, false).accepted, "宽累加请求未接收");
      for (int i = 0; i < 2000 && !h.pipeline.statistics().bounded.csa_merges; ++i)
        (void)h.step(std::nullopt, false);
      check(h.pipeline.statistics().bounded.csa_merges, "未覆盖在途反馈");
      h.clear();
      check(!h.pipeline.statistics().hierarchy_pending &&
                !h.pipeline.statistics().bounded.csa_updates,
            "反馈复位不完整");
      // 先在组间抵消最大有限乘积，再跨到 2^-48。正负极值行覆盖第 87 位。
      auto cancel = make_request({1, 1, 64}, 1, 4);
      cancel.a.assign(64, 0);
      cancel.a[0] = 0x7bff;
      cancel.a[8] = 0xfbff;
      cancel.b[0] = cancel.b[8] = 0x7bff;
      cancel.a[63] = cancel.b[63] = 1;
      auto hi                     = cancel;
      hi.a.assign(64, 0x7bff);
      hi.b    = hi.a;
      auto lo = hi;
      lo.a.assign(64, 0xfbff);
      auto tie = cancel;
      tie.a.assign(64, 0);
      tie.b.assign(64, 0x3c00);
      tie.a[0]  = 0x3c00;
      tie.a[8]  = 1;
      tie.a[16] = 1;
      tie.b[16] = 0x2800;  // 2^-24 × 2^-5
      std::vector<MmaRequest> edge{cancel, hi, lo, tie};
      h.run(edge);
      counts(h.pipeline.statistics(), edge, config);
      h.clear();
    }
    if (config.hierarchical()) {
      if (config.hierarchy.l0_tail_fifo) {
        check(h.step(make_request({16, 8, 24}, 1), false).accepted, "独立末项复位请求阻塞");
        for (int i = 0; i < 2000 && !h.pipeline.statistics().bounded.peak_l0_tail; ++i)
          (void)h.step(std::nullopt, false);
        const auto b = h.pipeline.statistics().bounded;
        check(b.peak_l0_tail && b.peak_l0_order, "未覆盖独立末项在途复位");
        h.clear();
        auto cleared = h.pipeline.statistics();
        check(cleared.front.empty() && !cleared.hierarchy_pending &&
                  !cleared.bounded.peak_l0_order && !cleared.bounded.peak_l0_tail,
              "复位残留末项或顺序位");
      }
      if (config.direct_short({16, 8, 8})) {
        check(h.step(make_request({16, 8, 8}, 1), false).accepted, "未接收短 K 请求");
        for (int i = 0; i < 500 && !h.pipeline.statistics().short_live; ++i)
          (void)h.step(std::nullopt, false);
        check(h.pipeline.statistics().short_live, "未覆盖在途轻量标签");
        h.clear();
        check(!h.pipeline.statistics().short_live, "复位未清空标签");
      }
      if (config.tmem.tag_ack) {
        check(h.step(make_request({16, 8, 24}, 1), false).accepted, "未接收写回复位测试");
        for (int i = 0; i < 2000 && !h.pipeline.statistics().bounded.live_tags; ++i)
          (void)h.step(std::nullopt, false);
        check(h.pipeline.statistics().bounded.live_tags, "未覆盖在途写确认");
        h.clear();
        check(!h.pipeline.statistics().bounded.live_tags, "复位未清空写标签");
      }
      if (mode == "reconfig_tmem" || mode == "reconfig_tmem_direct" ||
          mode == "reconfig_tmem_direct_bounded" || mode == "reconfig_tmem_direct_bounded_slice" ||
          (config.deferred() && !mode.ends_with("_pressure")) ||
          mode.ends_with("_slice_raw_half_split_age") ||
          mode.ends_with("_slice_raw_half_split_share") ||
          mode.ends_with("_slice_raw_half_split") || mode.ends_with("_slice_raw_half") ||
          mode.ends_with("_slice_raw") || mode.ends_with("_slice_fixed") ||
          mode.ends_with("_slice_shared") || mode.ends_with("_slice_wide")) {
        TmemStorage                        ref;
        auto                               region = ref.allocator.allocate(32, 0);
        std::vector<MmaRequest>            jobs;
        std::vector<std::vector<Fp32Bits>> expected;
        for (std::size_t j = 0; j < 4; ++j)
          for (std::size_t id = 0; id < 3; ++id) {
            auto r = make_request({8, 8, 1 + j * 13}, jobs.size(), id == 0 ? 1 : id == 1 ? 4 : 0);
            r.chain_id = id;
            r.step     = j;
            r.steps    = 4;
            TmemLayout layout{id * 32, 0, 8, 8};
            if (id == 0 && !j)
              r.mode = AccumulatorMode::overwrite;
            if (j || id == 0)
              r.c.clear();
            else {
              std::fill(r.c.begin(), r.c.end(), 0x40000000);
              ref.store(region, layout, r.c);
            }
            auto d = evaluate_tmem_mma(ref, region, r.a, r.b,
                                       {{r.shape, 8, {}, config.dp.reduction}, layout, r.mode});
            expected.push_back(j == 3 ? d.structural : std::vector<Fp32Bits>{});
            jobs.push_back(r);
          }
        std::size_t       sent = 0, received = 0;
        std::vector<bool> seen(jobs.size());
        for (int i = 0; i < 5000 && received < jobs.size(); ++i) {
          auto sample =
              h.step(sent < jobs.size() ? std::optional{jobs[sent]} : std::nullopt, i % 13 > 5);
          if (sample.accepted)
            ++sent;
          if (sample.retired) {
            auto tag = sample.response.tag;
            check(tag < sent && !seen[tag] && sample.response.d == expected[tag],
                  "连续 TMEM 累加错误");
            seen[tag] = true;
            ++received;
          }
        }
        auto st = h.pipeline.statistics();
        check(received == jobs.size() && st.tmem_reads == 11 * 64 && st.tmem_writes == 12 * 64 &&
                  st.tmem_initialized_words == 128 && st.tmem_exported_words == 192 &&
                  !st.tmem_allocated_bytes && st.tmem_chain_wait,
              "链式访问计数错误");
        h.clear();
        auto neg = make_request({1, 1, 1}, 9, 1);
        neg.c.clear();
        neg.mode = AccumulatorMode::overwrite;
        check(h.step(neg).accepted, "覆盖未接收");
        bool got = false;
        for (int i = 0; i < 100 && !got; ++i) {
          auto s = h.step(std::nullopt);
          if (s.retired)
            got = s.response.d == std::vector<Fp32Bits>{0x80000000};
        }
        check(got && !h.pipeline.statistics().binary_adds, "覆盖模式不得加正零");
        h.clear();
      }
      if (mode == "reconfig_fair") {
        std::vector<MmaRequest> stream;
        for (std::size_t id = 0; id < 96; ++id) {
          const auto k = id % 6 == 0 ? 64U : id % 3 == 1 ? 16U : 8U;
          auto       r = make_request({16, 8, k}, id);
          for (std::size_t j = 0; j < r.c.size(); ++j)
            r.c[j] = 0x3f000000U + static_cast<unsigned>(id * 128 + j);
          stream.push_back(r);
        }
        h.run(stream, true);
        const auto st = h.pipeline.statistics();
        counts(st, stream, config);
        check(st.borrowed_l1 && st.borrowed_l2 && st.levels[2].issued > st.borrowed_l2,
              "未覆盖 L1/L2 借用与长 K 归约");
        for (const auto& t : st.timings)
          check(t.retired - t.accepted < 1024, "混合流请求长时间饥饿");
        return 0;
      }
      if (config.frame_admission != FrameAdmissionPolicy::group && !mode.ends_with("_pressure")) {
        std::vector<MmaRequest> stream;
        for (std::size_t id = 0; id < 96; ++id)
          stream.push_back(make_request({16, 8,
                                         id % 3 == 0   ? 8U
                                         : id % 3 == 1 ? (config.tmem.tag_ack && id % 2 ? 24U : 9U)
                                                       : 64U},
                                        id));
        h.run(stream, true);
        auto st = h.pipeline.statistics();
        counts(st, stream, config);
        for (const auto& t : st.timings)
          check(t.retired - t.accepted < 1024, "长短 K 切换时请求饥饿");
      }
      if (!config.dp.reduction.baseline()) {
        // 1 + 2^-24 跨 DP 归约。若根先舍入 FP32，再加 -1，会错误地得到零。
        std::vector<MmaRequest> directed;
        for (std::size_t k : {2U, 9U, 17U, 33U, 64U}) {
          auto r = make_request({1, 1, k}, k);
          r.a.assign(k, 0);
          r.b.assign(k, 0x3c00);
          r.a.front() = 0x3c00;
          r.a.back()  = 1;
          r.c[0]      = 0xbf800000;
          directed.push_back(r);
        }
        h.clear();
        h.run(directed);
      }
      std::mt19937 random(1729);
      for (std::size_t start = 1; start <= 64; start += 8) {
        std::vector<MmaRequest> stream;
        for (auto k = start; k < start + 8; ++k) {
          auto r = make_request({1 + random() % 16, 1 + random() % 8, k}, k);
          for (auto& v : r.c)
            v = static_cast<Fp32Bits>(random());
          stream.push_back(r);
        }
        stream.push_back(make_request({16, 8, 64}, start, 4));
        stream.push_back(make_request({3, 5, 17}, start, 1));
        stream.push_back(make_request({7, 3, 41}, start, 2));
        h.clear();
        h.run(stream);
        counts(h.pipeline.statistics(), stream, config);
      }
      resetting(h);
      return 0;
    }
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
      if (mode == "normal" || mode == "group" || mode == "group_4k" || mode == "group_tile")
        requests.push_back(make_request({16, 8, 64}, 8));
      requests.push_back(make_request({2, 2, 1}, 8, 1));
      h.run(requests);
      counts(h.pipeline.statistics(), requests, config);
      if (mode == "normal" || mode == "group" || mode == "group_4k" || mode == "group_tile") {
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
