#include <tcmodel/cmodel/mma_pipeline.hpp>
#include "mma_resource_budget.hpp"
#include "mma_tmem_peer.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace tcmodel;

/** @brief 严格解析无符号配置值。 */
std::size_t number(std::string_view text) {
  std::size_t result{};
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result);
  if (error != std::errc{} || end != text.data() + text.size())
    throw std::invalid_argument("无效整数：" + std::string(text));
  return result;
}

/** @brief 研究示例的完整参数，未指定的资源保留模型默认值。 */
struct Options {
  std::size_t       peer_words{}, peer_partition{}, peer_lanes{32}, peer_start{};
  std::size_t       peer_write_column{8};
  std::uint32_t     peer_jitter_seed{};
  std::size_t       chain_interleave{};
  std::size_t       chain_length{1};
  bool              overwrite{};
  std::uint32_t     mixed_seed{2026};
  std::string       mixed{"off"};
  MmaPipelineConfig config;
  Shape             shape{};
  std::size_t       requests{16}, max_cycles{1000000};
  std::size_t       warmup{64}, measure{}, clock_mhz{1500};
  bool              hardware{}, shapes{}, internals{}, k16_profile{}, root9_profile{};
  std::string       waveform, timings;
  std::vector<std::pair<std::string, std::size_t>> overrides;
};

/** @brief 为比较配置应用相同资源或时延约束。 */
void apply(MmaPipelineConfig& c, const std::string& key, std::size_t value) {
  if (key == "--c-return-code")
    c.c_return = static_cast<CReturnPolicy>(value);
  else if (key == "--chain-policy-code")
    c.chain_policy = static_cast<ChainPolicy>(value);
  else if (key == "--guard-bits") {
    if (value > 8 && value != 16)
      throw std::invalid_argument("额外尾数位须为 0～8 或 16");
    c.dp.reduction.guard_bits = static_cast<unsigned>(value);
  } else if (key == "--window-bits") {
    if (value != 25 && value != 27 && value != 30)
      throw std::invalid_argument("raw 窗口须为 25、27 或 30 位");
    c.dp.reduction.window_bits = static_cast<unsigned>(value);
  } else if (key == "--align-rounding-code")
    c.dp.reduction.align_rounding = static_cast<AlignRounding>(value);
  else if (key == "--align-latency")
    c.dp.align_latency = value;
  else if (key == "--csa-layout-code")
    c.dp.csa_layout = static_cast<CsaLayout>(value);
  else if (key == "--csa-cycles")
    c.dp.csa_cycles = value;
  else if (key == "--k16-native" || key == "--k16-pair") {
    if (c.dp.fixed_k16() || (value != 85 && value != 87))
      throw std::invalid_argument("K16 只可选择一种结构，行宽为 85 或 87");
    c.dp.native16 = key == "--k16-native";
    c.dp.k16_bits = static_cast<unsigned>(value);
  } else if (key == "--k16-carry-first" || key == "--k16-early-dispatch") {
    if (value > 1)
      throw std::invalid_argument("K16 实验开关取 0 或 1");
    if (key == "--k16-carry-first")
      c.dp.carry_first = value != 0;
    else
      c.early_k16_dispatch = value != 0;
  } else if (key == "--finalizer-stages") {
    if (value < 2 || value > 4)
      throw std::invalid_argument("最终化流水仅支持 2、3、4 拍");
    c.finalizer_stages = value;
  } else if (key == "--fixed-cpa") {
    if (value > 1)
      throw std::invalid_argument("fixed-cpa 取 0 或 1");
    c.fixed_cpa = value != 0;
  } else if (key == "--root-c-writes") {
    c.root_c_writes = value;
  } else if (key == "--cpa-ports") {
    if (!value)
      throw std::invalid_argument("CPA 端口须为正数");
    c.k16_cpa_ports = value;
  } else if (key == "--serial-admission") {
    if (value > 1)
      throw std::invalid_argument("serial-admission 取 0 或 1");
    c.serial_admission = value != 0;
  } else if (key == "--feedback-latency")
    c.hierarchy.feedback_latency = value;
  else if (key == "--state-slots")
    c.hierarchy.state_slots = value;
  else if (key == "--feedback-forward") {
    if (value > 1)
      throw std::invalid_argument("反馈前递开关应为 0 或 1");
    c.hierarchy.feedback_forward = value != 0;
  } else if (key == "--topology-code")
    c.dp.topology = static_cast<DpTopology>(value);
  else if (key == "--reduction-code")
    c.dp.reduction.mode = static_cast<DpReduction>(value);
  else if (key == "--root-layout-code")
    c.hierarchy.root_layout = static_cast<RootLayout>(value);
  else if (key == "--pair-ports-code")
    c.hierarchy.pair_ports = value ? BankPortMode::separate : BankPortMode::shared;
  else if (key == "--borrow-code")
    c.hierarchy.group_demand = value;
  else if (key == "--write-mode-code")
    c.tmem.tag_ack = value;
  else if (key == "--acks-per-lane")
    c.hierarchy.acks_per_lane = value;
  else if (key == "--write-tags")
    c.hierarchy.write_tags = value;
  else if (key == "--pair-latency")
    c.hierarchy.pair_latency = value;
  else if (key == "--tmem-mma-width") {
    if (!value)
      throw std::invalid_argument("TMEM 接入宽度必须为正");
    c.tmem.mma_width = value;
  } else if (key == "--l0-slots" || key == "--l1-slots" || key == "--l2-slots") {
    if (!value)
      throw std::invalid_argument("配对槽数必须为正");
    c.hierarchy.pair_slots[static_cast<std::size_t>(key[3] - '0')] = value;
  } else if (key == "--frame-admission-code")
    c.frame_admission = static_cast<FrameAdmissionPolicy>(value);
  else if (key == "--group-order")
    c.group_order = value;
  else if (key == "--front-profile") {
    if (value > 1)
      throw std::invalid_argument("前端观测开关应为 0 或 1");
    c.front_profile = value != 0;
  } else if (key == "--short-group-rows")
    c.short_group_rows = value;
  else if (key == "--short-entries")
    c.short_entries = value;
  else if (key == "--tmem-code")
    c.use_tmem = value;
  else if (key == "--tmem-banks")
    c.tmem.banks = value;
  else if (key == "--tmem-pending")
    c.tmem.pending = value;
  else if (key == "--tmem-read-latency")
    c.tmem.read_latency = value;
  else if (key == "--tmem-write-latency")
    c.tmem.write_latency = value;
  else if (key == "--tmem-port-code")
    c.tmem.mode = value ? BankPortMode::separate : BankPortMode::shared;
  else if (key == "--tmem-arb-code")
    c.tmem.arbitration = static_cast<TmemArbitration>(value);
  else if (key == "--tmem-xor-shift")
    c.tmem.xor_shift = value;
  else if (key == "--tmem-map-code")
    c.tmem.mapping = static_cast<TmemMapping>(value);
  else if (key == "--architecture-code")
    c.architecture = static_cast<ReductionArchitecture>(value);
  else if (key == "--final-ports")
    c.hierarchy.final_ports = value;
  else if (key == "--frames-per-dp")
    c.hierarchy.frames = value;
  else if (key == "--l0-output-extra")
    c.hierarchy.l0_output_extra = value;
  else if (key == "--l0-priority")
    c.hierarchy.l0_priority = value;
  else if (key == "--l0-tail-share")
    c.hierarchy.l0_tail_share = value;
  else if (key == "--l0-burst")
    c.hierarchy.l0_burst = value;
  else if (key == "--l0-tail-fifo")
    c.hierarchy.l0_tail_fifo = value;
  else if (key == "--l0-fifo")
    c.hierarchy.fifo[0] = value;
  else if (key == "--l1-fifo")
    c.hierarchy.fifo[1] = value;
  else if (key == "--l2-fifo")
    c.hierarchy.fifo[2] = value;
  else if (key == "--ordered-broadcast")
    c.ordered_broadcast = value != 0;
  else if (key == "--operand-reuse") {
    if (value > 1)
      throw std::invalid_argument("复用开关必须为 0 或 1");
    c.operand_reuse = value != 0;
  } else if (key == "--layout-code")
    c.operand_layout = static_cast<OperandLayout>(value);
  else if (key == "--operand-group-rows")
    c.operand_group_rows = value;
  else if (key == "--operand-group-columns")
    c.operand_group_columns = value;
  else if (key == "--panel-round-robin") {
    if (value > 1)
      throw std::invalid_argument("缓存区轮询开关只允许零或一");
    c.panel_round_robin = value != 0;
  } else if (key == "--balanced-writeback") {
    if (value > 1)
      throw std::invalid_argument("写回端口均衡开关只允许零或一");
    c.balanced_writeback = value != 0;
  } else if (key == "--tile-round-robin") {
    if (value > 1)
      throw std::invalid_argument("子块轮询开关只允许零或一");
    c.tile_round_robin = value != 0;
  } else if (key == "--early-frame-release") {
    if (value > 1)
      throw std::invalid_argument("提前帧释放开关只允许零或一");
    c.early_frame_release = value != 0;
  } else if (key == "--rows")
    c.rows = value;
  else if (key == "--columns")
    c.columns = value;
  else if (key == "--contexts")
    c.contexts = value;
  else if (key == "--adders")
    c.adders = value;
  else if (key == "--mul-latency")
    c.dp.multiplier_latency = value;
  else if (key == "--dp-add-latency")
    c.dp.adder_latency = value;
  else if (key == "--add-latency")
    c.adder_latency = value;
  else if (key == "--broadcast-latency")
    c.broadcast_latency = value;
  else if (key == "--operand-buffers")
    c.queues.operands = value;
  else if (key == "--command-queue")
    c.queues.commands = value;
  else if (key == "--reduction-queue")
    c.queues.reductions = value;
  else if (key == "--completion-queue")
    c.queues.completions = value;
  else if (key == "--mul-ii")
    c.dp.multiplier_ii = value;
  else if (key == "--dp-add-ii")
    c.dp.adder_ii = value;
  else if (key == "--add-ii")
    c.adder_ii = value;
  else if (key == "--broadcast-fanout")
    c.broadcast_fanout = value;
  else if (key == "--broadcast-width")
    c.broadcast_width = value;
  else if (key == "--link-depth")
    c.link_depth = value;
  else if (key == "--engine-queue")
    c.engine_queue = value;
  else if (key == "--writeback-queue")
    c.writeback_queue = value;
  else if (key == "--writeback-latency")
    c.writeback_latency = value;
  else if (key == "--reduction-credits")
    c.reduction_credits = value;
  else if (key == "--local-control-latency")
    c.local.control_latency = value;
  else if (key == "--credit-return-width")
    c.reduction.return_width = value;
  else if (key == "--wakeup-width" || key == "--wakeup-latency" || key == "--wakeup-queue" ||
           key == "--selection-latency")
    throw std::invalid_argument(
        "全局唤醒/选择参数已移除，请用 --local-control-latency 或 --credit-return-width");
  else if (key == "--shared-capacity")
    c.shared.capacity = value;
  else if (key == "--shared-banks")
    c.shared.bank.banks = value;
  else if (key == "--shared-read-ports")
    c.shared.bank.read_ports = value;
  else if (key == "--shared-write-ports")
    c.shared.bank.write_ports = value;
  else if (key == "--shared-read-words")
    c.shared.read_bandwidth = value;
  else if (key == "--shared-write-words")
    c.shared.write_bandwidth = value;
  else if (key == "--shared-read-latency")
    c.shared.read_latency = value;
  else if (key == "--shared-write-latency")
    c.shared.write_latency = value;
  else if (key == "--shared-pending")
    c.shared.pending = value;
  else if (key == "--reservation-window")
    c.reservation_window = value;
  else if (key == "--local-reduction-slots")
    c.local.slots_per_dp = value;
  else if (key == "--local-read-latency")
    c.local.read_latency = value;
  else if (key == "--local-write-latency")
    c.local.write_latency = value;
  else if (key == "--local-pending")
    c.local.pending = value;
  else if (key == "--read-latency") {
    c.shared.read_latency = value;
    c.local.read_latency  = value;
  } else if (key == "--write-latency") {
    c.shared.write_latency = value;
    c.local.write_latency  = value;
  } else if (key == "--shared-separate") {
    if (value > 1)
      throw std::invalid_argument("端口组织开关只允许零或一");
    c.shared.bank.mode = value ? BankPortMode::separate : BankPortMode::shared;
  } else
    throw std::invalid_argument("未知或已移除参数：" + key +
                                "；存储参数请使用 --shared-*（字节）或 --local-*（槽数／拍数）");
}

/** @brief 全部参数解析完成后再派生宽数据通路，避免参数顺序影响兼容性检查。 */
void configure_csa(MmaPipelineConfig& c, const Options& options) {
  auto supplied = [&](std::string_view key) {
    return std::any_of(options.overrides.begin(), options.overrides.end(),
                       [key](const auto& item) { return item.first == key; });
  };
  if (supplied("--tmem-xor-shift") && (!c.use_tmem || c.tmem.mapping != TmemMapping::xor_lane))
    throw std::invalid_argument("显式列移位需要启用 TMEM 和 XOR 映射");
  if (c.deferred()) {
    for (const auto& [key, value] : options.overrides) {
      if (key.starts_with("--l0-") || key.starts_with("--l1-") || key.starts_with("--l2-") ||
          key.starts_with("--pair-") || key == "--borrow-code" || key == "--reduction-code" ||
          key == "--adders" || (key == "--guard-bits" && value != 4) ||
          (key == "--topology-code" && value != static_cast<std::size_t>(DpTopology::fixed_csa)))
        throw std::invalid_argument(
            "deferred-cpa 固定使用 87 位压缩、36 位根和独立最终端口，参数冲突 " + key);
    }
    c.dp.topology  = DpTopology::fixed_csa;
    c.dp.reduction = {DpReduction::deferred, 4};
    if (c.dp.fixed_k16()) {
      if (c.dp.native16 && c.dp.k16_bits == 85 && !supplied("--k16-carry-first"))
        c.dp.carry_first = true;
      if (options.shape.k != 16 || options.mixed != "off" || options.shapes ||
          supplied("--feedback-latency") || supplied("--feedback-forward") ||
          supplied("--state-slots"))
        throw std::invalid_argument("K16 专用阵列仅支持固定 K16 且无反馈参数");
      if (!supplied("--rows"))
        c.rows = 4;
      if (!supplied("--columns"))
        c.columns = 2;
      if (!supplied("--final-ports"))
        c.hierarchy.final_ports = 2;
    }
    c.adders = 4 * c.final_ports();
    if (!options.k16_profile && !supplied("--frames-per-dp"))
      c.hierarchy.frames = 8;
  } else {
    if (supplied("--feedback-latency") || supplied("--feedback-forward") ||
        supplied("--state-slots"))
      throw std::invalid_argument("反馈参数仅用于 deferred-cpa");
    if (c.dp.fused_csa() && !supplied("--reduction-code"))
      c.dp.reduction.mode =
          c.dp.topology == DpTopology::raw_csa ? DpReduction::raw : DpReduction::fixed;
  }
  if (supplied("--csa-layout-code") && c.dp.topology != DpTopology::fixed_csa)
    throw std::invalid_argument("CSA 布局仅用于 fixed-csa 或 deferred-cpa");
  if (supplied("--csa-cycles") && !c.dp.fused_csa())
    throw std::invalid_argument("压缩拍数仅用于 fixed-csa 或 raw-csa");
  if (c.dp.reduction.mode == DpReduction::raw && !supplied("--guard-bits"))
    c.dp.reduction.guard_bits = c.dp.fused_csa() ? 4 : 8;
  if (c.dp.reduction.mode != DpReduction::raw &&
      (supplied("--window-bits") || supplied("--align-rounding-code")))
    throw std::invalid_argument("窗口和对齐舍入仅用于 raw");
}

/** @brief 每个比较配置在仿真开始前构造，未运行的配置不产生时钟沿。 */
struct Bench : sc_core::sc_module {
  MmaPipelineConfig        config;
  sc_core::sc_signal<bool> clk{"clk"}, reset{"reset"}, iv{"iv"}, ir{"ir"}, ov{"ov"}, ready{"ready"};
  sc_core::sc_signal<MmaRequest>  input{"input"};
  sc_core::sc_signal<MmaResponse> output{"output"};
  MmaPipeline                     model;
  MemoryStatistics                peer_begin, peer_end;
  std::optional<MmaStatistics>    window_begin, window_end;  ///< 仅用于观察的两个退休边界快照。
  /** @brief 绑定一个配置的完整顶层接口。 */
  Bench(sc_core::sc_module_name name, MmaPipelineConfig c)
      : sc_module(name), config(c), model("mma", c) {
    model.clk(clk);
    model.reset(reset);
    model.in_valid(iv);
    model.in_ready(ir);
    model.input(input);
    model.out_valid(ov);
    model.out_ready(ready);
    model.output(output);
    reset.write(true);
  }
  /** @brief 提交当前驱动状态的一个时钟沿。 */
  void edge() {
    clk.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  /** @brief 运行一批输入已在局部存储中的独立请求，逐项验证结果。 */
  MmaStatistics run(Shape shape, std::size_t count, std::size_t limit, std::size_t warmup,
                    std::size_t measure, const std::string& mixed, std::size_t chain,
                    bool overwrite, std::uint32_t seed, std::size_t interleave,
                    const Options& opts) {
    window_begin.reset();
    window_end.reset();
    reset.write(true);
    iv.write(false);
    ready.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
    edge();
    reset.write(false);
    std::optional<study::TmemPeer> peer;
    if (opts.peer_words)
      peer.emplace(model.tensor_memory(), opts.peer_partition, opts.peer_words, opts.peer_lanes,
                   opts.peer_start, opts.peer_write_column, opts.peer_jitter_seed);
    std::vector<std::size_t> ks{shape.k};
    if (mixed.starts_with("tail-"))
      ks = {7, 9, 17, 55, 57};
    else if (mixed.starts_with("all-"))
      ks = {8, 16, 24, 32, 40, 48, 56, 64};
    else if (mixed != "off")
      ks = {8, 16, 32, 48, 64};
    std::vector<MmaRequest>            samples;
    std::vector<std::vector<Fp32Bits>> expected;
    for (const auto length : ks) {
      shape.k = length;
      (void)config.operand_group_shape(shape);
      MmaRequest request;
      request.shape = shape;
      request.a.resize(shape.m * shape.k);
      request.b.resize(shape.k * shape.n);
      request.c.resize(shape.m * shape.n);
      constexpr Fp16Bits a[]{0x6c00, 0x3c00, 0xec00, 0x3c00};
      constexpr Fp16Bits b[]{0x6c00, 0x3c00, 0x6c00, 0x3c00};
      for (std::size_t i = 0; i < shape.m; ++i)
        for (std::size_t k = 0; k < shape.k; ++k)
          request.a[i * shape.k + k] = a[k % 4];
      for (std::size_t k = 0; k < shape.k; ++k)
        for (std::size_t j = 0; j < shape.n; ++j)
          request.b[k * shape.n + j] = b[k % 4];
      auto d = request.c;
      if (overwrite)
        d.clear();
      for (std::size_t j = 0; j < chain; ++j)
        d = evaluate_mma(
                request.a, request.b, d,
                {shape, config.dp.reference_width(), {}, config.dp.reduction},
                j == 0 && overwrite ? AccumulatorMode::overwrite : AccumulatorMode::accumulate)
                .structural;
      expected.push_back(std::move(d));

      samples.push_back(std::move(request));
    }
    std::mt19937               rng(seed);
    std::vector<std::size_t>   order(count);
    std::array<std::size_t, 8> block{0, 1, 2, 3, 4, 5, 6, 7};
    for (std::size_t i = 0; i < count; ++i) {
      if (mixed.ends_with("random") && i % ks.size() == 0)
        for (std::size_t j = ks.size() - 1; j > 0; --j)
          std::swap(block[j], block[rng() % (j + 1)]);
      order[i] = block[i % ks.size()];
    }

    std::size_t sent = 0, received = 0;
    // 同时交错至多 contexts 条独立链，尾组只发实际存在的链。
    std::vector<std::pair<std::size_t, std::size_t>> sequence;
    for (std::size_t base = 0; base < count / chain;) {
      const auto width = interleave
                             ? std::min(interleave, count / chain - base)
                             : std::min({config.contexts, count / chain - base, std::size_t{16}});
      for (std::size_t j = 0; j < chain; ++j)
        for (std::size_t i = 0; i < width; ++i)
          sequence.emplace_back(base + i, j);
      base += width;
    }
    std::vector<bool> done(count);
    for (std::size_t cycle = 0; cycle < limit && received < count; ++cycle) {
      auto request = samples[sent < count ? order[sent] : 0];
      if (sent < count) {
        const auto [id, j] = sequence[sent];
        request.steps      = chain;
        request.step       = j;
        request.chain_id   = id;
        if (j == 0 && overwrite)
          request.mode = AccumulatorMode::overwrite;
        if (j || overwrite)
          request.c.clear();
      }
      if (peer)
        peer->step(true);
      request.tag = sent;
      input.write(request);
      iv.write(sent < count);
      sc_core::sc_start(1, sc_core::SC_NS);
      if (ov.read() && ready.read()) {
        const auto& response = output.read();
        if (response.tag >= sent || done[response.tag] ||
            response.shape.k != ks[order[response.tag]] ||
            (sequence[response.tag].second + 1 == chain
                 ? response.d != expected[order[response.tag]]
                 : !response.d.empty()))
          throw std::runtime_error("研究示例数值或请求对应错误");
        done[response.tag] = true;
        ++received;
      }
      if (iv.read() && ir.read())
        ++sent;
      edge();
      if (measure && received == warmup && !window_begin) {
        window_begin = model.statistics();
        if (peer)
          peer_begin = peer->partition.statistics();
      }
      if (measure && received == warmup + measure && !window_end) {
        window_end = model.statistics();
        if (peer)
          peer_end = peer->partition.statistics();
      }
    }
    if (received != count) {
      const auto s = model.statistics();
      throw std::runtime_error("研究示例超出 --max-cycles：接收=" + std::to_string(s.accepted) +
                               "，返回=" + std::to_string(s.retired) +
                               "，DP任务=" + std::to_string(s.dp_tasks) +
                               "，回环令牌=" + std::to_string(s.credits_in_use));
    }
    iv.write(false);
    auto stats = model.statistics();
    if (peer) {
      // 独立客户端在 MMA 退休边界外排空，保留测量边界原始计数。
      for (std::size_t i = 0; i < limit && !peer->partition.idle(); ++i) {
        peer->step(false);
        edge();
      }
      if (!peer->partition.idle())
        throw std::runtime_error("竞争客户端未排空");
      peer->finish();
      stats.tmem_allocated_bytes = model.tensor_memory().allocated_bytes();
    }
    return stats;
  }
};

/** @brief 输出一个配置的参数、吞吐、复用、占用和停顿计数。
 *  @note 批次速率使用包含首尾采样拍的窗口；逐请求延迟使用握手拍号之差。
 *  @note 逐请求 CSV 可用于另行选取预热后的观测窗口，批次均值不作为理想峰值。
 */
void csv(const MmaPipelineConfig& c, Shape shape, const MmaStatistics& s, const Options& options,
         const Bench& bench) {
  auto   first = s.timings.front().accepted, last = s.timings.front().retired;
  double latency = 0;
  for (const auto& t : s.timings) {
    first = std::min(first, t.accepted);
    last  = std::max(last, t.retired);
    latency += static_cast<double>(t.retired - t.accepted);
  }
  const auto                                       cycles = static_cast<double>(last - first + 1);
  std::vector<std::pair<std::string, std::string>> cells;
  auto cell = [&](const std::string& name, const auto& value) {
    std::ostringstream stream;
    stream << std::setprecision(10) << value;
    cells.emplace_back(name, stream.str());
  };
  const bool hierarchical = c.hierarchical();
  const bool deferred     = c.deferred();
  const bool fused        = c.dp.fused_csa();
  const auto policy       = c.frame_admission;
  auto&      h            = c.hierarchy;
  cell("root_layout", h.root_layout == RootLayout::global       ? "global"
                      : h.root_layout == RootLayout::cluster    ? "cluster"
                      : h.root_layout == RootLayout::k16_banked ? "k16-banked"
                                                                : "banked");
  constexpr const char* return_modes[]{"fifo", "staged", "window", "banked"};
  cell("fixed_cpa", c.fixed_cpa ? 1 : 0);
  cell("c_return", return_modes[static_cast<unsigned>(c.c_return)]);
  cell("c_return_slots", c.c_return_slots());
  cell("c_response_fifo_depth", c.memory_link_depth() - c.c_return_slots());
  cell("root_banks", h.root_banks());
  cell("root_depth", c.queues.reductions / h.root_banks());
  cell("pair_ports", deferred ? "none" : h.pair_ports == BankPortMode::shared ? "1rw" : "1r1w");
  cell("pair_latency", deferred ? 0 : h.pair_latency);
  cell("final_borrow_policy", deferred ? "none" : h.group_demand ? "group_demand" : "legacy");
  if (c.dp.fixed_k16()) {
    const auto stages = c.finalizer_bits();
    cell("finalizer_stages", c.finalizer_stages);
    for (std::size_t i = 0; i < stages.size(); ++i)
      cell("finalizer_stage_" + std::to_string(i + 1) + "_bits", stages[i]);
    cell("final_cpa_max_slice_bits", c.finalizer_stages == 4 ? 43 : c.dp.k16_bits);
    cell("peak_finalizer", s.bounded.peak_finalizer);
    cell("k16_structure", c.dp.native16 ? "native16" : "pair8");
    cell("cpa_ports_per_cluster", c.cpa_ports());
    cell("active_root_banks", c.engine_count());
    cell("usable_root_entries", c.engine_count() * (c.queues.reductions / h.root_banks()));
    cell("product_cpa_lanes", c.multiplier_count());
    cell("product_cpa_result_bits", 22);
    cell("k16_carry_first", c.dp.carry_first ? 1 : 0);
    cell("k16_early_dispatch", c.early_k16_dispatch ? 1 : 0);
    cell("input_copy_bits_per_engine", c.dp.input_copy_bits());
    cell("serial_admission", c.serial_admission ? 1 : 0);
    cell("broadcast_bytes_per_cycle", 2 * c.broadcast_width * (c.rows + c.columns));
  }
  cell("feedback_latency", deferred && !c.dp.fixed_k16() ? h.feedback_latency : 0);
  cell("feedback_forward", deferred && h.feedback_forward ? 1 : 0);
  cell("deferred_fifo", deferred ? h.fifo[0] : 0);
  cell("state_slots", deferred ? c.state_slots() : 0);
  cell("write_mode", c.tmem.tag_ack ? "tagged" : "table");
  cell("acks_per_lane", c.tmem.tag_ack ? h.acks_per_lane : 0);
  cell("write_tags", c.tmem.tag_ack ? h.write_tags : 0);
  cell("tmem_mma_width", c.use_tmem ? c.tmem.width() : 0);
  cell("peak_write_tags", s.bounded.peak_tags);
  cell("peak_write_fifo", s.bounded.peak_write_fifo);
  cell("peak_root_bank", s.bounded.peak_root_bank);
  cell("peak_local_data_words", s.bounded.peak_local_words);
  for (std::size_t i = 0; i < 3; ++i) {
    cell("l" + std::to_string(i) + "_slots", hierarchical && !deferred ? h.cells(i) : 0);
    cell("l" + std::to_string(i) + "_peak_cells_per_dp", s.bounded.peak_cells[i]);
  }
  cell("frame_admission", policy == FrameAdmissionPolicy::group       ? "group"
                          : policy == FrameAdmissionPolicy::streaming ? "streaming"
                                                                      : "direct_short_k");
  cell("short_group_rows", c.short_group_rows);
  cell("short_entries_per_dp",
       policy == FrameAdmissionPolicy::direct_short_k ? c.short_entries : 0);
  cell("short_metadata_entries",
       policy == FrameAdmissionPolicy::direct_short_k ? c.short_entries * c.engine_count() : 0);
  cell("peak_short_per_dp", s.peak_short_per_dp);
  cell("short_live", s.short_live);
  cell("mixed_k", options.mixed);
  cell("mixed_seed", options.mixed_seed);
  cell("memory_architecture", c.use_tmem ? "tmem" : "unified");
  cell("chain_length", options.chain_length);
  if (options.chain_interleave)
    cell("chain_interleave", options.chain_interleave);
  cell("overwrite", options.overwrite);
  cell("tmem_capacity_bytes", c.use_tmem ? TmemGeometry::bytes : 0);
  cell("tmem_partition_bytes", c.use_tmem ? TmemGeometry::bytes / 4 : 0);
  cell("tmem_banks", c.use_tmem ? c.tmem.banks : 0);
  cell("tmem_ports", c.tmem.mode == BankPortMode::separate ? "1r1w" : "1rw");
  cell("tmem_arb", c.tmem.arbitration == TmemArbitration::source ? "source" : "direction");
  cell("tmem_xor_shift", c.tmem.xor_shift);
  cell("tmem_mapping", c.tmem.mapping == TmemMapping::lane     ? "lane"
                       : c.tmem.mapping == TmemMapping::linear ? "linear"
                                                               : "xor");
  cell("tmem_read_latency", c.tmem.read_latency);
  cell("tmem_write_latency", c.tmem.write_latency);
  cell("tmem_pending", c.tmem.pending);
  cell("tmem_allocated_bytes", s.tmem_allocated_bytes);
  cell("peak_tmem_bytes", s.peak_tmem_bytes);
  cell("peak_tmem_payload", s.peak_tmem_payload);
  cell("peak_tmem_pending", s.peak_tmem_pending);
  cell("final_ports_per_cluster", hierarchical ? c.final_ports() : 0);
  cell("memory_link_depth", c.memory_link_depth());
  cell("completion_depth", c.completion_depth());
  cell("borrowable_adders", c.reconfigurable() ? 4 * (c.final_ports() - 1) : 0);
  cell("route_tag_bits",
       c.reconfigurable() ? 4 * (c.final_ports() - 1) * (1 + c.adder_latency + c.engine_queue) : 0);
  cell("model_version", deferred             ? "dp-deferred-cpa-v1"
                        : c.use_tmem         ? "dp-tmem-v1"
                        : c.reconfigurable() ? "dp-reconfigurable-v1"
                        : hierarchical       ? "dp-hierarchical-v1"
                                             : "dp-local-v8");
  cell("reduction_architecture", deferred             ? "deferred-cpa"
                                 : c.reconfigurable() ? "reconfigurable"
                                 : hierarchical       ? "hierarchical"
                                                      : "dynamic");
  cell("output_buffer_bytes", c.output_buffer_bytes());
  const auto& reduction = c.dp.reduction;
  const auto  raw       = reduction.mode == DpReduction::raw;
  const auto  rne       = reduction.mode == DpReduction::shared ||
                   (raw && reduction.align_rounding == AlignRounding::rne);
  const auto aligned = reduction.aligned_bits();
  cell("window_bits", raw ? reduction.window_bits : 0);
  cell("align_rounding", rne ? "rne" : raw ? "rtz" : "none");
  const bool dual = c.dp.dual_row();
  cell("product_bits", c.dp.carry_first   ? 50
                       : c.dp.fixed_k16() ? 51
                       : dual             ? 51
                       : fused            ? 29
                                          : reduction.product_bits());
  cell("aligned_lane_bits", c.dp.fixed_k16() ? c.dp.k16_bits : aligned);
  cell("align_shifter_bits", c.dp.fixed_k16() ? 80 : dual ? 79 : aligned ? aligned - 1 : 0);
  cell("align_rne_units", rne ? c.engine_count() * c.dp.dp_width : 0);
  const auto binary = c.dp.topology == DpTopology::binary;
  const auto split  = c.dp.topology == DpTopology::csa2;
  cell("dp_topology", fused    ? (raw ? "raw-csa" : "fixed-csa")
                      : binary ? "binary"
                      : split  ? "csa2"
                               : "csa4");
  cell("csa_cycles", c.dp.fixed_k16() ? (c.dp.native16 ? 2 : 3)
                     : fused          ? c.dp.csa_cycles
                     : binary         ? 0
                     : split          ? 2
                                      : 4);
  const auto layout     = c.dp.csa_layout;
  const bool replicated = layout == CsaLayout::replicated;
  const bool fixed_csa  = c.dp.topology == DpTopology::fixed_csa;
  cell("csa_layout", c.dp.carry_first               ? "x2_r13"
                     : c.dp.fixed_k16()             ? (c.dp.native16 ? "native16" : "pair8")
                     : layout == CsaLayout::h31_l32 ? "h31_l32"
                     : layout == CsaLayout::h15_l24 ? "h15_l24"
                     : !fixed_csa                   ? "none"
                     : replicated                   ? "replicated"
                     : layout == CsaLayout::compact ? "compact"
                                                    : "full");
  // S2 每路四个粗移位控制各三份，符号七份。S0 输入副本另报。
  cell("dp_replica_bits", c.dp.carry_first ? 16 * (4 * 2 + 6) : replicated ? 48 : 0);
  // 每路六级渐宽移位器、80 位异或网络的最大直接控制端点数。未折算物理扇出。
  // 双行布局以同一译码控制的两行最大有效列计，符号最多同时控制两行。
  // x2_r13 三段控制分别最多对应 22、25、13 个选择端。
  cell("dp_shift_max_selects", c.dp.carry_first ? 25
                               : dual           ? 72
                               : fixed_csa      ? (replicated ? 40 : 80)
                                                : 0);
  cell("dp_sign_max_xors", c.dp.carry_first   ? 13
                           : c.dp.fixed_k16() ? c.dp.k16_bits
                           : dual             ? 158
                           : fixed_csa        ? (replicated ? 40 : 80)
                                              : 0);
  cell("dp_csa_bits", c.dp.fixed_k16() ? c.dp.k16_bits : deferred ? 87 : binary ? 0 : aligned + 3);
  cell("dp_compressors", c.dp.fixed_k16() ? (c.dp.native16 ? 15 : 16) * c.engine_count()
                         : binary         ? 0
                                          : (dual    ? 15
                                             : fused ? 7
                                                     : 6) *
                                        c.engine_count());
  cell("dp_max_compressor_layers", c.dp.fixed_k16() ? 3
                                   : dual           ? 5
                                   : fused          ? 4 / c.dp.csa_cycles
                                   : binary         ? 0
                                   : split          ? 2
                                                    : 1);
  const auto cpa_bits = aligned && !deferred ? aligned + 3 : 0;
  cell("dp_cpa_bits", cpa_bits);
  cell("dp_max_cpa_slice_bits", split ? 17 : cpa_bits);
  const auto arithmetic_stages = fused ? c.dp.stage_bits() : std::vector<unsigned>{};
  for (std::size_t i = 0; i < 7; ++i)
    cell("dp_stage_" + std::to_string(i + 1) + "_bits",
         i < arithmetic_stages.size() ? arithmetic_stages[i] : 0);
  std::array<unsigned, 6> stages{};
  if (!fused && aligned && c.dp.adder_latency == 2)
    stages = c.dp.reduction_stage_bits();
  for (unsigned i = 0; i < 6; ++i)
    cell("dp_reduce_stage_" + std::to_string(i + 1) + "_bits", stages[i]);
  for (unsigned i = 1; i <= 3; ++i)
    cell("integer_level_" + std::to_string(i) + "_bits", binary && aligned ? aligned + i : 0);
  cell("arithmetic_policy", deferred ? "fp16_deferred_rne"
                            : raw    ? (rne ? "fp16_raw_rne" : "fp16_raw_rtz")
                            : c.dp.reduction.mode == DpReduction::fixed ? "fp16_fixed_rne"
                            : c.dp.reduction.aligned()                  ? "fp16_shared_rne"
                                                                        : "fp16_tree_rne");
  cell("dp_total_latency", c.dp.latency());
  cell("guard_bits", c.dp.reduction.guard_bits);
  cell("partial_bits", c.dp.reduction.partial_bits());
  cell("align_latency", c.dp.reduction.aligned() ? c.dp.align_latency : 0);
  cell("hierarchy_pending", s.hierarchy_pending);
  cell("l0_output_extra", c.hierarchy.l0_output_extra);
  cell("peak_l0_output", s.bounded.peak_l0_output);
  cell("l0_priority", c.hierarchy.l0_priority);
  cell("l0_tail_share", c.hierarchy.l0_tail_share);
  cell("l0_1r1w", !deferred && c.hierarchy.l0_ports() == BankPortMode::separate ? 1 : 0);
  cell("peak_l0_physical", s.bounded.peak_l0_physical);
  cell("l0_burst", deferred ? 0 : c.hierarchy.l0_burst);
  cell("l0_tail_fifo", c.hierarchy.l0_tail_fifo);
  cell("l0_order_depth", c.l0_order_depth());
  cell("peak_l0_tail", s.bounded.peak_l0_tail);
  cell("peak_l0_order", s.bounded.peak_l0_order);
  auto l0_count = [&](const std::string& key, std::uint64_t BoundedStatistics::* member) {
    cell(key, s.bounded.*member);
    if (options.measure)
      cell("measure_" + key,
           bench.window_end->bounded.*member - bench.window_begin->bounded.*member);
  };
  l0_count("l0_tail_enqueued", &BoundedStatistics::l0_tail_enqueued);
  l0_count("l0_tail_sent", &BoundedStatistics::l0_tail_sent);
  l0_count("l0_tail_full", &BoundedStatistics::l0_tail_full);
  l0_count("l0_order_wait", &BoundedStatistics::l0_order_wait);
  l0_count("l0_input_blocked", &BoundedStatistics::l0_input_blocked);
  l0_count("l0_output_blocked", &BoundedStatistics::l0_output_blocked);
  l0_count("l0_l1_full", &BoundedStatistics::l0_l1_full);
  l0_count("l0_cross_k", &BoundedStatistics::l0_cross_k);
  l0_count("l0_partial_contests", &BoundedStatistics::l0_partial_contests);
  l0_count("l0_priority_changes", &BoundedStatistics::l0_priority_changes);
  l0_count("l0_port_wait", &BoundedStatistics::l0_port_wait);
  l0_count("l0_no_cell", &BoundedStatistics::l0_no_cell);
  l0_count("l0_reuse_reads", &BoundedStatistics::l0_reuse_reads);
  l0_count("l0_reuse_writes", &BoundedStatistics::l0_reuse_writes);
  l0_count("l0_dual_access", &BoundedStatistics::l0_dual_access);
  l0_count("l0_contention", &BoundedStatistics::l0_contention);
  cell("frames_per_dp", hierarchical ? c.hierarchy.frames : 0);
  cell("adder_data_register_bytes", c.dp.partial_bytes() * c.adders * c.adder_latency);
  for (std::size_t i = 0; i < 4; ++i) {
    const auto  key = "l" + std::to_string(i) + "_";
    const auto& st  = s.levels[i];
    cell(key + "adders", hierarchical ? c.level_adders(i) : 0);
    cell(key + "fifo", hierarchical ? (i == 3     ? c.queues.reductions
                                       : deferred ? 0
                                                  : c.hierarchy.fifo[i])
                                    : 0);
    cell(key + "peak_queued", st.peak_queued);
    cell(key + "peak_paired", st.peak_paired);
    auto count = [&](const std::string& name, std::uint64_t ReductionLevelStatistics::* member) {
      cell(key + name, st.*member);
      if (options.measure)
        cell("measure_" + key + name,
             bench.window_end->levels[i].*member - bench.window_begin->levels[i].*member);
    };
    count("issued", &ReductionLevelStatistics::issued);
    count("reads", &ReductionLevelStatistics::reads);
    count("writes", &ReductionLevelStatistics::writes);
    count("bypasses", &ReductionLevelStatistics::bypasses);
    count("pair_wait", &ReductionLevelStatistics::pair_wait);
    count("arbitration_wait", &ReductionLevelStatistics::arbitration_wait);
    count("fifo_full", &ReductionLevelStatistics::fifo_full);
    count("backpressure", &ReductionLevelStatistics::backpressure);
    cell(key + "utilization",
         c.level_adders(i)
             ? static_cast<double>(st.issued) / (cycles * static_cast<double>(c.level_adders(i)))
             : 0.0);
  }
  cell("operand_layout", c.operand_layout == OperandLayout::k_slice ? "k-slice"
                         : c.operand_layout == OperandLayout::xor32 ? "xor32"
                                                                    : "row-major");
  cell("broadcast_metadata", c.ordered_broadcast ? "ordered" : "full");
  cell("operand_reuse_enabled", c.operand_reuse ? 1 : 0);
  cell("operand_group_rows_override", c.operand_group_rows);
  cell("operand_group_columns_override", c.operand_group_columns);
  cell("group_order", c.group_order);
  cell("front_profile", c.front_profile ? 1 : 0);
  cell("panel_round_robin", c.panel_round_robin ? 1 : 0);
  cell("tile_round_robin", c.tile_round_robin ? 1 : 0);
  cell("balanced_writeback", c.balanced_writeback ? 1 : 0);
  cell("early_frame_release", (hierarchical || c.early_frame_release) ? 1 : 0);
  cell("writeback_selection_mask_bits", c.balanced_writeback ? 2 * c.engine_count() : 0);
  cell("clock_mhz", options.clock_mhz);
  cell("warmup_requests", options.measure ? options.warmup : 0);
  cell("measure_requests", options.measure);
  cell("batch_gflops", 2 * static_cast<double>(s.useful_products) / cycles *
                           static_cast<double>(options.clock_mhz) / 1000);
  if (options.measure) {
    const auto start = s.timings.at(options.warmup - 1).retired;
    const auto end   = s.timings.at(options.warmup + options.measure - 1).retired;
    double     flops = 0;
    for (auto i = options.warmup; i < options.warmup + options.measure; ++i) {
      const auto sh = s.timings.at(i).shape;
      flops += 2.0 * static_cast<double>(sh.m * sh.n * sh.k);
    }
    cell("measure_flops", flops);
    cell("measure_begin_cycle", start);
    cell("measure_end_cycle", end);
    cell("measure_cycles", end - start);
    if (c.use_tmem) {
      double slots        = static_cast<double>(end - start) * static_cast<double>(c.tmem.banks);
      auto   access_slots = static_cast<double>(end - start) * static_cast<double>(c.tmem.width());
      cell("measure_mma_read_utilization",
           static_cast<double>(bench.window_end->tmem_reads - bench.window_begin->tmem_reads) /
               access_slots);
      cell("measure_mma_write_utilization",
           static_cast<double>(bench.window_end->tmem_writes - bench.window_begin->tmem_writes) /
               access_slots);
      cell("measure_tmem_read_utilization",
           static_cast<double>(bench.window_end->tmem_reads - bench.window_begin->tmem_reads) /
               slots);
      cell("measure_tmem_write_utilization",
           static_cast<double>(bench.window_end->tmem_writes - bench.window_begin->tmem_writes) /
               slots);
    }
    cell("measure_flops_per_cycle", flops / static_cast<double>(end - start));
    cell("measure_gflops",
         flops / static_cast<double>(end - start) * static_cast<double>(options.clock_mhz) / 1000);
  }
  auto observation = [&](const std::string& name, std::uint64_t MmaStatistics::* member) {
    cell(name, s.*member);
    if (options.measure)
      cell("measure_" + name,
           bench.window_end.value().*member - bench.window_begin.value().*member);
  };
  if (options.measure) {
    cell("measure_dp_tasks", bench.window_end->dp_tasks - bench.window_begin->dp_tasks);
    cell("measure_useful_products",
         bench.window_end->useful_products - bench.window_begin->useful_products);
  }
  auto bounded = [&](const std::string& name, std::uint64_t BoundedStatistics::* member) {
    cell(name, s.bounded.*member);
    if (options.measure)
      cell("measure_" + name,
           bench.window_end->bounded.*member - bench.window_begin->bounded.*member);
  };
  bounded("root_bank_full", &BoundedStatistics::root_bank_full);
  bounded("root_select_conflicts", &BoundedStatistics::root_select_conflicts);
  bounded("root_read_conflicts", &BoundedStatistics::root_read_conflicts);
  bounded("c_return_buffered", &BoundedStatistics::c_return_buffered);
  bounded("c_return_commits", &BoundedStatistics::c_return_commits);
  bounded("c_return_input_stalls", &BoundedStatistics::c_return_input_stalls);
  bounded("c_return_bypasses", &BoundedStatistics::c_return_bypasses);
  bounded("root_write_conflicts", &BoundedStatistics::root_write_conflicts);
  bounded("root_c_second_writes", &BoundedStatistics::root_c_second_writes);
  bounded("root_response_conflicts", &BoundedStatistics::root_response_conflicts);
  bounded("ack_conflicts", &BoundedStatistics::ack_conflicts);
  bounded("tag_wait", &BoundedStatistics::tag_wait);
  bounded("tag_grants", &BoundedStatistics::tag_grants);
  bounded("tag_acks", &BoundedStatistics::tag_acks);
  bounded("write_fifo_full", &BoundedStatistics::write_fifo_full);
  bounded("g3_l2_borrowed", &BoundedStatistics::g3_borrowed);
  bounded("pair_wait_cycles", &BoundedStatistics::pair_wait_cycles);
  bounded("csa_updates", &BoundedStatistics::csa_updates);
  bounded("csa_merges", &BoundedStatistics::csa_merges);
  bounded("csa_forwarded", &BoundedStatistics::csa_forwarded);
  bounded("feedback_stalls", &BoundedStatistics::feedback_stalls);
  bounded("state_stalls", &BoundedStatistics::state_stalls);
  bounded("cpa_stalls", &BoundedStatistics::cpa_stalls);
  bounded("cpa_issued", &BoundedStatistics::cpa_issued);
  if (c.dp.fixed_k16()) {
    cell("chain_policy", c.forward_d() ? "tile-forward" : c.tile_chain() ? "tile" : "command");
    observation("tile_budget_wait", &MmaStatistics::tile_budget_wait);
    observation("tile_wait", &MmaStatistics::tile_wait);
    observation("tile_releases", &MmaStatistics::tile_releases);
    observation("chain_overlap", &MmaStatistics::chain_overlap);
    bounded("d_forward_fallback", &BoundedStatistics::d_forward_fallback);
    bounded("d_forward_hits", &BoundedStatistics::d_forward_hits);
    bounded("d_forward_port_wait", &BoundedStatistics::d_forward_port_wait);
    bounded("finalizer_low_cycles", &BoundedStatistics::low_cycles);
    bounded("finalizer_sum_cycles", &BoundedStatistics::sum_cycles);
    bounded("finalizer_norm_cycles", &BoundedStatistics::norm_cycles);
    bounded("finalizer_pack_cycles", &BoundedStatistics::pack_cycles);
  }
  for (std::size_t i = 0; i < 8; ++i) {
    auto prefix = "g" + std::to_string(i + 1) + "_";
    cell(prefix + "final", s.bounded.group_final[i]);
    cell(prefix + "borrowed", s.bounded.group_borrowed[i]);
  }
  observation("tmem_reads", &MmaStatistics::tmem_reads);
  observation("tmem_writes", &MmaStatistics::tmem_writes);
  observation("tmem_conflicts", &MmaStatistics::tmem_conflicts);
  observation("tmem_response_stalls", &MmaStatistics::tmem_response_stalls);
  observation("tmem_initialized_words", &MmaStatistics::tmem_initialized_words);
  observation("tmem_exported_words", &MmaStatistics::tmem_exported_words);
  observation("tmem_chain_wait", &MmaStatistics::tmem_chain_wait);
  if (c.use_tmem) {
    observation("tmem_mma_lost", &MmaStatistics::tmem_mma_lost);
    observation("tmem_peer_lost", &MmaStatistics::tmem_peer_lost);
    observation("tmem_mma_wait", &MmaStatistics::tmem_mma_wait);
    observation("tmem_peer_wait", &MmaStatistics::tmem_peer_wait);
    cell("peer_words", options.peer_words);
    cell("peer_partition", options.peer_partition);
    cell("peer_lanes", options.peer_lanes);
    cell("peer_start", options.peer_start);
    cell("peer_write_column", options.peer_write_column);
    cell("peer_jitter_seed", options.peer_jitter_seed);
    if (options.measure) {
      const auto& a = bench.peer_begin;
      const auto& b = bench.peer_end;
      cell("measure_peer_reads",
           options.peer_words ? b.client_reads.at(1) - a.client_reads.at(1) : 0);
      cell("measure_peer_writes",
           options.peer_words ? b.client_writes.at(1) - a.client_writes.at(1) : 0);
      cell("measure_peer_wait", options.peer_words ? b.client_wait.at(1) - a.client_wait.at(1) : 0);
    }
  }
  if (c.dp.fixed_k16()) {
    observation("k16_group_starts", &MmaStatistics::k16_group_starts);
    observation("k16_gap_eight", &MmaStatistics::k16_gap_eight);
  }
  observation("frame_requests", &MmaStatistics::frame_requests);
  observation("frame_acks", &MmaStatistics::frame_acks);
  observation("frame_releases", &MmaStatistics::frame_releases);
  observation("frame_credit_wait", &MmaStatistics::frame_credit_wait);
  observation("frame_port_wait", &MmaStatistics::frame_port_wait);
  observation("frame_ack_wait", &MmaStatistics::frame_ack_wait);
  observation("frame_group_wait", &MmaStatistics::frame_group_wait);
  observation("short_requests", &MmaStatistics::short_requests);
  observation("short_grants", &MmaStatistics::short_grants);
  observation("short_releases", &MmaStatistics::short_releases);
  observation("short_full", &MmaStatistics::short_full);
  observation("root_table_full", &MmaStatistics::root_table_full);
  observation("root_credit_blocked", &MmaStatistics::root_credit_blocked);
  observation("borrowed_l1", &MmaStatistics::borrowed_l1);
  observation("borrowed_l2", &MmaStatistics::borrowed_l2);
  observation("roots_accepted", &MmaStatistics::roots_accepted);
  observation("final_issues", &MmaStatistics::final_issues);
  observation("d_selected", &MmaStatistics::d_selected);
  if (options.measure) {
    cell("measure_c_reads", bench.window_end->c_reads - bench.window_begin->c_reads);
    cell("measure_d_writes", bench.window_end->d_writes - bench.window_begin->d_writes);
    cell("measure_shared_bytes",
         4 * (bench.window_end->shared_read_words - bench.window_begin->shared_read_words +
              bench.window_end->shared_write_words - bench.window_begin->shared_write_words));
  }
  observation("root_wait_c", &MmaStatistics::root_wait_c);
  observation("root_stalls", &MmaStatistics::root_stalls);
  observation("scheduler_idle", &MmaStatistics::scheduler_idle);
  observation("scheduler_frame_wait", &MmaStatistics::scheduler_frame_wait);
  observation("scheduler_panel_wait", &MmaStatistics::scheduler_panel_wait);
  observation("scheduler_channel_wait", &MmaStatistics::scheduler_channel_wait);
  observation("broadcast_order_wait", &MmaStatistics::broadcast_order_wait);
  observation("dp_no_join", &MmaStatistics::dp_no_join);
  observation("dp_incomplete", &MmaStatistics::dp_incomplete);
  observation("dp_no_grant", &MmaStatistics::dp_no_grant);
  observation("dp_event_blocked", &MmaStatistics::dp_event_blocked);
  observation("operand_root_missing", &MmaStatistics::operand_root_missing);
  observation("operand_root_blocked", &MmaStatistics::operand_root_blocked);
  if (options.measure) {
    for (const auto& [name, member] :
         std::vector<std::pair<std::string, std::uint64_t MmaStatistics::*>>{
             {"input_starvation", &MmaStatistics::input_starvation},
             {"d_write_stalls", &MmaStatistics::d_write_stalls},
             {"dp_stalls", &MmaStatistics::dp_stalls},
             {"output_stalls", &MmaStatistics::output_stalls},
             {"reservation_wait_stalls", &MmaStatistics::reservation_wait_stalls},
             {"partial_write_stalls", &MmaStatistics::partial_write_stalls},
             {"bank_conflicts", &MmaStatistics::bank_conflicts},
             {"credit_stalls", &MmaStatistics::credit_stalls}})
      cell("measure_" + name,
           bench.window_end.value().*member - bench.window_begin.value().*member);
  }
  cell("memory_profile", c.reference_memory() ? "shared32-v1" : "custom");
  cell("architecture_profile", c.reference_architecture() ? "tc128-dplocal-v5" : "custom");
  cell("dp_width", c.dp.dp_width);
  cell("rows", c.rows);
  cell("columns", c.columns);
  cell("dp_engines", c.engine_count());
  cell("multipliers", c.multiplier_count());
  cell("dp_tree_adders", deferred ? 0 : c.engine_count() * (binary ? c.dp.dp_width - 1 : 1));
  cell("contexts", c.contexts);
  cell("adders", c.adders);
  cell("mul_latency", c.dp.multiplier_latency);
  cell("dp_add_latency", fused ? 0 : c.dp.adder_latency);
  cell("add_latency", c.adder_latency);
  cell("mul_ii", c.dp.multiplier_ii);
  cell("dp_add_ii", c.dp.adder_ii);
  cell("add_ii", c.adder_ii);
  cell("broadcast_latency", c.broadcast_latency);
  cell("broadcast_fanout", c.broadcast_fanout);
  cell("broadcast_width", c.broadcast_width);
  cell("link_depth", c.link_depth);
  cell("engine_queue", c.engine_queue);
  cell("reservation_window", c.reservation_window);
  cell("reservation_window_metadata_entries", c.reservation_window * c.engine_count());
  cell("reservation_requests", s.reservation_requests);
  cell("reservation_grants", s.reservation_grants);
  cell("reservation_wait_stalls", s.reservation_wait_stalls);
  cell("reservation_window_stalls", s.reservation_window_stalls);
  cell("peak_reservation_window", s.peak_reservation_window);
  cell("writeback_queue", c.writeback_queue);
  cell("writeback_latency", c.writeback_latency);
  cell("credit_return_width", hierarchical ? 0 : c.reduction.return_width);
  cell("local_control_latency", hierarchical ? 0 : c.local.control_latency);
  cell("command_queue", c.queues.commands);
  cell("operand_buffers", c.queues.operands);
  cell("reduction_queue", c.queues.reductions);
  cell("completion_queue", c.queues.completions);
  cell("reduction_credits", hierarchical ? 0 : c.reduction_credits);
  cell("credit_limit", c.credit_limit());
  cell("word_bytes", 4);
  cell("shared_capacity_bytes", c.shared.capacity);
  cell("shared_banks", c.shared.bank.banks);
  cell("shared_read_ports", c.shared.bank.read_ports);
  cell("shared_write_ports", c.shared.bank.write_ports);
  cell("shared_read_words_per_cycle", c.shared.read_bandwidth);
  cell("shared_write_words_per_cycle", c.shared.write_bandwidth);
  cell("shared_read_latency", c.shared.read_latency);
  cell("shared_write_latency", c.shared.write_latency);
  cell("shared_pending_per_client", c.shared.pending);
  cell("shared_clients", c.shared.clients);
  cell("shared_separate", c.shared.bank.mode == BankPortMode::separate ? 1 : 0);
  cell("local_slots_per_dp", c.local_slots());
  cell("local_word_bits", c.local_word_bits());
  cell("local_capacity_bytes", c.local_word_bytes() * c.local_slots() * c.engine_count());
  cell("local_read_ports_per_dp", c.dp.fixed_k16() ? 0 : deferred ? 1 : hierarchical ? 3 : 2);
  cell("local_write_ports_per_dp", c.dp.fixed_k16() ? 0 : deferred ? 1 : hierarchical ? 3 : 2);
  cell("local_read_latency", c.local.read_latency);
  cell("local_write_latency", c.local.write_latency);
  cell("local_pending", hierarchical ? 0 : c.local.pending);
  auto nodes = [&](auto&& self, std::size_t leaves) -> std::size_t {
    std::size_t count = 1;
    if (leaves > 1) {
      const auto parts = std::min(leaves, c.broadcast_fanout);
      for (std::size_t i = 0; i < parts; ++i)
        count += self(self, leaves / parts + (i < leaves % parts ? 1 : 0));
    }
    return count;
  };
  const auto nodes_bytes = 2 * c.broadcast_width * c.link_depth *
                           (c.rows * nodes(nodes, c.columns) + c.columns * nodes(nodes, c.rows));
  const auto links_bytes = 4 * c.broadcast_width * (c.rows + c.columns + 2 * c.engine_count());
  cell("broadcast_node_data_bytes", nodes_bytes);
  cell("broadcast_channel_data_bytes", links_bytes);
  report_mma_resources(c, nodes_bytes + links_bytes, cell);
  cell("operand_announcement_entries", c.operand_reuse ? c.queues.operands + 2 : 0);
  cell("operand_descriptor_entries", c.queues.operands);
  cell("operand_panel_metadata_entries", c.operand_reuse ? c.operand_panel_count() : 0);
  cell("operand_data_bytes", s.operand_data_bytes);
  cell("operand_active_bytes", s.operand_active_bytes);
  cell("operand_active_panels", s.operand_active_panels);
  cell("operand_panel_count", c.operand_panel_count());
  cell("operand_panel_bytes", c.operand_panel_bytes());
  const auto operand_group = c.operand_group_shape(shape);
  cell("operand_group_m", operand_group.m);
  cell("operand_group_n", operand_group.n);
  cell("peak_operand_data_bytes", s.peak_operand_data_bytes);
  cell("peak_operand_panels", s.peak_operand_panels);
  cell("operand_panels", s.operand_panels);
  cell("a_requested_words", s.a_requested_words);
  cell("b_requested_words", s.b_requested_words);
  cell("a_reused_words", s.a_requested_words - s.a_read_words);
  cell("b_reused_words", s.b_requested_words - s.b_read_words);
  cell("a_requested_elements", s.a_requested_elements);
  cell("b_requested_elements", s.b_requested_elements);
  cell("local_cell_metadata_entries", (deferred       ? c.state_slots()
                                       : hierarchical ? h.cells(0) + h.cells(1) + h.cells(2)
                                                      : c.local_slots()) *
                                          c.engine_count());
  cell("local_frame_metadata_entries", c.frame_capacity() * c.engine_count());
  cell("local_node_slot_entries",
       hierarchical ? 0 : c.local_slots() * c.engine_count() * (2 * (64 / c.dp.dp_width) - 1));
  cell("dependency_metadata_entries",
       hierarchical ? 0 : c.local_slots() * c.engine_count() * (2 * (64 / c.dp.dp_width) - 1));
  cell("local_read_snapshot_bytes", hierarchical ? 0 : 8 * c.local.pending * c.engine_count());
  cell("local_write_candidate_bytes", hierarchical ? 0 : 8 * c.local.pending * c.engine_count());
  cell("local_port_channel_data_bytes", hierarchical ? 0 : 48 * c.engine_count());
  cell("local_commit_channel_data_bytes", hierarchical ? 0 : 16 * c.engine_count());
  cell("local_task_channel_data_bytes", hierarchical ? 0 : 16 * c.engine_count());
  cell("local_control_pending_entries", hierarchical ? 0 : c.local.pending * c.engine_count());
  cell("compute_result_channel_data_bytes", hierarchical ? 0 : 8 * (c.engine_count() + c.adders));
  cell("writeback_data_capacity_bytes", 4 * c.writeback_queue);
  cell("reduction_task_data_capacity_bytes",
       (hierarchical ? c.dp.partial_bytes() + 4 : 16) * c.queues.reductions);

  cell("dp_data_register_bytes", (c.engine_count() * c.dp.data_bits() + 7) / 8);
  std::size_t occupied = 0, reserved = 0, frames = 0, peak_occupied = 0, peak_reserved = 0,
              peak_frames          = 0;
  std::uint64_t reservation_stalls = 0, read_stalls = 0, write_stalls = 0;
  for (const auto& st : s.local) {
    occupied += st.occupied;
    reserved += st.reserved;
    frames += st.frames;
    peak_occupied += st.peak_occupied;
    peak_reserved += st.peak_reserved;
    peak_frames += st.peak_frames;
    reservation_stalls += st.reservation_stalls;
    read_stalls += st.read_stalls;
    write_stalls += st.write_stalls;
  }
  cell("local_occupied", occupied);
  cell("local_reserved", reserved);
  cell("local_frames", frames);
  cell("peak_local_occupied_sum", peak_occupied);
  cell("peak_local_reserved_sum", peak_reserved);
  cell("peak_local_frames_sum", peak_frames);
  cell("local_reservation_stalls", reservation_stalls);
  cell("local_read_stalls", read_stalls);
  cell("local_write_stalls", write_stalls);
  std::size_t   free_slots = 0, over = 0, control_pending = 0, control_ready = 0;
  std::uint64_t feedback_samples = 0, feedback_total = 0, feedback_min = no_cycle, feedback_max = 0;
  for (const auto& st : s.local) {
    free_slots += st.free_slots;
    over += st.peak_over_minimum;
    feedback_samples += st.feedback_samples;
    feedback_total += st.feedback_total;
    feedback_min = std::min(feedback_min, st.feedback_min);
    feedback_max = std::max(feedback_max, st.feedback_max);
  }
  for (const auto& st : s.controls) {
    control_pending += st.peak_pending;
    control_ready += st.peak_ready;
  }
  cell("local_free_slots", free_slots);
  cell("peak_over_minimum_sum", over);
  cell("feedback_samples", feedback_samples);
  cell("feedback_mean", feedback_samples ? static_cast<double>(feedback_total) /
                                               static_cast<double>(feedback_samples)
                                         : 0.0);
  cell("feedback_min", feedback_samples ? feedback_min : 0);
  cell("feedback_max", feedback_max);
  cell("peak_local_control_pending_sum", control_pending);
  cell("peak_local_control_ready_sum", control_ready);

  cell("input_starvation", s.input_starvation);
  cell("output_stalls", s.output_stalls);
  cell("m", shape.m);
  cell("n", shape.n);
  cell("k", options.mixed == "off" ? shape.k : 0);
  cell("requests", s.retired);
  cell("batch_cycles", last - first + 1);
  cell("mean_latency", latency / static_cast<double>(s.retired));
  // 最近秩分位数。窗口指标只包含在窗口内退休的请求。
  auto distribution = [&](std::string prefix, std::size_t start, std::size_t n) {
    std::vector<std::uint64_t> values;
    double                     total = 0;
    for (auto i = start; i < start + n; ++i) {
      const auto& t = s.timings[i];
      values.push_back(t.retired - t.accepted);
      total += static_cast<double>(values.back());
    }
    std::sort(values.begin(), values.end());
    if (start)
      cell(prefix + "mean_latency", total / static_cast<double>(n));
    cell(prefix + "p95_latency", values[(95 * n - 1) / 100]);
    cell(prefix + "p99_latency", values[(99 * n - 1) / 100]);
  };
  distribution("", 0, s.retired);
  if (options.measure)
    distribution("measure_", options.warmup, options.measure);
  // 各配置的 DP 数可不同，按编号输出同一 CSV 单元内以 | 分隔的序列。
  std::ostringstream rates, intervals, continuous;
  for (std::size_t i = 0; i < s.dp_issue.size(); ++i) {
    const auto& st = s.dp_issue[i];
    if (i) {
      rates << "|";
      intervals << "|";
      continuous << "|";
    }
    rates << static_cast<double>(st.issued) / cycles;
    intervals << (st.issued > 1
                      ? static_cast<double>(st.interval_total) / static_cast<double>(st.issued - 1)
                      : 0.0);
    continuous << st.consecutive;
  }
  cell("per_dp_issue_rate", rates.str());
  cell("per_dp_mean_interval", intervals.str());
  cell("per_dp_consecutive", continuous.str());
  cell("mma_per_cycle", static_cast<double>(s.retired) / cycles);
  cell("products_per_cycle", static_cast<double>(s.useful_products) / cycles);
  for (std::size_t i = 0; i < 5; ++i)
    cell(i == 4 ? "dp_issue_interval_5plus" : "dp_issue_interval_" + std::to_string(i + 1),
         s.dp_issue_intervals[i]);
  cell("dp_issue_interval_samples", s.dp_issue_interval_samples);
  cell("dp_issue_interval_mean", s.dp_issue_interval_samples
                                     ? static_cast<double>(s.dp_issue_interval_total) /
                                           static_cast<double>(s.dp_issue_interval_samples)
                                     : 0.0);
  cell("dp_utilization",
       static_cast<double>(s.dp_tasks) / (cycles * static_cast<double>(c.engine_count())));
  cell("lane_utilization", static_cast<double>(s.useful_products) /
                               (cycles * static_cast<double>(c.multiplier_count())));
  cell("operand_reuse",
       static_cast<double>(s.operand_uses) / static_cast<double>(s.a_reads + s.b_reads));
  cell("packing_efficiency", static_cast<double>(2 * (s.a_reads + s.b_reads)) /
                                 static_cast<double>(4 * (s.a_read_words + s.b_read_words)));
  cell("shared_read_bytes", 4 * s.shared_read_words);
  cell("shared_write_bytes", 4 * s.shared_write_words);
  cell("local_read_bytes", c.local_word_bytes() * s.partial_reads);
  cell("local_write_bytes", c.local_word_bytes() * s.partial_writes);
  cell("peak_shared_bytes", s.peak_storage.shared);
  cell("packed_local_read_bits", c.local_word_bits() * s.partial_reads);
  cell("packed_local_write_bits", c.local_word_bits() * s.partial_writes);
  cell("packed_peak_local_bits", s.peak_storage.local / c.local_word_bytes() * c.local_word_bits());
  cell("packed_reduction_task_bits",
       hierarchical ? (reduction.partial_bits() + 32) * c.queues.reductions : 0);
  cell("peak_local_bytes", s.peak_storage.local);
  cell("dp_tasks", s.dp_tasks);
  cell("useful_products", s.useful_products);
  cell("operand_uses", s.operand_uses);
  cell("a_reads", s.a_reads);
  cell("b_reads", s.b_reads);
  cell("a_read_words", s.a_read_words);
  cell("b_read_words", s.b_read_words);
  cell("shared_read_words", s.shared_read_words);
  cell("shared_write_words", s.shared_write_words);
  cell("partial_reads", s.partial_reads);
  cell("partial_writes", s.partial_writes);
  cell("c_reads", s.c_reads);
  cell("d_writes", s.d_writes);
  cell("add_tasks", s.add_tasks);
  cell("binary_adds", s.binary_adds);
  cell("admission_stalls", s.admission_stalls);
  cell("operand_buffer_stalls", s.operand_buffer_stalls);
  cell("operand_wait_stalls", s.operand_wait_stalls);
  cell("dp_stalls", s.dp_stalls);
  cell("reduction_stalls", s.reduction_stalls);
  cell("dependency_stalls", s.dependency_stalls);
  cell("partial_write_stalls", s.partial_write_stalls);
  cell("d_write_stalls", s.d_write_stalls);
  cell("response_stalls", s.response_stalls);
  cell("peak_contexts", s.peak_contexts);
  cell("peak_commands", s.peak_commands);
  cell("peak_operands", s.peak_operands);
  cell("peak_reductions", s.peak_reductions);
  cell("peak_completions", s.peak_completions);
  cell("bank_conflicts", s.bank_conflicts);
  cell("memory_response_stalls", s.memory_response_stalls);
  cell("broadcast_flits", s.broadcast_flits);
  cell("broadcast_deliveries", s.broadcast_deliveries);
  cell("broadcast_stalls", s.broadcast_stalls);
  cell("wakeup_events", s.wakeup_events);
  cell("wakeup_stalls", s.wakeup_stalls);
  cell("selection_stalls", s.selection_stalls);
  cell("peak_wakeups", s.peak_wakeups);
  cell("peak_writebacks", s.peak_writebacks);
  cell("peak_broadcast", s.peak_broadcast);
  cell("credit_stalls", s.credit_stalls);
  cell("credits_in_use", s.credits_in_use);
  cell("peak_reduction_credits", s.peak_reduction_credits);
  static bool header = false;
  if (!header) {
    for (std::size_t i = 0; i < cells.size(); ++i)
      std::cout << (i ? "," : "") << cells[i].first;
    std::cout << '\n';
    header = true;
  }
  for (std::size_t i = 0; i < cells.size(); ++i)
    std::cout << (i ? "," : "") << cells[i].second;
  std::cout << '\n';
}
}

/** @brief 研究入口；--sweep-hardware 和 --sweep-shapes 可组合，输出 CSV。 */
int sc_main(int argc, char** argv) {
  try {
    Options options;
    for (int i = 1; i < argc; ++i) {
      const std::string key = argv[i];
      if (key == "--help") {
        std::cout
            << "mma_study --dp 4|8|16|fp16-k16|fp16-root9 --finalizer-stages 2|3|4 --m M --n N --k "
               "K "
               "--requests 数量\n"
            << "  --frame-admission group|streaming|direct_short_k --short-entries 1..24 "
               "--short-group-rows 4|8|16\n"
            << "  --fixed-cpa 0|1 --root-c-writes 1|2 --c-return fifo|staged|window|banked\n"
            << "  --chain-policy command|tile|tile-forward --peer-words 0..32 --peer-partition "
               "0..3 --peer-lanes 1..32 --peer-start 0..31\n"
            << "  --peer-write-column 1..31 --peer-jitter-seed 0..4294967295\n"
            << "  --memory-architecture unified|tmem --tmem-ports 1rw|1r1w --tmem-mapping "
               "lane|linear|xor\n"
            << "  --tmem-arb source|direction --tmem-xor-shift 0..4（默认 xor、2、source）\n"
            << "  --tmem-banks 数量 --tmem-pending 数量 --tmem-read-latency 拍数 "
               "--tmem-write-latency 拍数 --chain-length 数量 --overwrite\n"
            << "  --sweep-hardware --sweep-shapes --timings 文件 --vcd 前缀 --trace-compute\n"
            << "  基线：shared 为 64 KiB、32 bank、1RW；每 DP 为 4W 个 FP32 槽、2R2W，标准阵列合计 "
               "2 KiB 数据。\n"
            << "  --reduction-architecture dynamic|hierarchical|reconfigurable|deferred-cpa "
               "--final-ports 1..4 "
               "--mixed-k ordered|random|all-ordered|all-random|tail-ordered|tail-random\n"
            << "  --root-layout global|cluster|banked|k16-banked --final-borrow-policy "
               "legacy|group_demand\n"
            << "  --l0-slots N --l1-slots N --l2-slots N --pair-ports 1rw|1r1w --pair-latency "
               "1|2\n"
            << "  --write-mode table|tagged --write-tags N --acks-per-lane 1|2 --tmem-mma-width "
               "N\n"
            << "  --window-bits 25|27|30 --align-rounding rtz|rne (raw only)\n"
            << "  --dp-reduction tree|shared|fixed|raw --guard-bits 0|8|16 (raw 0..8|16) "
               "--align-latency 1..8\n"
            << "  --dp-topology binary|csa4|csa2|fixed-csa|raw-csa --csa-cycles 1|2\n"
            << "  --csa-layout full|compact|replicated|h31_l32|h15_l24 （fixed-csa 或 "
               "deferred-cpa）\n"
            << "  --dp 16 --k 16 --k16-native 85 --cpa-ports 1|2|4 "
               "--serial-admission 0|1 --chain-interleave 1..16\n"
            << "  --k16-early-dispatch 0|1，旧树对照需 TCMODEL_DP16_HISTORY\n"
            << "  --feedback-latency 2..5 --feedback-forward 0|1 --state-slots 0|数量 "
               "（deferred-cpa）\n"
            << "  --arithmetic-timing optimistic|nominal|conservative\n"
            << "  --l0-priority 0..3 --l0-tail-share 0..2 --l0-output-extra 0..4\n"
            << "  --l0-burst 1..4 --l0-tail-fifo 0..8 (reconfigurable, 24 adders)\n"
            << "  --frames-per-dp 数量 --l0-fifo "
               "深度 --l1-fifo 深度 --l2-fifo 深度\n"
            << "  --operand-layout row-major|xor32|k-slice --operand-reuse 0|1 "
               "--broadcast-metadata full|ordered\n"
            << "  --group-order 0..6 --front-profile 0|1 （分离配对槽）\n"
            << "  --operand-group-rows 行 --operand-group-columns 列 --panel-round-robin 0|1\n"
            << "  --tile-round-robin 0|1 --balanced-writeback 0|1 --early-frame-release 0|1\n"
            << "  --warmup-requests 数量 --measure-requests 数量 --clock-mhz 频率 --mixed-seed "
               "种子\n"
            << "  --shared-capacity 字节 --shared-banks 数量 --shared-read-words 数量 "
               "--shared-write-words 数量\n"
            << "  --reservation-window 控制记录数 --local-control-latency 拍数 "
               "--credit-return-width 数量\n"
            << "  --local-reduction-slots 槽数 --local-read-latency 拍数 --local-write-latency "
               "拍数 --local-pending 项数\n"
            << "  --shared-separate 0|1 --read-latency 拍数 --write-latency 拍数\n"
            << "  --rows 数量 --columns 数量 --contexts 数量 --adders 数量(分层 32|24) "
               "--mul-latency 拍数 "
               "--dp-add-latency 拍数\n"
            << "  --mul-ii 拍数 --dp-add-ii 拍数 --add-ii 拍数 --broadcast-width FP16元素数 "
               "--reduction-credits 数量\n";
        return 0;
      }
      if (key == "--tmem-arb" || key == "--c-return" || key == "--chain-policy" ||
          key == "--reduction-architecture" || key == "--dp-topology" || key == "--csa-layout" ||
          key == "--align-rounding" || key == "--dp-reduction" || key == "--arithmetic-timing" ||
          key == "--root-layout" || key == "--pair-ports" || key == "--write-mode" ||
          key == "--broadcast-metadata" || key == "--final-borrow-policy") {
        if (++i >= argc)
          throw std::invalid_argument("参数缺少取值：" + key);
        std::string v      = argv[i];
        auto        choice = [&](std::string code, std::initializer_list<std::string_view> vals) {
          auto it = std::find(vals.begin(), vals.end(), v);
          if (it == vals.end())
            throw std::invalid_argument("参数取值非法：" + key);
          options.overrides.emplace_back(code, static_cast<std::size_t>(it - vals.begin()));
        };
        if (key == "--tmem-arb")
          choice("--tmem-arb-code", {"source", "direction"});
        if (key == "--c-return")
          choice("--c-return-code", {"fifo", "staged", "window", "banked"});
        if (key == "--chain-policy")
          choice("--chain-policy-code", {"command", "tile", "tile-forward"});
        if (key == "--broadcast-metadata")
          choice("--ordered-broadcast", {"full", "ordered"});
        if (key == "--reduction-architecture")
          choice("--architecture-code",
                 {"dynamic", "hierarchical", "reconfigurable", "deferred-cpa"});
        if (key == "--csa-layout")
          choice("--csa-layout-code", {"full", "compact", "replicated", "h31_l32", "h15_l24"});
        if (key == "--dp-topology")
          choice("--topology-code", {"binary", "csa4", "csa2", "fixed-csa", "raw-csa"});
        if (key == "--dp-reduction")
          choice("--reduction-code", {"tree", "shared", "fixed", "raw"});
        if (key == "--align-rounding")
          choice("--align-rounding-code", {"rtz", "rne"});
        if (key == "--root-layout")
          choice("--root-layout-code", {"global", "cluster", "banked", "k16-banked"});
        if (key == "--pair-ports")
          choice("--pair-ports-code", {"1rw", "1r1w"});
        if (key == "--write-mode")
          choice("--write-mode-code", {"table", "tagged"});
        if (key == "--final-borrow-policy")
          choice("--borrow-code", {"legacy", "group_demand"});
        if (key == "--arithmetic-timing") {
          if (v != "optimistic" && v != "nominal" && v != "conservative")
            throw std::invalid_argument("算术时序无效");
          auto add = v == "optimistic" ? 1 : v == "nominal" ? 2 : 3;
          options.overrides.emplace_back("--mul-latency", v == "conservative" ? 2 : 1);
          options.overrides.emplace_back("--dp-add-latency", add);
          options.overrides.emplace_back("--add-latency", add);
        }
        continue;
      }
      if (key == "--operand-layout") {
        if (++i == argc)
          throw std::invalid_argument("缺少操作数布局参数");
        const std::string layout = argv[i];
        if (layout != "row-major" && layout != "xor32" && layout != "k-slice")
          throw std::invalid_argument("操作数布局模式无效");
        options.overrides.emplace_back("--layout-code", layout == "k-slice" ? 2
                                                        : layout == "xor32" ? 1
                                                                            : 0);
        continue;
      }
      if (key == "--overwrite") {
        options.overwrite = true;
        continue;
      }
      if (key == "--sweep-hardware") {
        options.hardware = true;
        continue;
      }
      if (key == "--sweep-shapes") {
        options.shapes = true;
        continue;
      }
      if (key == "--trace-compute") {
        options.internals = true;
        continue;
      }
      if (++i >= argc)
        throw std::invalid_argument("参数缺少取值：" + key);
      if (key == "--frame-admission") {
        std::string v = argv[i];
        if (v != "group" && v != "streaming" && v != "direct_short_k")
          throw std::invalid_argument("未知准入策略");
        options.overrides.emplace_back("--frame-admission-code", v == "group"       ? 0
                                                                 : v == "streaming" ? 1
                                                                                    : 2);
        continue;
      }
      if (key == "--memory-architecture" || key == "--tmem-ports" || key == "--tmem-mapping") {
        std::string v = argv[i];
        if (key == "--memory-architecture" && (v == "tmem" || v == "unified"))
          options.overrides.emplace_back("--tmem-code", v == "tmem");
        else if (key == "--tmem-ports" && (v == "1r1w" || v == "1rw"))
          options.overrides.emplace_back("--tmem-port-code", v == "1r1w");
        else if (key == "--tmem-mapping" && (v == "lane" || v == "linear" || v == "xor"))
          options.overrides.emplace_back("--tmem-map-code", v == "xor" ? 2 : v == "linear");
        else
          throw std::invalid_argument("非法 TMEM 参数");
        continue;
      }
      if (key == "--mixed-k") {
        options.mixed = argv[i];
        if (options.mixed != "ordered" && options.mixed != "random" &&
            options.mixed != "all-ordered" && options.mixed != "all-random" &&
            options.mixed != "tail-ordered" && options.mixed != "tail-random")
          throw std::invalid_argument("混合 K 模式无效");
        continue;
      }
      if (key == "--vcd") {
        options.waveform = argv[i];
        continue;
      }
      if (key == "--timings") {
        options.timings = argv[i];
        continue;
      }
      if (key == "--dp" &&
          (std::string_view(argv[i]) == "fp16-k16" || std::string_view(argv[i]) == "fp16-root9")) {
        options.k16_profile   = true;
        options.root9_profile = std::string_view(argv[i]) == "fp16-root9";
        options.config =
            options.root9_profile ? MmaPipelineConfig::fp16_root9() : MmaPipelineConfig::fp16_k16();
        continue;
      }
      const auto value = number(argv[i]);
      if (key == "--peer-words")
        options.peer_words = value;
      else if (key == "--peer-partition")
        options.peer_partition = value;
      else if (key == "--peer-write-column")
        options.peer_write_column = value;
      else if (key == "--peer-jitter-seed") {
        if (value > UINT32_MAX)
          throw std::invalid_argument("竞争流随机种子须为 32 位无符号数");
        options.peer_jitter_seed = static_cast<std::uint32_t>(value);
      } else if (key == "--peer-start")
        options.peer_start = value;
      else if (key == "--peer-lanes")
        options.peer_lanes = value;
      else if (key == "--mixed-seed") {
        if (value > UINT32_MAX)
          throw std::invalid_argument("随机种子应为 32 位无符号整数");
        options.mixed_seed = static_cast<std::uint32_t>(value);
      } else if (key == "--chain-interleave") {
        if (!value || value > 16)
          throw std::invalid_argument("累加链交错数应为 1～16");
        options.chain_interleave = value;
      } else if (key == "--chain-length")
        options.chain_length = value;
      else if (key == "--dp") {
        options.root9_profile = options.k16_profile = false;
        options.config                              = MmaPipelineConfig::profile(value);
      } else if (key == "--m")
        options.shape.m = value;
      else if (key == "--n")
        options.shape.n = value;
      else if (key == "--k")
        options.shape.k = value;
      else if (key == "--requests")
        options.requests = value;
      else if (key == "--max-cycles")
        options.max_cycles = value;
      else if (key == "--warmup-requests")
        options.warmup = value;
      else if (key == "--measure-requests")
        options.measure = value;
      else if (key == "--clock-mhz")
        options.clock_mhz = value;
      else {
        apply(options.config, key, value);
        options.overrides.push_back({key, value});
      }
    }
    if (!options.requests || !options.max_cycles || !options.clock_mhz ||
        (options.measure && !options.warmup))
      throw std::invalid_argument("请求数量和时钟预算必须为正数");
    if (options.mixed != "off") {
      if (options.shapes)
        throw std::invalid_argument("混合 K 不能同时扫描 Shape");
      options.shape.k = 64;
    }
    const auto shape = options.shape;
    if (!shape.m || shape.m > 16 || !shape.n || shape.n > 8 || !shape.k || shape.k > 64)
      throw std::invalid_argument("Shape 超出支持范围");
    std::vector<std::unique_ptr<Bench>> benches;
    for (const auto width : options.hardware
                                ? std::vector<std::size_t>{4, 8, 16}
                                : std::vector<std::size_t>{options.config.dp.dp_width}) {
      if (options.k16_profile && options.hardware)
        throw std::invalid_argument("固定 K16 不能扫描 DP 宽度");
      auto config = options.root9_profile ? MmaPipelineConfig::fp16_root9()
                    : options.k16_profile ? MmaPipelineConfig::fp16_k16()
                                          : MmaPipelineConfig::profile(width);
      for (const auto& [key, value] : options.overrides)
        apply(config, key, value);
      configure_csa(config, options);
      if (!config.reconfigurable() && !config.deferred())
        for (const auto& [key, value] : options.overrides)
          if (key == "--final-ports")
            throw std::invalid_argument("端口扫描仅用于 reconfigurable 或 deferred-cpa");
      if (!config.hierarchical())
        for (const auto& [key, value] : options.overrides)
          if (key == "--frames-per-dp" || key.ends_with("-fifo"))
            throw std::invalid_argument("帧数或分层 FIFO 仅用于 hierarchical");
      if (!options.peer_write_column || options.peer_write_column >= TmemGeometry::granule ||
          (options.peer_jitter_seed && (!options.peer_words || options.peer_words > 16)))
        throw std::invalid_argument("竞争流写列为 1～31，随机突发要求每方向平均 1～16 字");
      if (options.peer_words > 32 || options.peer_partition >= 4 || !options.peer_lanes ||
          options.peer_lanes > 32 || options.peer_start >= options.peer_lanes ||
          (options.peer_words &&
           (!config.use_tmem ||
            (options.chain_length > 1 &&
             (options.chain_interleave ? options.chain_interleave : config.contexts) >= 16))))
        throw std::invalid_argument(
            "竞争流要求 TMEM 空余一个区域，每拍 0～32 字、分区 0～3、1～32 lane");
      if (options.chain_interleave &&
          (options.chain_interleave > config.contexts || options.chain_length <= 1))
        throw std::invalid_argument("交错需多步累加且不得超过上下文数");
      if (!options.chain_length || options.chain_length > 16 ||
          (options.chain_length > 1 && options.mixed != "off") ||
          (!config.use_tmem && (options.chain_length > 1 || options.overwrite)))
        throw std::invalid_argument("累加链需要固定 K 的 TMEM 模式，链长 1～16");
      for (const auto& item : options.overrides)
        if (!config.use_tmem && item.first.starts_with("--tmem-") && item.first != "--tmem-code")
          throw std::invalid_argument("TMEM 参数需要启用 TMEM");
      for (const auto& item : options.overrides)
        if (item.first == "--short-entries" &&
            config.frame_admission != FrameAdmissionPolicy::direct_short_k)
          throw std::invalid_argument("轻量预留只用于 direct_short_k");
      for (const auto& item : options.overrides)
        if (item.first == "--write-tags" && !config.tmem.tag_ack)
          throw std::invalid_argument("写标签数量需要 tagged 模式");
      for (const auto& item : options.overrides)
        if (item.first == "--align-latency" && !config.dp.reduction.aligned())
          throw std::invalid_argument("对齐延迟只用于定点树");
      config.validate();
      benches.push_back(
          std::make_unique<Bench>(("profile" + std::to_string(width)).c_str(), config));
    }
    sc_core::sc_report_handler::set_actions(sc_core::SC_INFO, sc_core::SC_DO_NOTHING);
    std::unique_ptr<sc_core::sc_trace_file, decltype(&sc_core::sc_close_vcd_trace_file)> trace(
        options.waveform.empty() ? nullptr
                                 : sc_core::sc_create_vcd_trace_file(options.waveform.c_str()),
        sc_core::sc_close_vcd_trace_file);
    if (trace) {
      trace->set_time_unit(1, sc_core::SC_NS);
      for (const auto& b : benches)
        b->model.trace(trace.get(), options.internals);
    }
    std::ofstream timings;
    if (!options.timings.empty()) {
      timings.open(options.timings);
      if (!timings)
        throw std::invalid_argument("无法创建时序 CSV");
      timings << "dp_width,m,n,k,tag,accepted,first_issue,compute_done,retired";
      if (benches.front()->config.front_profile)
        timings << ",sequence,seen,budget,admitted,dispatch,collected,roots,last_dispatch,"
                   "pending_wait,credit_wait,lock_wait,panel_wait,channel_wait";
      timings << '\n';
    }
    const auto shapes =
        options.shapes
            ? std::vector<Shape>{{1, 1, 1},   {4, 4, 4},   {8, 8, 8},   {16, 8, 4}, {16, 8, 8},
                                 {16, 8, 16}, {16, 8, 32}, {16, 8, 64}, {3, 5, 7},  {7, 3, 17}}
            : std::vector<Shape>{shape};
    for (auto& bench : benches)
      for (const auto s : shapes) {
        (void)bench->config.operand_group_shape(s);
        const auto tail = std::max<std::size_t>(64, bench->config.contexts);
        const auto max  = std::numeric_limits<std::size_t>::max();
        if (options.measure &&
            (options.measure > max - tail || options.warmup > max - tail - options.measure))
          throw std::invalid_argument("测量请求数量溢出");
        auto count = options.measure ? options.warmup + options.measure + tail : options.requests;
        if (count % options.chain_length) {
          if (!options.measure || count > max - options.chain_length)
            throw std::invalid_argument("总请求数必须覆盖完整累加链");
          count += options.chain_length - count % options.chain_length;
        }
        const auto stats = bench->run(s, count, options.max_cycles, options.warmup, options.measure,
                                      options.mixed, options.chain_length, options.overwrite,
                                      options.mixed_seed, options.chain_interleave, options);
        if (bench->config.hierarchical() &&
            (stats.frame_requests != stats.frame_acks ||
             stats.frame_requests != stats.frame_releases ||
             stats.short_requests != stats.short_grants ||
             stats.short_grants != stats.short_releases || stats.short_live ||
             stats.short_releases + stats.frame_releases != stats.roots_accepted))
          throw std::runtime_error("帧或轻量预留数量不守恒");
        if (bench->config.tmem.tag_ack &&
            (stats.bounded.tag_grants != stats.d_writes ||
             stats.bounded.tag_grants != stats.bounded.tag_acks || stats.bounded.live_tags))
          throw std::runtime_error("写回标签未守恒");
        if (stats.hierarchy_pending || stats.tmem_allocated_bytes)
          throw std::runtime_error("分层后端未排空");
        csv(bench->config, s, stats, options, *bench);
        if (timings)
          for (const auto& t : stats.timings) {
            timings << bench->config.dp.dp_width << ',' << t.shape.m << ',' << t.shape.n << ','
                    << t.shape.k << ',' << t.tag << ',' << t.accepted << ',' << t.first_issue << ','
                    << t.compute_done << ',' << t.retired;
            if (bench->config.front_profile) {
              const auto& f = stats.front.at(t.sequence);
              timings << ',' << t.sequence << ',' << f.seen << ',' << f.budget << ',' << f.admitted
                      << ',' << f.dispatch << ',' << f.collected << ',' << f.roots << ','
                      << f.last_dispatch << ',' << f.pending_wait << ',' << f.credit_wait << ','
                      << f.lock_wait << ',' << f.panel_wait << ',' << f.channel_wait;
            }
            timings << '\n';
          }
      }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "错误：" << e.what() << '\n';
    return 1;
  }
}
