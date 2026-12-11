#include <tcmodel/cmodel/mma_pipeline.hpp>

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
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
  MmaPipelineConfig                                config;
  Shape                                            shape{};
  std::size_t                                      requests{16}, max_cycles{1000000};
  bool                                             hardware{}, shapes{}, internals{};
  std::string                                      waveform, timings;
  std::vector<std::pair<std::string, std::size_t>> overrides;
};

/** @brief 为比较配置应用相同资源或时延约束。 */
void apply(MmaPipelineConfig& c, const std::string& key, std::size_t value) {
  if (key == "--operand-reuse") {
    if (value > 1)
      throw std::invalid_argument("复用开关必须为 0 或 1");
    c.operand_reuse = value != 0;
  } else if (key == "--layout-code")
    c.operand_layout = value ? OperandLayout::xor32 : OperandLayout::row_major;
  else if (key == "--rows")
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

/** @brief 每个比较配置在仿真开始前构造，未运行的配置不产生时钟沿。 */
struct Bench : sc_core::sc_module {
  MmaPipelineConfig        config;
  sc_core::sc_signal<bool> clk{"clk"}, reset{"reset"}, iv{"iv"}, ir{"ir"}, ov{"ov"}, ready{"ready"};
  sc_core::sc_signal<MmaRequest>  input{"input"};
  sc_core::sc_signal<MmaResponse> output{"output"};
  MmaPipeline                     model;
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
  MmaStatistics run(Shape shape, std::size_t count, std::size_t limit) {
    reset.write(true);
    iv.write(false);
    ready.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
    edge();
    reset.write(false);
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
    const auto expected =
        evaluate_mma(request.a, request.b, request.c, {shape, config.dp.dp_width, std::nullopt})
            .structural;
    std::size_t       sent = 0, received = 0;
    std::vector<bool> done(count);
    for (std::size_t cycle = 0; cycle < limit && received < count; ++cycle) {
      request.tag = sent;
      input.write(request);
      iv.write(sent < count);
      sc_core::sc_start(1, sc_core::SC_NS);
      if (ov.read() && ready.read()) {
        const auto& response = output.read();
        if (response.tag >= sent || done[response.tag] || response.d != expected)
          throw std::runtime_error("研究示例数值或请求对应错误");
        done[response.tag] = true;
        ++received;
      }
      if (iv.read() && ir.read())
        ++sent;
      edge();
    }
    if (received != count) {
      const auto s = model.statistics();
      throw std::runtime_error("研究示例超出 --max-cycles：接收=" + std::to_string(s.accepted) +
                               "，返回=" + std::to_string(s.retired) +
                               "，DP任务=" + std::to_string(s.dp_tasks) +
                               "，回环令牌=" + std::to_string(s.credits_in_use));
    }
    iv.write(false);
    return model.statistics();
  }
};

/** @brief 输出一个配置的参数、吞吐、复用、占用和停顿计数。
 *  @note 批次速率使用包含首尾采样拍的窗口；逐请求延迟使用握手拍号之差。
 *  @note 逐请求 CSV 可用于另行选取预热后的观测窗口，批次均值不作为理想峰值。
 */
void csv(const MmaPipelineConfig& c, Shape shape, const MmaStatistics& s) {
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
  cell("model_version", "dp-local-v8");
  cell("operand_layout", c.operand_layout == OperandLayout::xor32 ? "xor32" : "row-major");
  cell("operand_reuse_enabled", c.operand_reuse ? 1 : 0);
  cell("memory_profile", c.reference_memory() ? "shared32-v1" : "custom");
  cell("architecture_profile", c.reference_architecture() ? "tc128-dplocal-v5" : "custom");
  cell("dp_width", c.dp.dp_width);
  cell("rows", c.rows);
  cell("columns", c.columns);
  cell("dp_engines", c.engine_count());
  cell("multipliers", c.multiplier_count());
  cell("dp_tree_adders", c.engine_count() * (c.dp.dp_width - 1));
  cell("contexts", c.contexts);
  cell("adders", c.adders);
  cell("mul_latency", c.dp.multiplier_latency);
  cell("dp_add_latency", c.dp.adder_latency);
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
  cell("credit_return_width", c.reduction.return_width);
  cell("local_control_latency", c.local.control_latency);
  cell("command_queue", c.queues.commands);
  cell("operand_buffers", c.queues.operands);
  cell("reduction_queue", c.queues.reductions);
  cell("completion_queue", c.queues.completions);
  cell("reduction_credits", c.reduction_credits);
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
  cell("local_capacity_bytes", 4 * c.local_slots() * c.engine_count());
  cell("local_read_ports_per_dp", 2);
  cell("local_write_ports_per_dp", 2);
  cell("local_read_latency", c.local.read_latency);
  cell("local_write_latency", c.local.write_latency);
  cell("local_pending", c.local.pending);
  auto nodes = [&](auto&& self, std::size_t leaves) -> std::size_t {
    std::size_t count = 1;
    if (leaves > 1) {
      const auto parts = std::min(leaves, c.broadcast_fanout);
      for (std::size_t i = 0; i < parts; ++i)
        count += self(self, leaves / parts + (i < leaves % parts ? 1 : 0));
    }
    return count;
  };
  cell("broadcast_node_data_bytes",
       2 * c.broadcast_width * c.link_depth *
           (c.rows * nodes(nodes, c.columns) + c.columns * nodes(nodes, c.rows)));
  cell("broadcast_channel_data_bytes",
       4 * c.broadcast_width * (c.rows + c.columns + 2 * c.engine_count()));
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
  cell("local_cell_metadata_entries", c.local_slots() * c.engine_count());
  cell("local_frame_metadata_entries", c.local_slots() * c.engine_count());
  cell("local_node_slot_entries",
       c.local_slots() * c.engine_count() * (2 * (64 / c.dp.dp_width) - 1));
  cell("dependency_metadata_entries",
       c.local_slots() * c.engine_count() * (2 * (64 / c.dp.dp_width) - 1));
  cell("local_read_snapshot_bytes", 8 * c.local.pending * c.engine_count());
  cell("local_write_candidate_bytes", 8 * c.local.pending * c.engine_count());
  cell("local_port_channel_data_bytes", 48 * c.engine_count());
  cell("local_commit_channel_data_bytes", 16 * c.engine_count());
  cell("local_task_channel_data_bytes", 16 * c.engine_count());
  cell("local_control_pending_entries", c.local.pending * c.engine_count());
  cell("compute_result_channel_data_bytes", 8 * (c.engine_count() + c.adders));
  cell("writeback_data_capacity_bytes", 4 * c.writeback_queue);
  cell("reduction_task_data_capacity_bytes", 16 * c.queues.reductions);

  cell("dp_data_register_bytes",
       4 * c.engine_count() *
           (c.dp.dp_width * c.dp.multiplier_latency + (c.dp.dp_width - 1) * c.dp.adder_latency));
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
  cell("k", shape.k);
  cell("requests", s.retired);
  cell("batch_cycles", last - first + 1);
  cell("mean_latency", latency / static_cast<double>(s.retired));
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
  cell("local_read_bytes", 4 * s.partial_reads);
  cell("local_write_bytes", 4 * s.partial_writes);
  cell("peak_shared_bytes", s.peak_storage.shared);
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
            << "mma_study --dp 4|8|16 --m M --n N --k K --requests 数量\n"
            << "  --sweep-hardware --sweep-shapes --timings 文件 --vcd 前缀 --trace-compute\n"
            << "  基线：shared 为 64 KiB、32 bank、1RW；每 DP 为 4W 个 FP32 槽、2R2W，标准阵列合计 "
               "2 KiB 数据。\n"
            << "  --operand-layout row-major|xor32 --operand-reuse 0|1\n"
            << "  --shared-capacity 字节 --shared-banks 数量 --shared-read-words 数量 "
               "--shared-write-words 数量\n"
            << "  --reservation-window 控制记录数 --local-control-latency 拍数 "
               "--credit-return-width 数量\n"
            << "  --local-reduction-slots 槽数 --local-read-latency 拍数 --local-write-latency "
               "拍数 --local-pending 项数\n"
            << "  --shared-separate 0|1 --read-latency 拍数 --write-latency 拍数\n"
            << "  --rows 数量 --columns 数量 --contexts 数量 --adders 数量 --mul-latency 拍数 "
               "--dp-add-latency 拍数\n"
            << "  --mul-ii 拍数 --dp-add-ii 拍数 --add-ii 拍数 --broadcast-width FP16元素数 "
               "--reduction-credits 数量\n";
        return 0;
      }
      if (key == "--operand-layout") {
        if (++i == argc)
          throw std::invalid_argument("缺少操作数布局参数");
        const std::string layout = argv[i];
        if (layout != "row-major" && layout != "xor32")
          throw std::invalid_argument("操作数布局模式无效");
        options.overrides.emplace_back("--layout-code", layout == "xor32" ? 1 : 0);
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
      if (key == "--vcd") {
        options.waveform = argv[i];
        continue;
      }
      if (key == "--timings") {
        options.timings = argv[i];
        continue;
      }
      const auto value = number(argv[i]);
      if (key == "--dp")
        options.config = MmaPipelineConfig::profile(value);
      else if (key == "--m")
        options.shape.m = value;
      else if (key == "--n")
        options.shape.n = value;
      else if (key == "--k")
        options.shape.k = value;
      else if (key == "--requests")
        options.requests = value;
      else if (key == "--max-cycles")
        options.max_cycles = value;
      else {
        apply(options.config, key, value);
        options.overrides.push_back({key, value});
      }
    }
    if (!options.requests || !options.max_cycles)
      throw std::invalid_argument("请求数量和时钟预算必须为正数");
    const auto shape = options.shape;
    if (!shape.m || shape.m > 16 || !shape.n || shape.n > 8 || !shape.k || shape.k > 64)
      throw std::invalid_argument("Shape 超出支持范围");
    std::vector<std::unique_ptr<Bench>> benches;
    for (const auto width : options.hardware
                                ? std::vector<std::size_t>{4, 8, 16}
                                : std::vector<std::size_t>{options.config.dp.dp_width}) {
      auto config = MmaPipelineConfig::profile(width);
      for (const auto& [key, value] : options.overrides)
        apply(config, key, value);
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
      timings << "dp_width,m,n,k,tag,accepted,first_issue,compute_done,retired\n";
    }
    const auto shapes =
        options.shapes
            ? std::vector<Shape>{{1, 1, 1},   {4, 4, 4},   {8, 8, 8},   {16, 8, 4}, {16, 8, 8},
                                 {16, 8, 16}, {16, 8, 32}, {16, 8, 64}, {3, 5, 7},  {7, 3, 17}}
            : std::vector<Shape>{shape};
    for (auto& bench : benches)
      for (const auto s : shapes) {
        const auto stats = bench->run(s, options.requests, options.max_cycles);
        csv(bench->config, s, stats);
        if (timings)
          for (const auto& t : stats.timings)
            timings << bench->config.dp.dp_width << ',' << s.m << ',' << s.n << ',' << s.k << ','
                    << t.tag << ',' << t.accepted << ',' << t.first_issue << ',' << t.compute_done
                    << ',' << t.retired << '\n';
      }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "错误：" << e.what() << '\n';
    return 1;
  }
}
