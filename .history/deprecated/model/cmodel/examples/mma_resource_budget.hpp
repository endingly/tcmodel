#pragma once
#include <algorithm>
#include <bit>
#include <numeric>
#include <string>
#include <tcmodel/cmodel/mma_config.hpp>

namespace tcmodel {
// 逻辑字段预算。代次在所有使用者确认后复用，模拟器长序号、时间戳和快照不映射成硬件。
template <class Emit>
void report_mma_resources(const MmaPipelineConfig& c, std::size_t broadcast_bytes, Emit emit) {
  if (!c.hierarchical() || !c.use_tmem)
    return;
  auto bits = [](std::size_t count) {
    return count > 1 ? std::bit_width(count - 1) : 0U;
  };
  auto fifo_bits = [&](std::size_t n) {
    return 2 * bits(n) + bits(n + 1);
  };
  const auto& h  = c.hierarchy;
  const auto  nb = h.root_banks(), depth = c.queues.reductions / nb;
  const auto  lanes = 4 * c.final_ports(), tags = c.tmem.tag_ack ? h.write_tags : c.writeback_queue;
  const auto  short_count =
      c.frame_admission == FrameAdmissionPolicy::direct_short_k ? c.short_entries : 0;
  const auto ctx    = bits(c.contexts) + 1;  // 上下文索引与代次
  const auto result = ctx + 7;               // 输出编号最多 128 项
  const auto handle = bits(h.frames) + 1;
  const auto work   = result + 4 + bits(std::max(h.frames, short_count)) + 1 + 4 +
                    2;  // 树节点、局部句柄、owner、类型
  const auto deferred  = c.deferred();
  const auto engines   = c.engine_count();
  const bool fixed     = c.dp.fixed_k16();
  const bool history   = deferred && !fixed;
  const auto cpa_bits  = fixed ? c.dp.k16_bits : 87U;
  const auto fp        = c.dp.partial_bytes();
  const auto joins     = engines * c.engine_queue * 2 * c.dp.dp_width * 2;
  const auto input     = engines * 2 * c.dp.dp_width * 2;
  const auto responses = 2 * c.memory_link_depth() * 4;  // A/B 读响应，C/D 已在输出预算中
  const auto local     = engines * c.local_slots() * c.local_word_bytes();
  emit("dp_join_bytes", joins);
  emit("dp_input_bytes", input);
  emit("ab_response_bytes", responses);

  // DP 和跨组运算寄存器按真实字段宽度计。另列全部部分和逐项字节对齐的上界。
  const auto width         = c.dp.reduction.partial_bits();
  const auto padding       = 8 * fp - width;
  const auto outputs       = c.dp.topology == DpTopology::binary ? c.dp.adder_latency : 1U;
  const auto packed_local  = engines * c.local_slots() * c.local_word_bits();
  const auto packed_output = c.output_buffer_bits(true);
  const auto packed_adder  = c.adders * c.adder_latency * width;
  // 反馈首拍保留输入与读快照两对行，余下每拍保留一对。最终化按实际切分
  // 计费，CPA 后含四位分类，规格化单独寄存时另含 guard 和 sticky。
  const auto pairs      = history ? 16 * (h.feedback_latency + 1) : 0;
  const auto feedback   = pairs * c.local_word_bits();
  const auto finalizers = deferred ? 4 * c.cpa_ports() : 0;
  const auto stages     = c.finalizer_bits();
  const auto finalizer  = finalizers * std::accumulate(stages.begin(), stages.end(), std::size_t{});
  const auto forwarding = c.forward_d() ? 128U * 32U : 0U;
  const auto packed_common =
      8 * (c.operand_data_bytes() + broadcast_bytes + joins + input + responses) +
      engines * (c.dp.data_bits() + c.dp.input_copy_bits());
  const auto packed_data =
      packed_common + packed_local + packed_output + packed_adder + feedback + finalizer;
  const auto dp_padding  = deferred ? 8 * c.local_word_bytes() - c.local_word_bits() : padding;
  const auto padded_data = packed_common +
                           8 * (local + c.output_buffer_bytes() + fp * c.adders * c.adder_latency +
                                pairs * c.local_word_bytes()) +
                           finalizer + finalizers * padding + engines * outputs * dp_padding;
  emit("feedback_register_bits", feedback);
  emit("finalizer_register_bits", finalizer);
  emit("final_cpa_bits", deferred ? cpa_bits : 0);
  emit("final_cpa_lanes", finalizers);
  emit("feedback_compressors", history ? 16 * 2 : 0);
  emit("normalizers", deferred ? finalizers : c.engine_count());
  emit("packed_local_bits", packed_local);
  emit("packed_output_bits", packed_output);
  emit("packed_adder_register_bits", packed_adder);
  emit("packed_private_data_bits", packed_data);
  emit("padded_private_data_bits", padded_data);
  emit("private_data_bytes", (padded_data + 7) / 8);

  emit("root_select_candidates", h.banked_roots() ? nb / 4 : depth);
  emit("root_ready_encoder_inputs", depth);
  const auto bank_ports = deferred ? 1 : lanes / nb;
  emit("root_reads_per_bank", bank_ports);
  emit("root_writes_per_bank", bank_ports);
  emit("root_c_returns_per_bank", std::min(c.cd_reads(), h.banked_roots() ? c.root_c_writes
                                                         : nb == 1        ? c.cd_reads()
                                                                          : 16 / nb));
  emit("root_select_registers", 1);
  emit("pair_stores", deferred ? 0 : 48);
  emit("pair_shared_port", h.pair_ports == BankPortMode::shared ? 1 : 0);
  emit("d_channels", lanes);
  emit("d_fifo_depth", c.tmem.tag_ack ? c.writeback_queue / lanes : 0);
  emit("d_tag_depth", c.tmem.tag_ack ? tags / lanes : 0);
  emit("d_write_word_limit", c.cd_writes());
  emit("tmem_bank_depth", TmemGeometry::bytes / 4 / 4 / c.tmem.banks);
  emit("tmem_client_payload_bound_bytes", 2 * c.tmem.pending * 4);
  emit("ab_client_payload_bound_bytes", 2 * c.shared.pending * 4);
  std::size_t control = 0;
  auto        charge  = [&](const std::string& name, std::size_t count) {
    emit(name + "_bits", count);
    control += count;
  };
  // 固定帧用帧号直接寻址。分离模式逐级保存索引、有效位与空闲位图。
  std::size_t pointers = 0, free = 0, pipe = 0;
  for (std::size_t l = 0; l < (deferred ? 1U : 3U); ++l) {
    if (h.pooled()) {
      pointers += bits(h.cells(l));
      free += h.cells(l);
    }
    pipe += h.fifo[l] * (1 + work) + fifo_bits(h.fifo[l]);
  }
  // 两种后端共用 active、代次、输出标识、授权数和已消费前缀。
  // 延迟 CPA 只需一份历史行有效位和写回在途位。
  // 显式状态池额外保留槽号、槽号有效位及每 DP 一份分配位图。反馈流水同时传帧号与槽号。
  if (deferred && h.state_slots) {
    pointers = bits(h.state_slots) + 1;
    free     = h.state_slots;
  }
  const auto frame =
      fixed ? 1 + 1 + result + 1 : 1 + 1 + result + 4 + 4 + (deferred ? 2 : 3 + 2 + 3) + pointers;
  emit("frame_descriptor_bits", frame);
  charge("frame_control", engines * (h.frames * frame + free + bits(h.frames + 1)));
  charge("short_control", engines * short_count * (result + 2));
  charge("pair_fifo_control", history ? 0 : engines * pipe);
  charge("feedback_control",
         history ? 16 * (pipe + h.feedback_latency * (1 + work + bits(h.state_slots))) : 0);
  charge("finalizer_control", finalizers * c.finalizer_stages * (1 + work));
  const auto order = c.l0_order_depth();
  charge("l0_extra_control",
         8 * bits(h.l0_burst) + 16 * (h.l0_tail_fifo * (work + 1) + fifo_bits(h.l0_tail_fifo) +
                                      order + fifo_bits(order)));
  // 末项保留原任务描述，并用槽号代替数据。偏好仲裁需要记录已达上限的状态。
  charge("l0_policy_control",
         (h.l0_tail_share ? 16 * h.l0_tail_fifo * bits(h.cells(0)) : 0) +
             (h.l0_priority ? 8 * (bits(h.l0_burst + 1) - bits(h.l0_burst)) : 0));
  charge("l0_output_control", c.level_adders(0) * (h.l0_output_extra * (work + 4) +
                                                   fifo_bits(c.engine_queue + h.l0_output_extra) -
                                                   fifo_bits(c.engine_queue)));
  charge("root_control",
         c.queues.reductions * (result + 4 + 4) + nb * (2 * bits(depth) + fifo_bits(depth)));
  const auto dptr = fifo_bits(c.tmem.tag_ack ? c.writeback_queue / lanes : c.writeback_queue);
  charge("write_control", tags * (result + 2) +
                              c.writeback_queue * (1 + bits(c.writeback_latency + 1) +
                                                   (c.tmem.tag_ack ? result : 0)) +
                              (c.tmem.tag_ack ? lanes : 1) * dptr);
  const auto addr  = bits(c.shared.capacity / 4);
  const auto panel = bits(c.operand_panel_count()) + 1;
  const auto batch = ctx + panel + 4 + 3 + 3 + 3 + 3 + engines * handle;
  // 指令数、行列与 K、地址、已完成位图、链状态。外部用户 tag 另计。
  charge("context_control", c.contexts * (1 + 4 + 3 + 6 + 2 * addr + 4 + 128 + 8 + 4 + 4 + 4 + 2) +
                                16 * (4 + 4 + 1 + 1) + 64 * c.contexts);
  charge("group_order_control",
         c.group_order ? c.contexts * bits(c.contexts) + bits(c.contexts + 1) : 0);
  // 每上下文按最大子块组保留确认计数、申请进度和所有帧句柄。
  const auto tiles = fixed ? (c.operand_group_rows ? (c.operand_group_rows / c.rows) *
                                                         (c.operand_group_columns / c.columns)
                                                   : 16U)
                           : 8U;
  const auto ack   = fixed ? 2 * bits(tiles + 1) + bits(tiles * engines + 1) + 2 : 0;
  charge("scheduler_control",
         c.contexts * (tiles * engines * handle + tiles * bits(engines + 1) + ack + 4 + 3 + 3 + 3 +
                       panel + 3) +
             (c.queues.commands + c.queues.completions + 32) * ctx +
             (c.queues.operands + 4) * batch +
             engines * 2 * (2 * (result + handle) + bits(h.frames + 1) + 2 * work));
  const auto data_elements = c.operand_data_bytes() / 2;
  charge("operand_control",
         data_elements + c.operand_panel_count() * (batch + 6 * bits(data_elements + 1)) +
             c.queues.operands * (batch + (c.rows + c.columns) * bits(c.dp.dp_width + 1)) +
             2 * (c.shared.pending + c.memory_link_depth()) * (panel + bits(data_elements) + 1));
  const auto flits = broadcast_bytes / (2 * c.broadcast_width);
  // 顺序广播保留 lanes-1、偏移、片长、目标掩码和有效位。预告及预留项仍按原宽度计。
  const auto descriptor = c.ordered_broadcast ? bits(c.dp.dp_width) : batch;
  emit("broadcast_metadata_bits_per_flit", 1 + descriptor + 4 + 4 + 4);
  charge("broadcast_control", flits * (1 + descriptor + 4 + 4 + 4));
  charge("dp_control", engines * (c.reservation_window * (work + 2) +
                                  c.engine_queue * (descriptor + 2 * c.dp.dp_width + work + 2) +
                                  c.dp.latency() * (work + 9) + 2 * fifo_bits(c.engine_queue)));
  charge("adder_control", (c.adders * (1 + c.adder_latency + c.engine_queue) +
                           (c.adders - 4) * (h.pair_latency - 1)) *
                                  (work + 4) +
                              c.adders * fifo_bits(c.engine_queue));
  const auto ct = bits(c.queues.reductions) + 1, dt = bits(tags) + 1;
  const auto link = c.memory_link_depth();
  charge("cd_link_control", link * (4 + 2 * (ct + dt) + 2 * 16 + (c.tmem.tag_ack ? 0 : 16)) +
                                c.completion_depth() * (result + 1) + 4 * fifo_bits(link) +
                                fifo_bits(c.completion_depth()));
  // 从原 C 响应 FIFO 切出寄存级。窗口压紧后只需记录项数，bank 各自记录 0～2。
  if (const auto slots = c.c_return_slots()) {
    const auto stage = c.c_return == CReturnPolicy::banked   ? nb * bits(slots / nb + 1)
                       : c.c_return == CReturnPolicy::window ? bits(slots + 1)
                                                             : fifo_bits(slots);
    charge("c_return_control", stage + fifo_bits(link - slots) - fifo_bits(link));
  }
  charge("ab_link_control",
         2 * link * (2 + addr + 2 * (panel + bits(data_elements))) + 4 * fifo_bits(link));
  // 打包到根表时各集群独立轮询最终化端口。
  charge("arbiter_control",
         (deferred && !c.fixed_cpa ? 4 * bits(c.cpa_ports()) : 0) + (c.adders == 24 ? 8 : 0) +
             4 * (bits(deferred ? 4 : 11) + bits(depth) + 2) + 2 * bits(lanes) + bits(nb) + 8 + 8);
  if (fixed) {
    emit("d_forward_data_bits", forwarding);
    // 每项有效位和 4 位分配索引。前驱槽号在退休时解除绑定。
    charge("d_forward_control", c.forward_d() ? 128 * 5 : 0);
    charge("tile_chain_control", c.tile_chain() ? c.contexts * (16 + 16 + bits(c.contexts) + 2) +
                                                      16 * (bits(c.contexts) + 1)
                                                : 0);
  }
  emit("estimated_private_control_bits", control);
  // 单客户端共享存储内部候选和流水上界单列，不算入流水线专用容量。
  emit("tmem_client_control_bound_bits",
       c.tmem.pending * (2 * (16 + 4 + 2) + ct + dt + bits(c.tmem.read_latency + 1) +
                         bits(c.tmem.write_latency + 1) + 2 * bits(c.tmem.pending)));
  emit("ab_client_control_bound_bits",
       2 * c.shared.pending *
           (addr + panel + bits(data_elements) + bits(c.shared.pending) +
            bits(c.shared.read_latency + 1) + 2));
}
}
