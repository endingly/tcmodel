#pragma once
#include <tcmodel/cmodel/mma_types.hpp>
#include <tcmodel/cmodel/operand_layout.hpp>
/** @file mma_config.hpp @brief 各公开子模块的固定硬件配置。 */
namespace tcmodel {
/** @brief bank 内端口是读写分离还是共享。 */
enum class BankPortMode { separate, shared };
/** @brief 地址以字节计，按 (address / 4) % banks 映射到 bank。 */
struct BankConfig {
  std::size_t  banks{32}, read_ports{1}, write_ports{1};
  BankPortMode mode{BankPortMode::shared};
  void validate() const;  ///< 检查 bank 和端口数。
};
/** @brief 一个独立 bank 存储模块的资源和响应预留。 */
struct BankedMemoryConfig {
  std::size_t capacity{65536};
  BankConfig  bank{};
  std::size_t read_bandwidth{32}, write_bandwidth{32};
  std::size_t read_latency{1}, write_latency{1};  ///< 从 bank 授权到读响应或写入提交的拍数。
  std::size_t pending{128};                       ///< 每个方向的候选请求与在途响应共享的预留项数。
  std::size_t clients{1};  ///< 各客户端独立端口；pending 是每客户端每方向的预留数。
  void validate() const;   ///< 检查四字节容量和非零资源。
};
/** @brief 单棵寄存广播树；一拍每条链路最多转发一个片段。 */
struct BroadcastConfig {
  std::size_t leaves{1}, fanout{2}, width{4}, latency{1}, depth{2};
  void validate() const;  ///< 宽度为 FP16 元素数，范围 1～16。
};
/** @brief 有限依赖唤醒和选择资源。 */
struct ReductionConfig {
  std::size_t return_width{32};  ///< 全局每拍最多接收的令牌归还数。
};
/** @brief 每 DP 独占的 2R2W 数据槽，零槽数表示自动配置为 4W，标准阵列合计 2 KiB 数据。 */
struct LocalReductionConfig {
  std::size_t slots_per_dp{}, read_latency{1}, write_latency{1}, pending{8};
  std::size_t control_latency{1};  ///< 从节点提交到可发局部读请求的最小拍数。
};
/** @brief MMA 计算子系统资源；实例创建后不可改变。 */
struct MmaPipelineConfig {
  DpPipelineConfig   dp{};
  std::size_t        rows{4}, columns{8}, contexts{4}, adders{32};
  std::size_t        adder_latency{1}, adder_ii{1};
  std::size_t        broadcast_latency{1};  ///< 每跳寄存延迟，不再表示整个广播的固定延迟。
  std::size_t        broadcast_fanout{2}, broadcast_width{4}, link_depth{2};
  std::size_t        engine_queue{2};        ///< 各运算单元输入、输出的独立队列容量。
  std::size_t        writeback_queue{128};   ///< 至少两个槽，其中一个为归约保留。
  std::size_t        writeback_latency{1};   ///< 结果选择至写请求发出的寄存拍数。
  std::size_t        reservation_window{4};  ///< 每 DP 提前预留的控制记录数，不保存操作数。
  MmaQueueConfig     queues{};
  BankedMemoryConfig shared{65536, {}, 32, 32, 1, 1, 128, 4};  ///< A/B/C/D 共用 64 KiB 与 32 bank。
  LocalReductionConfig local{};  ///< 跨 K 批次局部归约存储，组内流水寄存器另计。
  ReductionConfig      reduction{};
  OperandLayout        operand_layout{OperandLayout::xor32};  ///< A/B 的物理字布局。
  bool                 operand_reuse{true};     ///< 在既有收集器数据预算内复用子块组操作数。
  std::size_t          reduction_credits{480};  ///< 基线固定为 480；自定义配置可用零选择自动预算。
  void validate() const;                        ///< 验证固定资源及计数溢出。
  [[nodiscard]] std::size_t operand_data_bytes() const;        ///< 操作数数据总预算，单位为字节。
  [[nodiscard]] std::size_t operand_panel_count() const;       ///< 复用模式下至多四个固定缓存区。
  [[nodiscard]] std::size_t operand_panel_bytes() const;       ///< 一个固定缓存区的数据容量。
  [[nodiscard]] Shape operand_group_shape(Shape shape) const;  ///< 固定输出子块组形状，边缘仅裁剪。
  [[nodiscard]] std::size_t credit_limit() const;  ///< 自动保留事件反馈余量，或采用显式令牌预算。
  [[nodiscard]] std::size_t local_slots() const;   ///< 每 DP 的有效数据槽数。
  [[nodiscard]] std::size_t engine_count() const;
  [[nodiscard]] std::size_t multiplier_count() const;
  [[nodiscard]] bool reference_architecture() const;  ///< 完整资源与流水参数是否符合命名基线。
  [[nodiscard]] bool reference_memory() const;        ///< 存储是否符合 shared32-v1 资源基线。
  [[nodiscard]] static MmaPipelineConfig profile(std::size_t width);
};
}
