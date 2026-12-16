#pragma once
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
/** @file mma_pipeline.hpp @brief 公开子模块组合成的 FP16 MMA 周期模型。 */
namespace tcmodel {
class TensorMemory;
struct TmemControlIf;
/** @brief 完整 FP16 MMA 计算路径，输入局部驻留矩阵快照，tcgen05 按接收顺序返回，其余配置按完成顺序返回。
 *  @note 所有资源在构造时固定；支持混合 Shape 的多请求在途。
 *  @note reset 为同步高有效复位，复位期间屏蔽握手并丢弃所有在途任务。
 */
class MmaPipeline : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>         clk{"clk"};              ///< 上升沿时钟。
  sc_core::sc_in<bool>         reset{"reset"};          ///< 同步高有效复位。
  sc_core::sc_in<bool>         in_valid{"in_valid"};    ///< 命令有效。
  sc_core::sc_out<bool>        in_ready{"in_ready"};    ///< 当前命令可分配资源。
  sc_core::sc_in<MmaRequest>   input{"input"};          ///< 阻塞时发送方保持稳定的命令。
  sc_core::sc_out<bool>        out_valid{"out_valid"};  ///< 完成响应有效。
  sc_core::sc_in<bool>         out_ready{"out_ready"};  ///< 接收方允许返回。
  sc_core::sc_out<MmaResponse> output{"output"};        ///< 阻塞时保持稳定的响应。

  /** @brief 创建计算子系统；非法请求在时钟沿报告 SystemC 错误。 */
  explicit MmaPipeline(sc_core::sc_module_name name, MmaPipelineConfig config = {});
  /** @brief 释放子模块及其状态。 */
  ~MmaPipeline() override;
  /// 仿真平台可在时钟沿之间分配独立列，使用分区端口 1 注入竞争事务。
  TensorMemory& tensor_memory();
  /** @brief 在仿真暂停时取得累计统计快照。 */
  [[nodiscard]] MmaStatistics statistics() const;
  /** @brief 注册模块控制、占用和数据读写事件；默认不追踪每个 DP 的内部级。
   *  @param file 在仿真期间有效的波形文件。
   *  @param compute_internals 是否额外记录所有 DP 及共享加法器内部状态。
   */
  void trace(sc_core::sc_trace_file* file, bool compute_internals = false) const;

 private:
  friend class DualMmaPipeline;
  MmaPipeline(sc_core::sc_module_name, MmaPipelineConfig, TensorMemory*, TmemControlIf*,
              std::size_t);
  struct Impl;
  std::unique_ptr<Impl> impl_;  ///< 子系统独占的模块、时钟化状态和观察数据。
};

}
