#pragma once

#include <systemc>
#include <tcmodel/fmodel/fmodel.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>

/** @file dp_pipeline.hpp
 *  @brief 单个 FP16 DP 的 SystemC 弹性流水线接口。
 *  @note 每项请求输出 FP32 部分和，不执行跨组归约或加入 C。
 */
namespace tcmodel {

/** @brief 一个 DP 请求；仅前 active_lanes 对操作数有效，其余位置完全忽略。 */
struct DpInput {
  std::array<Fp16Bits, 16> a{};              ///< 第一组 FP16 原始位编码。
  std::array<Fp16Bits, 16> b{};              ///< 第二组 FP16 原始位编码。
  unsigned                 active_lanes{1};  ///< 有效项数量，范围为 1～实例宽度。
  std::uint64_t            tag{};            ///< 请求标记，随数据原样传递。

  /** @brief 比较请求全部字段，供 SystemC 信号判断数据变化。 */
  bool operator==(const DpInput&) const = default;
};

/** @brief 一个 DP 请求的树归约部分和及对应标记。 */
struct DpOutput {
  Fp32Bits      partial{};  ///< 逐节点 RNE 舍入后的 FP32 部分和。
  std::uint64_t tag{};      ///< 原请求的标记，保持接收顺序。

  /** @brief 比较响应全部字段，供 SystemC 信号判断数据变化。 */
  bool operator==(const DpOutput&) const = default;
};

/** @brief 输出请求摘要，供 SystemC 的诊断接口使用。
 *  @param stream 输出流。
 *  @param value 请求数据。
 *  @return 原输出流。
 */
std::ostream& operator<<(std::ostream& stream, const DpInput& value);
/** @brief 输出响应摘要，供 SystemC 的诊断接口使用。
 *  @param stream 输出流。
 *  @param value 响应数据。
 *  @return 原输出流。
 */
std::ostream& operator<<(std::ostream& stream, const DpOutput& value);
/** @brief 为请求数据注册逐字段波形。
 *  @param file 已创建的波形文件。
 *  @param value 生命周期覆盖整个仿真的请求数据。
 *  @param name 波形名称前缀。
 */
void sc_trace(sc_core::sc_trace_file* file, const DpInput& value, const std::string& name);
/** @brief 为响应数据注册逐字段波形。
 *  @param file 已创建的波形文件。
 *  @param value 生命周期覆盖整个仿真的响应数据。
 *  @param name 波形名称前缀。
 */
void sc_trace(sc_core::sc_trace_file* file, const DpOutput& value, const std::string& name);

/** @brief 实例创建时固定的宽度与算术单元延迟，各单元支持独立启动间隔。 */
struct DpPipelineConfig {
  std::size_t dp_width{4};            ///< 物理 DP 宽度，只允许 4、8、16。
  std::size_t multiplier_latency{1};  ///< 乘法单元的寄存级数量，至少为 1。
  std::size_t adder_latency{1};       ///< 每层加法单元的寄存级数量，至少为 1。

  std::size_t multiplier_ii{1};  ///< 乘法单元两次接收之间的最小拍数。
  std::size_t adder_ii{1};       ///< 各层加法单元两次接收之间的最小拍数。

  /** @brief 返回无停顿时从输入握手到输出握手的拍数。
   *  @return 1＋乘法延迟＋log₂W×加法延迟。
   *  @throws std::invalid_argument 宽度、延迟或总拍数不合法。
   *  @note 默认 DP4／DP8／DP16 的延迟分别为 4／5／6 拍。
   */
  [[nodiscard]] std::size_t latency() const;
};

/** @brief 时钟上升沿驱动的 DP 弹性流水线。
 *  @note 握手在上升沿以 valid && ready 采样。启动间隔为 1 且无停顿时每拍可接收一项请求。
 *  @note reset 为同步高有效复位；复位期间屏蔽握手，上升沿清空全部在途请求。
 *  @note 输出阻塞时数据及标记保持稳定，反压逐级传递，空闲级仍可填充。
 */
class DpPipeline : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>      clk{"clk"};              ///< 驱动状态更新的时钟。
  sc_core::sc_in<bool>      reset{"reset"};          ///< 同步高有效复位。
  sc_core::sc_in<bool>      in_valid{"in_valid"};    ///< 输入数据有效。
  sc_core::sc_out<bool>     in_ready{"in_ready"};    ///< 当前可接收输入。
  sc_core::sc_in<DpInput>   input{"input"};          ///< 请求数据；输入阻塞时发送方须保持稳定。
  sc_core::sc_out<bool>     out_valid{"out_valid"};  ///< 输出数据有效。
  sc_core::sc_in<bool>      out_ready{"out_ready"};  ///< 接收方可接收输出。
  sc_core::sc_out<DpOutput> output{"output"};        ///< 部分和及原请求标记。

  /** @brief 创建并注册流水线进程，仿真开始后配置不可修改。
   *  @param name SystemC 模块名称。
   *  @param config DP 宽度及算术延迟。
   *  @throws std::invalid_argument 配置不合法。
   *  @note 请求 active_lanes 越界时，在输入握手处报告 SystemC 错误。
   */
  explicit DpPipeline(sc_core::sc_module_name name, DpPipelineConfig config = {});
  /** @brief 释放内部寄存器及进程关联的状态。 */
  ~DpPipeline() override;

  /** @brief 返回该实例无停顿时的握手延迟。 */
  [[nodiscard]] std::size_t latency() const noexcept;
  /** @brief 在端口绑定完成后、仿真开始前注册接口及全部级间状态波形。
   *  @param file 已创建且在仿真期间保持有效的波形文件。
   *  @param prefix 波形名称前缀；空字符串使用模块的层次名称。
   *  @throws std::invalid_argument 波形文件为空。
   */
  void trace(sc_core::sc_trace_file* file, const std::string& prefix = {}) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;  ///< 当前实例独占的固定大小寄存器及级描述。

  /** @brief 在时钟上升沿根据旧状态同时更新各级寄存器。 */
  void tick();
  /** @brief 根据级间有效位和输出就绪信号组合计算握手及输出数据。 */
  void update_interfaces();
};

}
