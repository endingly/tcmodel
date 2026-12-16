#pragma once

#include <systemc>
#include <tcmodel/fmodel/fmodel.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

/** @file dp_pipeline.hpp
 *  @brief 单个 FP16 DP 的 SystemC 弹性流水线接口。
 *  @note 每项请求输出指定格式的部分和，不执行跨组归约或加入 C。
 */
namespace tcmodel {

/** @brief 数值契约独立于任务、延迟和流控。替换算法时同时校验部分和位宽及对应的 fmodel。 */
struct Fp16TreeArithmetic {
  using Partial = PartialBits;
  static constexpr unsigned partial_bits =
      32;  ///< 默认格式，运行时宽度由 reduction.partial_bits() 提供。
  static Partial product(Fp16Bits a, Fp16Bits b) { return multiply_fp16(a, b).bits; }
  static Partial add(Partial a, Partial b, unsigned guard = 0) { return add_partial(a, b, guard); }
};
using MmaArithmetic = Fp16TreeArithmetic;
/** @brief 一个 DP 请求；仅前 active_lanes 对操作数有效，其余位置完全忽略。 */
struct DpInput {
  std::array<Fp16Bits, 16> a{};              ///< 第一组 FP16 原始位编码。
  std::array<Fp16Bits, 16> b{};              ///< 第二组 FP16 原始位编码。
  unsigned                 active_lanes{1};  ///< 原生 DP16 须设为 16，通用树为 1～实例宽度。
  std::uint64_t            tag{};            ///< 请求标记，随数据原样传递。

  /** @brief 比较请求全部字段，供 SystemC 信号判断数据变化。 */
  bool operator==(const DpInput&) const = default;
};

/** @brief 87 位补码字。低 64 位和高 23 位分开存放。 */
struct WideWord {
  std::uint64_t low{};
  std::uint32_t high{};
  bool operator==(const WideWord&) const = default;
};
/** @brief 以 2⁻⁴⁸ 为单位的两行整数，carry 已左移一位。 */
struct CarrySavePair {
  WideWord sum{}, carry{};
  bool     nan{}, pos_inf{}, neg_inf{}, all_neg_zero{};
  bool operator==(const CarrySavePair&) const = default;
};
/** @brief 未舍入的部分和编码及舍入位。延迟 CPA 路径共 36+2 位。 */
struct WideNormalized {
  PartialBits unrounded{};
  bool        guard{}, sticky{};
  bool operator==(const WideNormalized&) const = default;
};
[[nodiscard]] CarrySavePair merge_csa87(const CarrySavePair& a, const CarrySavePair& b);
[[nodiscard]] WideWord cpa87(const CarrySavePair& pair);
[[nodiscard]] WideNormalized normalize_csa87(WideWord value, const CarrySavePair& flags);
[[nodiscard]] PartialBits pack_csa87(WideNormalized value);
[[nodiscard]] PartialBits round_csa87(WideWord value, const CarrySavePair& flags);

/** @brief 一个 DP 请求的树归约部分和及对应标记。 */
struct DpOutput {
  MmaArithmetic::Partial partial{};  ///< 配置规定的部分和编码。
  std::uint64_t          tag{};      ///< 原请求的标记，保持接收顺序。
  CarrySavePair          pair{};     ///< 仅在延迟进位路径有效，替代 partial。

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

/// 仅适用于精确定点 CSA。紧凑行将重复的高位收成单个符号扩展位。
enum class CsaLayout { full, compact, replicated, h31_l32, h15_l24 };

enum class DpTopology { binary, csa4, csa2, fixed_csa, raw_csa };

/** @brief 实例创建时固定的宽度与算术单元延迟，各单元支持独立启动间隔。 */
struct DpPipelineConfig {
  /// 独立 DpPipeline 默认调用 fp16_dp16()。显式空配置仍表示通用 DP4。
  /// 原生 FP16 DP16 v1。S0 包含 512 位输入和 64 位副本，S2 起计入四个分类位。
  static constexpr std::array<unsigned, 5> dp16_register_bits{576, 800, 908, 492, 172};
  [[nodiscard]] static DpPipelineConfig fp16_dp16();
  std::size_t dp_width{4};            ///< 物理 DP 宽度，只允许 4、8、16。
  std::size_t multiplier_latency{1};  ///< 乘法单元的寄存级数量，至少为 1。
  std::size_t adder_latency{1};       ///< 每层加法单元的寄存级数量，至少为 1。

  std::size_t multiplier_ii{1};  ///< 乘法单元两次接收之间的最小拍数。
  std::size_t adder_ii{1};       ///< 各层加法单元两次接收之间的最小拍数。

  ReductionPolicy reduction{};
  std::size_t     align_latency{1};  ///< 定点树的对齐拍数，shared 含指数选择与量化。
  DpTopology      topology{DpTopology::binary};
  std::size_t     csa_cycles{1};  ///< 集中负号修正的九行压缩使用一拍或两拍。
  CsaLayout       csa_layout{CsaLayout::full};
  // 非零时 dp_width=16 表示固定 K16 专用树，输出固定 K16 的两行补码。
  unsigned k16_bits{};
  bool     carry_first{};  ///< 原生 K16 的 x2_r13 行序与寄存预算。
  [[nodiscard]] unsigned input_copy_bits() const {
    return carry_first ? dp16_register_bits[0] - 512U : 0U;
  }
  bool native16{};  ///< 直接压缩 16 路乘积和一行补偿。
  [[nodiscard]] bool fixed_k16() const { return k16_bits != 0; }
  [[nodiscard]] std::size_t reference_width() const { return fixed_k16() ? 8 : dp_width; }
  /// 普通部分积 Dadda 双行，按列切分第二层跨路压缩。
  [[nodiscard]] bool dual_row() const {
    return csa_layout == CsaLayout::h31_l32 || csa_layout == CsaLayout::h15_l24;
  }
  [[nodiscard]] bool fused_csa() const {
    return topology == DpTopology::fixed_csa || topology == DpTopology::raw_csa;
  }
  /// 集中负号修正路径从乘法开始每拍的数据寄存位数，不含入口。
  [[nodiscard]] std::vector<unsigned> stage_bits() const;
  /// 独立寻址槽按字节向上取整，紧排数据通路按 partial_bits 计。
  [[nodiscard]] std::size_t partial_bytes() const { return (reduction.partial_bits() + 7) / 8; }
  /// DP8 定点树每级两拍时的六拍寄存位数，含对齐刻度和特殊值。
  [[nodiscard]] std::array<unsigned, 6> reduction_stage_bits() const;
  [[nodiscard]] std::size_t data_bits() const;
  /** @brief 返回无停顿时从输入握手到输出握手的拍数。
   *  @return 入口加算术延迟。集中修正路径为 7/8 拍，延迟进位路径为 4/5 拍。
   *  @throws std::invalid_argument 宽度、延迟或总拍数不合法。
   *  @note 原生 FP16 DP16 为五拍。通用二元树 DP4／DP8／DP16 分别为 4／5／6 拍。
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
   *  @param config 默认原生 FP16 DP16，要求 active_lanes=16，结果为输出 pair。
   *  @throws std::invalid_argument 配置不合法。
   *  @note 请求 active_lanes 越界时，在输入握手处报告 SystemC 错误。
   */
  explicit DpPipeline(sc_core::sc_module_name name,
                      DpPipelineConfig        config = DpPipelineConfig::fp16_dp16());
  /** @brief 释放内部寄存器及进程关联的状态。 */
  ~DpPipeline() override;

  /** @brief 返回该实例无停顿时的握手延迟。 */
  [[nodiscard]] std::size_t latency() const noexcept;
  /** @brief 固定 K16 的拍前状态，供检查弹性传输，不参与调度。
   * ready 表示本拍可接收上一级，mask 为当前有效 lane 或行的位图。
   */
  struct K16Stage {
    bool          valid{}, ready{};
    std::uint64_t tag{};
    std::uint16_t mask{};
  };
  [[nodiscard]] std::vector<K16Stage> k16_stages() const;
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
