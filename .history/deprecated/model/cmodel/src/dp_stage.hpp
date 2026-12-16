#pragma once

#include <tcmodel/cmodel/dp_pipeline.hpp>

// DP 两类数据通路共享同一套弹性寄存和波形格式。
namespace tcmodel::dp_detail {

/** @brief 物理流水级的算术归属。 */
enum class Unit { input, multiply, align, reduce };

/** @brief 一个寄存级对应的运算单元、归约层及单元内拍号。 */
struct Step {
  Unit        unit{};   ///< 所属单元。
  std::size_t level{};  ///< 归约层下标，其他单元忽略。
  std::size_t cycle{};  ///< 单元内拍号；二元树仅在第零拍执行，CSA 逐拍推进。
};

/** @brief 一项在途请求的寄存器内容，无效槽不参与运算。 */
struct Register {
  bool                                   valid{};    ///< 当前寄存级是否保存有效请求。
  DpInput                                request{};  ///< 原始操作数、有效数量及标记。
  std::array<MmaArithmetic::Partial, 16> values{};   ///< 当前层的有效乘积或部分和。
  std::uint16_t                          mask{};     ///< values 中有效位置的位掩码。

  std::array<std::uint32_t, 11> upper{};
  int                           exponent{};
  Fp32Bits                      special{};
  bool                          carry{}, negative{};  ///< csa2 分段进位和符号，分别在不同级有效。
  CarrySavePair pair{};             ///< 集中修正路径 S2 起保留分类标志，压缩末级同时给出两行值。
  bool          guard{}, sticky{};  ///< 规格化后首个舍弃位及余下位的或。
  /** @brief 比较寄存器全部状态以触发 SystemC 信号更新。 */
  bool operator==(const Register&) const = default;
};

// 阶段 M 的 S1/S2/S3。S2 用 values[0..10]/upper 保存分列中间行，values[11] 保存补偿。
void multiply_dual(Register&);
void execute_dp16(Register&, const Step&);
#ifdef TCMODEL_DP16_HISTORY
void execute_k16(Register&, const Step&, unsigned bits, bool native16, bool carry_first);
std::vector<unsigned> historical_stage_bits(const DpPipelineConfig&);
#endif
void align_dual(Register&, CsaLayout);
void compress_dual(Register&, CsaLayout, WideWord mask);

std::ostream& operator<<(std::ostream& stream, const Register& value);
void sc_trace(sc_core::sc_trace_file* file, const Register& value, const std::string& name);

}  // namespace tcmodel::dp_detail
