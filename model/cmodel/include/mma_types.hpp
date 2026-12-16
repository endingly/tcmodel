#pragma once
#include <algorithm>
#include <bit>
#include <limits>
#include <memory>
#include <systemc>
#include <tcmodel/fmodel/tmem.hpp>
#include <vector>
/** @file mma_types.hpp @brief MMA 公共请求、事务及资源计数类型。 */
namespace tcmodel {
enum class OperandSource { smem, tmem, copy_to_tmem };
/** @brief 一条独立 MMA 命令，矩阵按行优先排列并在接收时保存快照。 */
struct MmaRequest {
  Shape                 shape{1, 1, 1};                     ///< M、N、K，沿用功能模型的尺寸范围。
  std::vector<Fp16Bits> a;                                  ///< 已驻留局部存储的 M×K 个 A 元素。
  std::vector<Fp16Bits> b;                                  ///< 已驻留局部存储的 K×N 个 B 元素。
  std::vector<Fp32Bits> c;                                  ///< 已驻留局部存储的 M×N 个 C 元素。
  std::uint64_t         tag{};                              ///< 用户标记，与内部任务编号独立。
  AccumulatorMode       mode{AccumulatorMode::accumulate};  ///< 覆盖时不提供 C。
  std::uint64_t         chain_id{};                         ///< 在途链标识，同一链从第零步开始。
  std::size_t           step{}, steps{1};                   ///< 整作业要求 step=0，steps=1。
  OperandSource         a_source{OperandSource::smem};      ///< 单流水仅接受 smem。
  /** @brief 比较请求数据，供 SystemC 信号检测变化。 */
  bool operator==(const MmaRequest& other) const;
};

/** @brief 一条完成的 MMA 结果，尺寸和标记与外部请求对应。 */
struct MmaResponse {
  Shape                 shape{1, 1, 1};  ///< 输出对应的原始尺寸。
  std::vector<Fp32Bits> d;               ///< M×N 个 FP32 输出编码。
  std::uint64_t         tag{};           ///< 原始用户标记。
  /** @brief 比较响应数据，供 SystemC 信号检测变化。 */
  bool operator==(const MmaResponse& other) const;
};

/** @brief 输出请求摘要。 */
std::ostream& operator<<(std::ostream& stream, const MmaRequest& value);
/** @brief 输出响应摘要。 */
std::ostream& operator<<(std::ostream& stream, const MmaResponse& value);
/** @brief 追踪请求的固定位置元数据，不保存动态矩阵向量内元素的引用。 */
void sc_trace(sc_core::sc_trace_file* file, const MmaRequest& value, const std::string& name);
/** @brief 追踪响应的固定位置元数据。 */
void sc_trace(sc_core::sc_trace_file* file, const MmaResponse& value, const std::string& name);
inline constexpr auto no_cycle = std::numeric_limits<std::uint64_t>::max();  ///< 尚未发生的拍号。
struct MemoryRequest {
  std::uint64_t  tag{};
  std::size_t    address{};
  std::uint32_t  value{};
  TmemAllocation allocation{};  ///< TMEM 访问凭据，普通存储忽略。
};
/** @brief 读取值或已提交写入的确认值。标签模式下写确认的地址与数值无效。 */
struct MemoryResponse {
  std::uint64_t tag{};
  std::size_t   address{};
  std::uint32_t value{};
  std::uint64_t cycle{};
};
}
