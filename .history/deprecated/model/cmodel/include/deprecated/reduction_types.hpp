#pragma once
#include <tcmodel/cmodel/mma_types.hpp>

namespace tcmodel {
/** @brief 依赖事件未生成新任务时，归还回环入流容量。 */
struct ReductionCredit {
  std::uint64_t id{};
};
/** @brief 成对读取子节点，并在返回时预留父结果槽；final 读取根节点。 */
struct LocalReadRequest {
  std::uint64_t tag{};
  MmaWork       work;
  unsigned      mask{3};
  std::uint64_t trigger_cycle{no_cycle};  ///< 观测最后子节点实际提交拍。
};
/** @brief 读取快照及父结果预留，不通过提交事件旁路数值。 */
struct LocalReadResponse {
  std::uint64_t tag{};
  MmaWork       work;
  Fp32Bits      a{}, b{};
  unsigned      mask{};
  std::uint64_t cycle{};
  std::uint64_t trigger_cycle{no_cycle};  ///< 仅用于反馈延迟统计。
};
/** @brief 两个独立写端分别传入 DP 叶结果与归约返回值。 */
struct LocalWriteRequest {
  std::uint64_t tag{};
  ComputeResult result;
};
}
