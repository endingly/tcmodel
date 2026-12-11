#pragma once
#include <algorithm>
#include <bit>
#include <limits>
#include <tcmodel/cmodel/dp_pipeline.hpp>
#include <vector>
/** @file mma_types.hpp @brief MMA 公共请求、事务及资源计数类型。 */
namespace tcmodel {
/** @brief 一条独立 MMA 命令，矩阵按行优先排列并在接收时保存快照。 */
struct MmaRequest {
  Shape                 shape{1, 1, 1};  ///< M、N、K，沿用功能模型的尺寸范围。
  std::vector<Fp16Bits> a;               ///< 已驻留局部存储的 M×K 个 A 元素。
  std::vector<Fp16Bits> b;               ///< 已驻留局部存储的 K×N 个 B 元素。
  std::vector<Fp32Bits> c;               ///< 已驻留局部存储的 M×N 个 C 元素。
  std::uint64_t         tag{};           ///< 用户标记，与内部任务编号独立。
  /** @brief 比较请求数据，供 SystemC 信号检测变化。 */
  bool operator==(const MmaRequest& other) const;
};

/** @brief 一条完成的 MMA 结果，按完成顺序返回。 */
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

/** @brief 有界控制队列的容量，单位为命令、广播批次或加法任务。 */
struct MmaQueueConfig {
  std::size_t commands{4};     ///< 等待激活的命令数。
  std::size_t operands{4};     ///< 操作数收集器的读取及组装槽数，网络另有独立缓冲。
  std::size_t reductions{64};  ///< 归约就绪及读取中任务数；加法池入口通道另有同容量缓冲。
  std::size_t completions{4};  ///< 已排队的完成描述符数。
};

/** @brief 两个物理存储的已预留字节数。 */
struct MmaStorageUsage {
  std::size_t shared{}, local{};
};
inline constexpr std::size_t memory_word_bytes = 4;  ///< 存储服务粒度固定为 32 bit。
/** @brief 将 FP16 元素数量转换为四字节对齐的存储字节数。 */
inline std::size_t packed_fp16_bytes(std::size_t elements) {
  return ((elements + 1) / 2) * 4;
}
/** @brief 一条命令的 A/B/C/D 连续区域总字节数。 */
inline std::size_t mma_shared_bytes(Shape shape) {
  return packed_fp16_bytes(shape.m * shape.k) + packed_fp16_bytes(shape.k * shape.n) +
         8 * shape.m * shape.n;
}
inline constexpr auto no_cycle = std::numeric_limits<std::uint64_t>::max();  ///< 尚未发生的拍号。
/** @brief 上下文的地址与形状描述，不包含操作数数值。 */
struct MmaContext {
  Shape         shape{};                          ///< 原始尺寸。
  std::size_t   slot{}, a{}, b{}, c{}, d{};       ///< 上下文槽与局部存储字节基址。
  std::size_t   groups{}, leaves{}, tree_size{};  ///< 分组数、补齐叶数和树大小。
  std::uint64_t sequence{}, accepted{};           ///< 内部代号与接收拍号。
};
/** @brief 固定帧表的直接索引及代次，零代次表示无效。 */
struct LocalFrameHandle {
  std::size_t   index{std::numeric_limits<std::size_t>::max()};
  std::uint64_t generation{};
  bool operator==(const LocalFrameHandle&) const = default;
};
/** @brief 操作数缓存区的直接索引及代次，零代次表示逐批次读取。 */
struct OperandPanelHandle {
  std::size_t   index{std::numeric_limits<std::size_t>::max()};
  std::uint64_t generation{};
  bool operator==(const OperandPanelHandle&) const = default;
};
/** @brief 全部子块发送完毕后归还缓存，不携带操作数数值。 */
struct OperandPanelRelease {
  OperandPanelHandle handle;
};
/** @brief 一个输出子块的 K 分组。 */
struct MmaBatch {
  MmaContext                    context;
  std::uint64_t                 sequence{};
  std::size_t                   row{}, column{}, group{}, rows{}, columns{}, lanes{};
  std::vector<LocalFrameHandle> frames;  ///< 各目标 DP 的帧句柄，属于控制侧带。
  OperandPanelHandle            panel{};
  std::size_t panel_row{}, panel_column{}, panel_rows{}, panel_columns{};  ///< 共享操作数覆盖范围。
  std::size_t panel_ordinal{}, panel_count{};  ///< 当前子块序号和本缓存区的子块总数。
};
/** @brief 局部数据槽句柄，代次防止回收后的旧结果污染新任务。 */
struct LocalSlot {
  std::size_t   index{std::numeric_limits<std::size_t>::max()};
  std::uint64_t generation{};
};
/** @brief 一个输出的流式归约前沿及后续结果所需的保守槽数。 */
inline std::size_t reduction_frame_words(Shape shape, std::size_t width) {
  return std::bit_width(std::bit_ceil((shape.k + width - 1) / width));
}
/** @brief 计算结果的目标节点；final 表示最终 D 元素。 */
struct MmaWork {
  MmaContext       context;
  std::size_t      index{};
  bool             final{};
  std::uint64_t    credit{};  ///< 回环令牌；零表示尚未分配。
  std::size_t      owner{};   ///< 所属 DP 编号。
  LocalSlot        local{};   ///< 已预留的局部结果槽。
  LocalFrameHandle frame{};   ///< 直接索引的所属帧。
};
/** @brief 依赖事件未生成新任务时，归还回环入流容量。 */
struct ReductionCredit {
  std::uint64_t id{};
};
/** @brief 与数值一起通过运算和写回通路的结果。 */
struct ComputeResult {
  MmaWork  work;
  Fp32Bits value{};
};
/** @brief 已完成存储提交的事件，不是运算单元的提前结果。 */
struct MmaCommit {
  MmaWork       work;
  Fp32Bits      value{};
  std::uint64_t cycle{};
};
/** @brief DP 输入握手的观测事件。 */
struct MmaIssue {
  std::size_t   slot{};
  std::uint64_t sequence{}, cycle{};
};
/** @brief 共享加法任务，mask 为 1、2 时直接传递对应输入。 */
struct MmaAddTask {
  MmaWork  work;
  Fp32Bits a{}, b{};
  unsigned mask{3};
};
/** @brief 广播链路中的 FP16 片段，目标掩码相对于该树的叶端口。 */
struct OperandFlit {
  MmaBatch                 batch;
  std::array<Fp16Bits, 16> values{};
  std::size_t              offset{}, count{};
  std::uint64_t            destinations{};
};
/** @brief 一个对齐 32 bit 字的事务；address 为字节地址。 */
struct MemoryRequest {
  std::uint64_t tag{};
  std::size_t   address{};
  std::uint32_t value{};
};
/** @brief 读取值或已提交写入的确认值。 */
struct MemoryResponse {
  std::uint64_t tag{};
  std::size_t   address{};
  std::uint32_t value{};
  std::uint64_t cycle{};
};
/** @brief 帧按上下文代号与输出元素唯一标识，释放时不再保留有效节点。 */
struct LocalFrame {
  MmaContext       context;
  std::size_t      output{};
  LocalFrameHandle handle{};  ///< 请求时无效，确认及释放时必须携带。
};
/** @brief 初始信用与已释放数据槽的增量，只有准入调度器消耗这些信用。 */
struct LocalCapacity {
  std::size_t words{};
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
/** @brief 检查公共描述符的形状、树布局及地址加法是否有效。 */
inline bool mma_context_valid(const MmaContext& c, std::size_t width, std::size_t slots) {
  const auto [m, n, k] = c.shape;
  if (!m || m > 16 || !n || n > 8 || !k || k > 64 || (width != 4 && width != 8 && width != 16) ||
      c.slot >= slots)
    return false;
  const auto groups = (k + width - 1) / width;
  if (c.groups != groups || c.leaves != std::bit_ceil(groups) || c.tree_size != 2 * c.leaves - 1)
    return false;
  const auto limit = std::numeric_limits<std::size_t>::max();
  return c.a % 4 == 0 && c.b % 4 == 0 && c.c % 4 == 0 && c.d % 4 == 0 &&
         c.a <= limit - packed_fp16_bytes(m * k) && c.b <= limit - packed_fp16_bytes(k * n) &&
         c.c <= limit - 4 * m * n && c.d <= limit - 4 * m * n;
}
/** @brief 检查子块边界和尾部有效乘积数，不依赖任何共享状态。 */
inline bool mma_batch_valid(const MmaBatch& b, std::size_t rows, std::size_t columns,
                            std::size_t width, std::size_t slots) {
  if (!mma_context_valid(b.context, width, slots) || !b.rows || !b.columns || b.rows > rows ||
      b.columns > columns || b.row >= b.context.shape.m || b.column >= b.context.shape.n ||
      b.group >= b.context.groups)
    return false;
  return b.rows <= b.context.shape.m - b.row && b.columns <= b.context.shape.n - b.column &&
         b.lanes == std::min(width, b.context.shape.k - b.group * width);
}
/** @brief 计算节点在补齐树中是否覆盖至少一个有效叶子。 */
inline bool mma_node_active(std::size_t node, const MmaContext& c) {
  auto first = node;
  while (first < c.leaves - 1)
    first = 2 * first + 1;
  return first - (c.leaves - 1) < c.groups;
}
}
