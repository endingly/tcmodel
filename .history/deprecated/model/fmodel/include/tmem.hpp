#pragma once
#include <array>
#include <tcmodel/fmodel/fmodel.hpp>
/** @file tmem.hpp @brief TMEM 的二维寻址、列分配、原始数据及矩阵更新语义。 */
namespace tcmodel {
/** @brief 所有分区共享列号，每个单元保存一个 32 位原始编码。 */
struct TmemGeometry {
  static constexpr std::size_t partitions = 4, local_lanes = 32, lanes = 128, columns = 512,
                               granule = 32;
  static constexpr std::size_t bytes   = lanes * columns * 4;
};
/** @brief 高 16 位为全局 lane，低 16 位为列。越界地址抛出 out_of_range。 */
struct TmemAddress {
  std::size_t lane{}, column{};
  [[nodiscard]] std::uint32_t encode() const;
  [[nodiscard]] static TmemAddress decode(std::uint32_t raw);
  [[nodiscard]] std::size_t partition() const;
  [[nodiscard]] std::size_t local_lane() const;
  bool operator==(const TmemAddress&) const = default;
};
enum class TmemLanes { full, low, high };
/** @brief 列区及 lane 的所有权凭据，代次零无效。 */
struct TmemAllocation {
  std::size_t   base{}, columns{};
  std::uint64_t owner{}, generation{};
  TmemLanes     lanes{TmemLanes::full};
  [[nodiscard]] std::size_t bytes() const {
    return columns * TmemGeometry::lanes * 4 / (lanes == TmemLanes::full ? 1 : 2);
  }
  bool operator==(const TmemAllocation&) const = default;
};
/** @brief 按最低可用列分配 32 至 512 个连续列，列数须为二次幂。 */
class TmemAllocator {
 public:
  [[nodiscard]] bool fits(std::size_t columns, bool half = false) const;
  /** @throws std::invalid_argument 列数非法。@throws std::length_error 连续空间不足。 */
  [[nodiscard]] TmemAllocation allocate(std::size_t columns, std::uint64_t owner,
                                        bool half = false);
  [[nodiscard]] bool valid(TmemAllocation h) const;
  /** @brief 释放有效句柄，对失效或篡改的凭据抛出 invalid_argument。 */
  void release(TmemAllocation h);
  void reset();                                    ///< 使所有旧句柄失效，保留代次计数。
  [[nodiscard]] std::size_t used_columns() const;  ///< 任意半区被占用的列数。
  [[nodiscard]] std::size_t used_bytes() const;    ///< 按实际占用半区统计。

 private:
  using Block = std::array<TmemAllocation, 2>;
  std::array<Block, TmemGeometry::columns / TmemGeometry::granule> blocks_{};
  std::uint64_t                                                    generation_{};
  [[nodiscard]] std::optional<TmemAllocation> find(std::size_t columns, bool half) const;
};
/** @brief 行映射至 lane，列偏移相对于分配基址。 */
struct TmemLayout {
  std::size_t first_lane{}, offset{}, rows{}, columns{};
  bool        half_lanes{};  ///< M64 在每个 32 lane 分区只使用同一半区。
  /** @brief 将行优先元素下标转换成绝对地址，跨区或越界抛出 out_of_range。 */
  [[nodiscard]] TmemAddress address(TmemAllocation h, std::size_t index) const;
};
[[nodiscard]] TmemLayout tcgen05_layout(Shape shape, std::size_t first_lane = 0);
[[nodiscard]] std::size_t tcgen05_columns(Shape shape);
/// 研究布局，K16 每行 8 个低半在前的 FP16 对。两个在途版本复用一份 32 列分配。
[[nodiscard]] TmemLayout tmem_a_layout(Shape, TmemAllocation, unsigned version);
[[nodiscard]] std::vector<std::uint32_t> pack_tmem_a(Shape, std::span<const Fp16Bits>);
/** @brief 唯一的 32 位数据阵列，运行期访问必须提供有效分配及绝对地址。 */
class TmemStorage {
 public:
  TmemAllocator allocator;
  void reset();  ///< 清零数据及分配状态。
  /** @throws std::invalid_argument 句柄失效。@throws std::out_of_range 地址不属于该区域。 */
  void check(TmemAllocation h, TmemAddress a) const;
  [[nodiscard]] std::uint32_t read(TmemAllocation h, TmemAddress a) const;
  void write(TmemAllocation h, TmemAddress a, std::uint32_t value);
  /** @brief 按行优先导入矩阵，数据量须等于布局元素数。 */
  void store(TmemAllocation h, TmemLayout layout, std::span<const std::uint32_t> data);
  /** @brief 按行优先导出原始位模式。 */
  [[nodiscard]] std::vector<std::uint32_t> load(TmemAllocation h, TmemLayout layout) const;

 private:
  std::vector<std::uint32_t> data_ = std::vector<std::uint32_t>(TmemGeometry::bytes / 4);
};
/** @brief 每次操作写回结构路径，连续调用按指令边界舍入。 */
struct TmemMmaConfig {
  MmaConfig       mma{};
  TmemLayout      layout{};
  AccumulatorMode mode{AccumulatorMode::accumulate};
};
/** @brief 在有效区域原位更新矩阵，返回本步精确与结构结果。布局必须与输出一致。 */
[[nodiscard]] MmaResult evaluate_tmem_mma(TmemStorage& memory, TmemAllocation h,
                                          std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                                          TmemMmaConfig config);
/** 单 CTA FP16 指令在已分配区域内原位更新 FP32 矩阵。 */
[[nodiscard]] MmaResult evaluate_tmem_tcgen05_fp16(
    TmemStorage& memory, TmemAllocation h, std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
    Shape shape, AccumulatorMode mode = AccumulatorMode::accumulate, std::size_t first_lane = 0);
}
