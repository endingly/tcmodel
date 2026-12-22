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
/** @brief 非打包 tcgen05.ld/st.32x32b 子集。按寄存器序号、warp 内线程号排列。 */
struct TmemWarpFragment {
  unsigned warp{}, offset{}, count{1};  // warpgroup 内编号、分配内起始列、.xN
  [[nodiscard]] std::size_t words() const;
  [[nodiscard]] TmemAddress address(TmemAllocation, std::size_t word) const;
};
/** @brief 唯一的 32 位数据阵列，运行期访问必须提供有效分配及绝对地址。 */
class TmemStorage {
 public:
  TmemAllocator allocator;
  void reset();  ///< 清零数据及分配状态。
  [[nodiscard]] std::vector<Fp32Bits> load_warp(TmemAllocation, TmemWarpFragment) const;
  void store_warp(TmemAllocation, TmemWarpFragment, std::span<const Fp32Bits>);
  /// SS 同址作业。A、B 为行主序，只有首步可覆盖，所有 K16 都逐步写回 FP32。
  void mma_fp16_chain(TmemAllocation, TmemLayout, std::size_t k, std::span<const Fp16Bits> a,
                      std::span<const Fp16Bits> b, AccumulatorMode);
  /// 支持单流水小矩阵及 M64/128 的整条 K16。布局显式指定，整步先读后写。
  void mma_fp16_k16(TmemAllocation, TmemLayout, std::span<const Fp16Bits> a,
                    std::span<const Fp16Bits> b, AccumulatorMode);
  /** @throws std::invalid_argument 句柄失效。@throws std::out_of_range 地址不属于该区域。 */
  void check(TmemAllocation h, TmemAddress a) const;
  [[nodiscard]] std::uint32_t read(TmemAllocation h, TmemAddress a) const;
  void write(TmemAllocation h, TmemAddress a, std::uint32_t value);
  /// 同 lane 偶列起的两个 32 位字。mask 位 0/1 分别选偶列/奇列，未选半字保持。
  [[nodiscard]] std::uint64_t read_pair(TmemAllocation h, TmemAddress even) const;
  void write_pair(TmemAllocation h, TmemAddress even, std::uint64_t bits, unsigned mask);
  /** @brief 按行优先导入矩阵，数据量须等于布局元素数。 */
  void store(TmemAllocation h, TmemLayout layout, std::span<const std::uint32_t> data);
  /** @brief 按行优先导出原始位模式。 */
  [[nodiscard]] std::vector<std::uint32_t> load(TmemAllocation h, TmemLayout layout) const;

 private:
  std::vector<std::uint32_t> data_ = std::vector<std::uint32_t>(TmemGeometry::bytes / 4);
};
}
