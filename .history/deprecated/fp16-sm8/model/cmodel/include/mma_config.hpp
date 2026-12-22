#pragma once
#include <array>
#include <optional>
#include <tcmodel/cmodel/mma_types.hpp>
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
  std::size_t capacity{fp16_smem_bytes};
  BankConfig  bank{};
  std::size_t read_bandwidth{32}, write_bandwidth{32};
  std::size_t read_latency{1}, write_latency{1};  ///< 从 bank 授权到读响应或写入提交的拍数。
  std::size_t pending{128};                       ///< 每个方向的候选请求与在途响应共享的预留项数。
  std::size_t clients{1};  ///< 各客户端独立端口；pending 是每客户端每方向的预留数。
  void validate() const;   ///< 检查四字节容量和非零资源。
};
enum class TmemMapping { lane, linear, xor_lane, column_pair, packed_pair };
/// 1RW 共享端口按来源轮询，或先轮换读写方向再在方向内轮询客户端。
/// mma_read_first 为双客户端 1R1W 实验，仅读 bank 授权优先端口 0，需请求方限流。
enum class TmemArbitration { source, direction, mma_read_first, dedicated };
// 研究选项。shared32 对 MMA 限宽，window64 在同方向搬运有需求时分时。
enum class PairPorts { two_read_two_write, two_read_one_write, one_read_one_write };
enum class TmemService { legacy, shared32, window64, pair64 };
/** @brief TMEM 单分区物理资源假设，配额按 32 位字计。 */
struct TensorMemoryConfig {
  // 以每分区 256 B/拍的显式搬运上限构造工程配置，bank 组织为假设。
  static TensorMemoryConfig blackwell();
  /// 方案 D。每区 32 个 64 位 2R2W bank，MMA 和 warp 分别独占一读一写。
  static TensorMemoryConfig pair64();
  /// 阵列授权至到期各 2～4 拍。按较慢方向配置连续满发所需的内部信用。
  static TensorMemoryConfig pair64(unsigned read_cycles, unsigned write_cycles);
  static TensorMemoryConfig shared32(bool protect = true);
  static TensorMemoryConfig window64(unsigned mma, unsigned warp);
  std::size_t  banks{32}, read_latency{2}, write_latency{2}, pending{128};
  BankPortMode mode{BankPortMode::separate};
  TmemMapping  mapping{TmemMapping::xor_lane};  ///< 默认 local_lane XOR (column << 2)。
  void validate() const;
  [[nodiscard]] std::size_t bank(TmemAddress a) const;
  std::size_t     mma_width{16};                         ///< 端口 0 每方向字数，零沿用 bank 数。
  bool            tag_ack{true};                         ///< 端口 0 的写确认只返回标签和时刻。
  std::size_t     xor_shift{2};                          ///< XOR 映射的列号左移量。
  TmemArbitration arbitration{TmemArbitration::source};  ///< 每个 bank 轮询客户端和读写方向。
  TmemService     service{TmemService::legacy};
  unsigned        mma_cycles{}, warp_cycles{};
  bool            protect_warp{};  ///< shared32 对持续冲突的 bank 插入一次补偿。
  // 仅供 pair64 对照。共享写按 bank 轮询，共享读由 MMA 优先。
  PairPorts pair_ports{PairPorts::two_read_two_write};
  [[nodiscard]] std::size_t width() const { return mma_width ? mma_width : banks; }
};
}
