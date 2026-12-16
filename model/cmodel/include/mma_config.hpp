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
enum class TmemMapping { lane, linear, xor_lane };
/// 1RW 共享端口按来源轮询，或先轮换读写方向再在方向内轮询客户端。
enum class TmemArbitration { source, direction };
/** @brief TMEM 单分区物理资源假设，配额按 32 位字计。 */
struct TensorMemoryConfig {
  std::size_t  banks{32}, read_latency{2}, write_latency{2}, pending{128};
  BankPortMode mode{BankPortMode::separate};
  TmemMapping  mapping{TmemMapping::xor_lane};  ///< 默认 local_lane XOR (column << 2)。
  void validate() const;
  [[nodiscard]] std::size_t bank(TmemAddress a) const;
  std::size_t     mma_width{16};                         ///< 端口 0 每方向字数，零沿用 bank 数。
  bool            tag_ack{true};                         ///< 端口 0 的写确认只返回标签和时刻。
  std::size_t     xor_shift{2};                          ///< XOR 映射的列号左移量。
  TmemArbitration arbitration{TmemArbitration::source};  ///< 每个 bank 轮询客户端和读写方向。
  [[nodiscard]] std::size_t width() const { return mma_width ? mma_width : banks; }
};
}
