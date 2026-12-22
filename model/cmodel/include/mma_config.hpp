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
// 单流水对照与整 SM 分别使用 32 位和 64 位物理字。带宽及 pending 均按逻辑 32 位字计。
enum class TmemService { single, pair64 };
struct TensorMemoryConfig {
  TmemService service{TmemService::pair64};
  std::size_t banks{32}, read_latency{3}, write_latency{3}, pending{256};
  std::size_t read_ports{2}, write_ports{1}, mma_width{64};
  static TensorMemoryConfig blackwell() { return {}; }  ///< 工程假设，每个 bank 双读共享写。
  static TensorMemoryConfig single_pipeline() {
    return {TmemService::single, 64, 2, 2, 192, 1, 1, 16};
  }
  bool operator==(const TensorMemoryConfig&) const = default;
  void validate() const;
  [[nodiscard]] std::size_t bank(TmemAddress a) const;
};
}
