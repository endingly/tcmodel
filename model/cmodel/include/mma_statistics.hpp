#pragma once
#include <tcmodel/cmodel/mma_types.hpp>
/** @file mma_statistics.hpp @brief 周期模型统计与逐请求观测。 */
namespace tcmodel {
struct MemoryStatistics {
  std::size_t   pending_writes{}, peak_pending_writes{};
  std::uint64_t mma_lost{}, peer_lost{};  ///< 同一可用 bank 端口有双方候选时的仲裁负场数。
  std::uint64_t reads{}, writes{}, bank_conflicts{}, response_stalls{};
  std::uint64_t read_bandwidth_stalls{}, write_bandwidth_stalls{};
  std::size_t   peak_pending{};
  std::size_t   allocated_bytes{}, peak_allocated_bytes{};  ///< 包括等待延迟释放的物理预留。
  std::vector<std::uint64_t> client_max_gap,
      client_response_stalls;              ///< 各客户端有候选但无授权的最长连续拍数、响应阻塞次数。
  std::vector<std::uint64_t> client_lost;  ///< 与其他客户端竞争同一授权失败的 bank 端口次数。
  std::vector<std::uint64_t> client_wait;  ///< 分区仲裁后仍等待授权的字拍，含接入宽度限制。
  std::vector<std::uint64_t> client_reads,
      client_writes;  ///< 按客户端统计授权的 32 位逻辑字数。物理列对另见 pair_statistics()。
};
}
