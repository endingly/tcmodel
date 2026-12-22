#include <stdexcept>
#include <tcmodel/cmodel/mma_config.hpp>

namespace tcmodel {
void BankConfig::validate() const {
  if (!banks || !read_ports || !write_ports)
    throw std::invalid_argument("bank 和端口数量必须为正数");
  if (read_ports > std::numeric_limits<std::size_t>::max() - write_ports)
    throw std::invalid_argument("bank 端口计数溢出");
  if (mode != BankPortMode::separate && mode != BankPortMode::shared)
    throw std::invalid_argument("bank 端口组织无效");
}
void BankedMemoryConfig::validate() const {
  bank.validate();
  if (capacity % 4 || clients > std::numeric_limits<std::size_t>::max() / 2)
    throw std::invalid_argument("存储容量须四字节对齐且客户端数有效");
  for (auto v :
       {capacity, read_bandwidth, write_bandwidth, read_latency, write_latency, pending, clients})
    if (!v || v == std::numeric_limits<std::size_t>::max())
      throw std::invalid_argument("存储资源与延迟无效");
  const auto limit = std::numeric_limits<std::size_t>::max();
  if (read_bandwidth > limit / 4 || write_bandwidth > limit / 4 || pending > limit / 2 ||
      clients > limit / (2 * pending))
    throw std::invalid_argument("存储缓冲或带宽计数溢出");
}
}
