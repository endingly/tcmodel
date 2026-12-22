#pragma once
#include <optional>
#include <span>
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file banked_memory.hpp @brief 可独立连接的有限 bank 存储与局部驻留初始化接口。 */
namespace tcmodel {
/** @brief 非计算路径的局部存储管理接口，初始化不代表 DMA 或运行期端口访问，size 和 base 均为四字节对齐的字节数。 */
struct MemoryControlIf : virtual sc_core::sc_interface {
  virtual bool can_allocate(std::size_t size) const                                = 0;
  virtual std::size_t allocate(std::size_t size)                                   = 0;
  virtual void initialize(std::size_t base, std::span<const std::uint32_t> values) = 0;
  virtual void release(std::size_t base)                                           = 0;
};
/** @brief 多客户端读写请求／响应端口；各端口保留原始 tag，各客户端独立预留响应。
 * @note 入口请求先进入有限候选表，下一拍起参加 bank 仲裁。
 * @note 读写分离时可同时授权；共享模式每 bank 按读写轮询，每拍最多一个事务。
 * @note 写入在授权后的配置到期拍提交，不受确认阻塞影响；同拍新授权读采用写优先语义。
 */
class BankedMemory : public sc_core::sc_module, public MemoryControlIf {
 public:
  sc_core::sc_in<bool>                           clk{"clk"}, reset{"reset"};
  sc_core::sc_vector<ReceivePort<MemoryRequest>> reads, writes;
  sc_core::sc_vector<SendPort<MemoryResponse>>   read_results, write_results;
  sc_core::sc_export<MemoryControlIf>            control{"control"};
  explicit BankedMemory(sc_core::sc_module_name name, BankedMemoryConfig config = {});
  ~BankedMemory() override;
  bool can_allocate(std::size_t size) const override;
  /// 整个字节区间须在同一份未释放的分配内，用于驻留描述符导入检查。
  [[nodiscard]] bool contains(std::size_t base, std::size_t bytes) const;
  std::size_t allocate(std::size_t size) override;
  void initialize(std::size_t base, std::span<const std::uint32_t> values) override;
  void release(std::size_t base) override;
  [[nodiscard]] MemoryStatistics statistics() const;
  void trace(sc_core::sc_trace_file* file) const;  ///< 逐端口授权及已提交写入波形。
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
};
}
