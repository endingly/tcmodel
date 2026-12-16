#pragma once
#include <functional>
#include <tcmodel/cmodel/mma_config.hpp>
#include <tcmodel/cmodel/mma_statistics.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
/** @file tensor_memory.hpp @brief 四分区 TMEM 的时钟化访问及共享列管理。 */
namespace tcmodel {
/** @brief 仅用于驻留分配和初始化，运行期操作必须经过分区事务通道。 */
struct TmemControlIf : virtual sc_core::sc_interface {
  virtual bool available(std::size_t columns, bool half = false) const                         = 0;
  virtual TmemAllocation allocate(std::size_t columns, std::uint64_t owner, bool half = false) = 0;
  virtual bool available() const                                                               = 0;
  virtual TmemAllocation reserve(std::uint64_t owner)                                          = 0;
  virtual void initialize(TmemAllocation h, TmemLayout l, std::span<const Fp32Bits> data)      = 0;
  // 仅收齐末步确认后供验证使用，不能作为计算读端口。
  virtual std::vector<Fp32Bits> snapshot(TmemAllocation, TmemLayout) const = 0;
  virtual void release(TmemAllocation h)                                   = 0;
};
/** @brief 每个客户端的有限请求及响应通道。地址使用 TmemAddress 原始编码。 */
struct TmemPort : sc_core::sc_module {
  PipelineChannel<MemoryRequest>  reads, writes;
  PipelineChannel<MemoryResponse> read_results, write_results;
  explicit TmemPort(sc_core::sc_module_name n, std::size_t read_depth = 128,
                    std::size_t depth = 128)
      : sc_module(n),
        reads("reads", depth),
        writes("writes", depth),
        read_results("read_results", read_depth),
        write_results("write_results", depth) {}
};
/** @brief 两个客户端分别为 MMA 和寄存器传输，允许扩展用于合成流量测试。 */
class TensorMemoryPartition : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool> clk{"clk"}, reset{"reset"};
  sc_core::sc_vector<TmemPort>
      ports;  ///< 双 MMA 端口 0/1 可另配传输端口 2，普通模式端口 1 用于传输。
  TensorMemoryPartition(sc_core::sc_module_name, std::size_t partition, TmemStorage&,
                        TensorMemoryConfig, std::size_t clients, std::size_t mma_read_depth = 128,
                        std::size_t mma_depth = 128, bool dual_mma = false,
                        bool cooperative = false);
  ~TensorMemoryPartition() override;
  // Set once before simulation. Local planes are disjoint, single-ported arrays.
  void study(std::size_t words_per_plane, std::size_t planes, std::size_t extra_write_entries,
             bool ideal, std::function<void(const MemoryRequest&)> observe_write);
  [[nodiscard]] MemoryStatistics statistics() const;
  [[nodiscard]] bool idle() const;  ///< 候选表、在途操作及通道全部排空。
  void trace(sc_core::sc_trace_file*) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
};
/** @brief 一个 SM 的四个分区共同使用一份功能存储和统一列分配器。 */
class TensorMemory : public sc_core::sc_module, public TmemControlIf {
  TmemStorage memory_;
  std::size_t peak_{};
  void tick();

 public:
  sc_core::sc_in<bool>                      clk{"clk"}, reset{"reset"};
  sc_core::sc_vector<TensorMemoryPartition> partitions;
  /// cooperative 让每个分区的两个 MMA 端口使用同一组列凭据，第三方仍独立。
  /// stripe_mma 将 MMA 请求与响应通道总预算均分至四分区。默认只调整分区 0 的 C 响应深度。
  explicit TensorMemory(sc_core::sc_module_name, TensorMemoryConfig = {}, std::size_t clients = 2,
                        std::size_t mma_read_depth = 128, bool stripe_mma = false,
                        bool dual_mma = false, bool cooperative = false);
  bool available() const override;
  /// 按实际分配次序在同一拍检查 C/D 及可选的 A，失败时不占用任何列。
  bool fits_operands(std::size_t columns, bool half, bool with_a) const {
    if (!with_a)
      return available(columns, half);
    auto trial = memory_.allocator;
    if (!trial.fits(columns, half))
      return false;
    (void)trial.allocate(columns, 0, half);
    return trial.fits(TmemGeometry::granule, half);
  }
  bool available(std::size_t columns, bool half = false) const override {
    return memory_.allocator.fits(columns, half);
  }
  TmemAllocation reserve(std::uint64_t owner) override;
  /** @brief 统一预留列，控制操作在时钟沿间或由唯一命令管理器调用。 */
  TmemAllocation allocate(std::size_t columns, std::uint64_t owner, bool half = false) override;
  void initialize(TmemAllocation, TmemLayout, std::span<const Fp32Bits>) override;
  std::vector<Fp32Bits> snapshot(TmemAllocation h, TmemLayout l) const override {
    return memory_.load(h, l);
  }
  void release(TmemAllocation) override;  ///< 所有引用该区域的写操作须已确认。
  [[nodiscard]] std::size_t allocated_bytes() const;
  [[nodiscard]] std::size_t peak_bytes() const { return peak_; }
  void trace(sc_core::sc_trace_file*) const;
};
}
