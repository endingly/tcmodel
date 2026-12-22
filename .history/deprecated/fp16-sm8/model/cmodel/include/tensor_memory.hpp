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
/// 仅 pair64 统计物理授权次数。数组下标为客户端号，单半字访问也占一个端口。
struct TmemPairStats {
  std::array<std::uint64_t, 2> reads{}, writes{}, partial_reads{}, partial_writes{};
  std::uint64_t                write_collisions{};
};
/** @brief 两个客户端分别为 MMA 和寄存器传输，允许扩展用于合成流量测试。 */
class TensorMemoryPartition : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>         clk{"clk"}, reset{"reset"};
  sc_core::sc_vector<TmemPort> ports;
  TensorMemoryPartition(sc_core::sc_module_name, std::size_t, TmemStorage&, TensorMemoryConfig,
                        std::size_t clients, std::size_t mma_read_depth = 128);
  ~TensorMemoryPartition() override;
  [[nodiscard]] MemoryStatistics statistics() const;
  [[nodiscard]] TmemPairStats pair_statistics() const;
  /// 沿前可见的当前方向发起许可。预约读还须检查入口信用和组内 bank 唯一性（pair64 按合并后计算）。
  [[nodiscard]] bool mma_open(bool write) const;
  [[nodiscard]] bool column_pairs() const;
  [[nodiscard]] bool fixed_mma_reads() const;
  [[nodiscard]] std::size_t index() const;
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
  explicit TensorMemory(sc_core::sc_module_name,
                        TensorMemoryConfig  = TensorMemoryConfig::blackwell(),
                        std::size_t clients = 2, std::size_t mma_read_depth = 128);
  bool available() const override;
  bool available(std::size_t columns, bool half = false) const override {
    return memory_.allocator.fits(columns, half);
  }
  // 与连续两次整列分配使用相同的顺序和碎片判据，不改变实际所有权。
  bool available_pair(std::size_t first, std::size_t second) const {
    auto plan = memory_.allocator;
    if (!plan.fits(first))
      return false;
    (void)plan.allocate(first, 0);
    return plan.fits(second);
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
