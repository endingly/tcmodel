#pragma once
#include <tcmodel/cmodel/tensor_memory.hpp>

namespace tcmodel {
// 非打包 .32x32b，空 data 表示 ld，否则为 st。分配须保持到完成。
struct WarpTransfer {
  TmemAllocation        allocation;
  TmemWarpFragment      fragment;
  std::vector<Fp32Bits> data;
  std::uint64_t         tag{};
};
struct WarpCompletion {
  std::uint64_t         tag{}, start{}, available{};
  std::vector<Fp32Bits> data;  // st 仅确认
};
// 独占端口 1。每拍最多处理两列，所有数据走真实 bank，与端口 0 争用。
// 同向可有多条独立指令，调用者负责跨引擎和有依赖访问的同步。
class TmemWarpPort : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>            clk{"clk"}, reset{"reset"};
  PipelineChannel<WarpTransfer>   requests{"requests", 8};
  PipelineChannel<WarpCompletion> results{"results", 8};
  explicit TmemWarpPort(sc_core::sc_module_name, TensorMemoryPartition&);
  ~TmemWarpPort() override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void tick();
};
}
