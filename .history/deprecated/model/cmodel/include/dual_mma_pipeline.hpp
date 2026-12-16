#pragma once
#include <tcmodel/cmodel/mma_pipeline.hpp>

namespace tcmodel {
// Shared modes use one first-fit allocator. Capped charges each client up to
// 128 KiB (256 full columns or 512 half columns) without a fixed address range.
enum class TmemSharing { private_pools, capped, dynamic };

class DualMmaPipeline : public sc_core::sc_module {
 public:
  sc_core::sc_in<bool>                           clk{"clk"}, reset{"reset"};
  sc_core::sc_vector<sc_core::sc_in<bool>>       in_valid{"in_valid", 2}, out_ready{"out_ready", 2};
  sc_core::sc_vector<sc_core::sc_out<bool>>      in_ready{"in_ready", 2}, out_valid{"out_valid", 2};
  sc_core::sc_vector<sc_core::sc_in<MmaRequest>> input{"input", 2};
  sc_core::sc_vector<sc_core::sc_out<MmaResponse>> output{"output", 2};
  DualMmaPipeline(sc_core::sc_module_name, MmaPipelineConfig, TmemSharing, bool peer = false);
  ~DualMmaPipeline() override;
  [[nodiscard]] MmaStatistics statistics(std::size_t client) const;
  // Fixed partitions of the SM-wide byte budget, independent of TMEM sharing.
  [[nodiscard]] std::size_t smem_bytes_per_client() const;
  // Shared modes return the same physical memory for both clients.
  [[nodiscard]] const TensorMemory& tensor_memory(std::size_t client) const;

  // Optional port 2. Reserve independent columns between edges with owner low bits 10.
  TensorMemory& peer_memory();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  void drive();
  void tick();
};
}
