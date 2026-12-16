#include <tcmodel/cmodel/dual_mma_pipeline.hpp>
#include <tcmodel/cmodel/tensor_memory.hpp>

namespace tcmodel {
namespace {
// One controller per MMA. The arbiter grants at most one new allocation per
// edge. Defer frees to update so process order cannot affect first-fit.
class ColumnClient final : public sc_core::sc_prim_channel, public TmemControlIf {
  TensorMemory&                 memory;
  std::size_t                   id, limit, owner_bits;
  std::optional<TmemAllocation> retiring;
  void check(TmemAllocation h) const {
    if ((h.owner & ((1u << owner_bits) - 1)) != id)
      throw std::logic_error("TMEM 跨客户端访问");
  }
  void update() override {
    if (retiring) {
      memory.release(*retiring);
      used -= retiring->bytes();
      retiring.reset();
    }
  }

 public:
  std::size_t used{}, peak{};
  ColumnClient(const char* name, TensorMemory& m, std::size_t i, TmemSharing mode, bool peer)
      : sc_prim_channel(name),
        memory(m),
        id(i),
        limit(TmemGeometry::bytes / (mode == TmemSharing::capped ? 2 : 1)),
        owner_bits(peer ? 2 : 1) {}
  void reset() {
    retiring.reset();
    used = peak = 0;
  }
  bool available() const override { return available(32); }
  bool available(std::size_t n, bool half = false) const override {
    return memory.available(n, half) &&
           n * TmemGeometry::lanes * 4 / (half ? 2 : 1) <= limit - used;
  }
  TmemAllocation reserve(std::uint64_t owner) override { return allocate(32, owner); }
  TmemAllocation allocate(std::size_t n, std::uint64_t owner, bool half = false) override {
    if (!available(n, half))
      throw std::logic_error("TMEM 分配未获准");
    auto h = memory.allocate(n, (owner << owner_bits) | id, half);
    used += h.bytes();
    peak = std::max(peak, used);
    return h;
  }
  void release(TmemAllocation h) override {
    check(h);
    if (retiring)
      throw std::logic_error("单拍重复退休");
    retiring = h;
    request_update();
  }
  void initialize(TmemAllocation h, TmemLayout l, std::span<const Fp32Bits> data) override {
    check(h);
    memory.initialize(h, l, data);
  }
  std::vector<Fp32Bits> snapshot(TmemAllocation h, TmemLayout l) const override {
    check(h);
    return memory.snapshot(h, l);
  }
};
}
struct DualMmaPipeline::Impl {
  std::size_t                                  smem_bytes{};
  std::unique_ptr<TensorMemory>                pool;
  std::array<std::unique_ptr<ColumnClient>, 2> clients;
  std::array<std::unique_ptr<MmaPipeline>, 2>  cores;
  sc_core::sc_vector<sc_core::sc_signal<bool>> valid{"valid", 2}, ready{"ready", 2};
  sc_core::sc_signal<unsigned>                 first{"first"};
  std::array<std::uint64_t, 2>                 denied{};
};
DualMmaPipeline::DualMmaPipeline(sc_core::sc_module_name n, MmaPipelineConfig c, TmemSharing mode,
                                 bool peer)
    : sc_module(n), impl_(std::make_unique<Impl>()) {
  c.validate();
  if (peer && mode == TmemSharing::private_pools)
    throw std::invalid_argument("第三客户端需要共享 TMEM");
  if (!c.tcgen05 || (mode != TmemSharing::private_pools && mode != TmemSharing::capped &&
                     mode != TmemSharing::dynamic))
    throw std::invalid_argument("双流水需要整指令配置和有效的 TMEM 策略");
  auto& p = *impl_;
  // Only partition the byte budget. Both bank interfaces keep their existing
  // timing and bandwidth, with partition-local byte addresses starting at 0.
  if (c.shared.capacity % (p.cores.size() * sizeof(std::uint32_t)))
    throw std::invalid_argument("SMEM 均分后每个客户端容量必须按字对齐");
  c.shared.capacity /= p.cores.size();
  p.smem_bytes = c.shared.capacity;
  if (mode != TmemSharing::private_pools) {
    p.pool = std::make_unique<TensorMemory>("shared_tmem", c.tmem, peer ? 3 : 2,
                                            c.memory_link_depth(), true, true);
    p.pool->clk(clk);
    p.pool->reset(reset);
  }
  for (std::size_t i = 0; i < 2; ++i) {
    if (p.pool)
      p.clients[i] =
          std::make_unique<ColumnClient>(i ? "columns1" : "columns0", *p.pool, i, mode, peer);
    p.cores[i].reset(
        new MmaPipeline(i ? "mma1" : "mma0", c, p.pool.get(), p.clients[i].get(), p.pool ? i : 0));
    auto& core = *p.cores[i];
    core.clk(clk);
    core.reset(reset);
    core.input(input[i]);
    core.output(output[i]);
    core.in_valid(p.valid[i]);
    core.in_ready(p.ready[i]);
    core.out_valid(out_valid[i]);
    core.out_ready(out_ready[i]);
  }
  SC_METHOD(drive);
  sensitive << p.first << reset;
  for (std::size_t i = 0; i < 2; ++i)
    sensitive << input[i] << in_valid[i] << p.ready[i];
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
DualMmaPipeline::~DualMmaPipeline() = default;
void DualMmaPipeline::drive() {
  auto& p = *impl_;
  // The core's readiness is independent of valid and already includes its
  // instruction slots, shared memory, chain dependencies and column quota.
  auto wants = [&](std::size_t i) {
    return in_valid[i].read() && p.ready[i].read() && !input[i].read().step;
  };
  bool contend = p.pool && wants(0) && wants(1);
  for (std::size_t i = 0; i < 2; ++i) {
    bool pass = !reset.read() && (!contend || i == p.first.read());
    p.valid[i].write(pass && in_valid[i].read());
    in_ready[i].write(pass && p.ready[i].read());
  }
}
void DualMmaPipeline::tick() {
  auto& p = *impl_;
  if (!p.pool)
    return;
  if (reset.read()) {
    p.first.write(0);
    p.denied = {};
    for (auto& client : p.clients)
      client->reset();
    return;
  }
  for (unsigned i = 0; i < 2; ++i) {
    if (in_valid[i].read() && p.ready[i].read() && !input[i].read().step) {
      if (p.valid[i].read())
        p.first.write(1 - i);
      else
        ++p.denied[i];
    }
  }
}
MmaStatistics DualMmaPipeline::statistics(std::size_t i) const {
  auto& p = *impl_;
  auto  s = p.cores.at(i)->statistics();
  if (p.pool) {
    s.column_arb_wait = p.denied[i];
    s.admission_stalls += s.column_arb_wait;
    s.tmem_allocated_bytes = p.clients[i]->used;
    s.peak_tmem_bytes      = p.clients[i]->peak;
  }
  return s;
}
std::size_t DualMmaPipeline::smem_bytes_per_client() const {
  return impl_->smem_bytes;
}
TensorMemory& DualMmaPipeline::peer_memory() {
  auto* pool = impl_->pool.get();
  if (!pool || pool->partitions[0].ports.size() != 3)
    throw std::logic_error("未启用第三客户端");
  return *pool;
}
const TensorMemory& DualMmaPipeline::tensor_memory(std::size_t i) const {
  return impl_->cores.at(i)->tensor_memory();
}
}
