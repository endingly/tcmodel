#include <tcmodel/cmodel/tmem_warp.hpp>
namespace tcmodel {
struct TmemWarpPort::Impl {
  struct Operation {
    WarpTransfer      op;
    std::uint64_t     start, ready{};
    std::size_t       sent{}, received{};
    bool              write;
    std::vector<bool> seen;
    Operation(WarpTransfer cmd, std::uint64_t now)
        : op(std::move(cmd)), start(now), write(!op.data.empty()), seen(op.fragment.words()) {
      if (!write)
        op.data.resize(seen.size());
    }
  };
  static constexpr unsigned                      capacity = 40, beat = 64;
  TensorMemoryPartition&                         part;
  std::array<std::optional<Operation>, capacity> ring;
  unsigned                                       head{}, count{};
  std::uint64_t                                  now{};
  explicit Impl(TensorMemoryPartition& p) : part(p) {
    if (p.ports.size() < 2)
      throw std::invalid_argument("显式 TMEM 搬运需要第二个客户端");
  }
  void receive(PipelineChannel<MemoryResponse>& q, bool write) {
    MemoryResponse r;
    for (unsigned i = 0; i < beat && q.receive(r); ++i) {
      auto&      slot = ring.at(r.tag / 4096);
      const auto word = r.tag % 4096;
      if (!slot || slot->write != write || word >= slot->sent || slot->seen[word] ||
          slot->op.fragment.address(slot->op.allocation, word).encode() != r.address)
        throw std::logic_error("warp 返回身份错误");
      slot->seen[word] = true;
      if (!write)
        slot->op.data[word] = r.value;
      if (++slot->received == slot->seen.size()) {
        // 首拍请求到回收 5 拍，结果通道再一拍。补足 .x1 的 34 拍依赖间隔。
        // B200 表 73 的 x64/x128 另有约 11 拍，不能套给 MMA 或写确认。
        const auto delay = write ? 0u : (slot->op.fragment.count >= 64 ? 39u : 28u);
        slot->ready      = now + delay;
      }
    }
  }
  void inject(PipelineChannel<WarpTransfer>& q, TmemPort& port) {
    unsigned idx = (head + count + capacity - 1) % capacity;
    if (!count || ring[idx]->sent == ring[idx]->seen.size()) {
      if (count == capacity || !q.available())
        return;
      const auto& cmd = q.peek();
      if (count && ring[head]->write != !cmd.data.empty())
        return;
      if (cmd.fragment.warp != part.index() ||
          (!cmd.data.empty() && cmd.data.size() != cmd.fragment.words()))
        throw std::invalid_argument("warp 分区或寄存器形状错误");
      (void)cmd.fragment.address(cmd.allocation, 0);
      WarpTransfer request;
      q.receive(request);
      idx = (head + count++) % capacity;
      ring[idx].emplace(std::move(request), now);
    }
    auto& slot = *ring[idx];
    auto& out  = slot.write ? port.writes : port.reads;
    for (unsigned i = 0; i < beat && slot.sent < slot.seen.size() && out.free(); ++i) {
      const auto j = slot.sent++;
      const auto a = slot.op.fragment.address(slot.op.allocation, j);
      if (!out.send(
              {idx * 4096 + j, a.encode(), slot.write ? slot.op.data[j] : 0u, slot.op.allocation}))
        throw std::logic_error("warp 发送信用错误");
    }
  }
};
TmemWarpPort::TmemWarpPort(sc_core::sc_module_name n, TensorMemoryPartition& p)
    : sc_module(n), impl_(std::make_unique<Impl>(p)) {
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
TmemWarpPort::~TmemWarpPort() = default;
void TmemWarpPort::tick() {
  auto& x = *impl_;
  if (reset.read()) {
    x.ring = {};
    x.now = x.head = x.count = 0;
    requests.clear();
    results.clear();
    return;
  }
  auto& port = x.part.ports[1];
  x.receive(port.read_results, false);
  x.receive(port.write_results, true);
  x.inject(requests, port);
  if (x.count) {
    auto& slot = *x.ring[x.head];
    if (slot.ready && x.now >= slot.ready && results.free()) {
      if (slot.write)
        slot.op.data.clear();
      results.send({slot.op.tag, slot.start, x.now + 1, std::move(slot.op.data)});
      x.ring[x.head].reset();
      x.head = (x.head + 1) % Impl::capacity;
      --x.count;
    }
  }
  ++x.now;
}
}
