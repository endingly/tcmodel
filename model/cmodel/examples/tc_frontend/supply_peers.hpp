#pragma once
#include <algorithm>
#include <stdexcept>
#include <tcmodel/cmodel/tmem_warp.hpp>
#include "../../src/pipeline_links.hpp"

namespace tcmodel::study {
// 两个旁路负载独立起停，每次工作量固定，发送遇到反压就等待。
struct Peers {
  unsigned                  beats{}, period{1}, sm_start{2};
  std::string               op{"idle"};
  unsigned                  tm_start{2};
  unsigned                  sm_end{}, tm_end{};
  unsigned                  sm_sent{}, sm_received{};
  std::array<unsigned, 4>   sent{}, done{};
  std::size_t               base{};
  std::vector<bool>         seen;
  TmemAllocation            side;
  static constexpr unsigned tiles = 16;
  static std::vector<Fp32Bits> payload(unsigned p, unsigned i) {
    return std::vector<Fp32Bits>(512, 0x40000000 + p * tiles + i);
  }
  void setup(BankedMemory& smem, TensorMemory& tmem, bool supply) {
    if (!period || beats > 50000 || (op != "idle" && op != "read" && op != "write"))
      throw std::invalid_argument("旁路参数错误");
    if (beats) {
      base = smem.allocate(128);
      seen.resize(32 * beats);
      std::array<unsigned, 32> words{};
      for (unsigned j = 0; j < 32; ++j)
        words[j] = 0x12340000 + j;
      smem.initialize(base, words);
    }
    // 供数实验固定 MMA 的 D 基址，空载也保留另一半。
    if (supply || op != "idle")
      side = tmem.allocate(256, 2);
    if (op == "read")
      for (unsigned p = 0; p < 4; ++p)
        for (unsigned i = 0; i < tiles; ++i)
          tmem.initialize(side, {p * 32, i * 16, 32, 16}, payload(p, i));
  }
  bool finished() const {
    return sm_received == beats * 32 &&
           (op == "idle" || std::ranges::all_of(done, [](auto i) { return i == tiles; }));
  }
  void drive(unsigned now, detail::MemoryLinks& bus, sc_core::sc_vector<TmemWarpPort>& warp) {
    if (sm_sent < beats && now >= sm_start && (now - sm_start) % period == 0 &&
        bus.reads.free() >= 32) {
      for (unsigned j = 0; j < 32; ++j)
        if (!bus.reads.send({32 * sm_sent + j, base + 4 * j}))
          throw std::logic_error("SMEM 旁路请求超额");
      ++sm_sent;
    }
    MemoryResponse r;
    while (bus.read_results.receive(r)) {
      const auto j = r.tag % 32;
      if (r.tag >= sm_sent * 32 || seen.at(r.tag) || r.address != base + 4 * j ||
          r.value != 0x12340000 + j)
        throw std::logic_error("SMEM 旁路返回错误");
      seen[r.tag] = true;
      ++sm_received;
      sm_end = now;
    }
    if (op == "idle" || now < tm_start)
      return;
    for (unsigned p = 0; p < 4; ++p) {
      auto& w = warp[p];
      if (sent[p] < tiles && w.requests.free()) {
        const auto i = sent[p]++;
        if (!w.requests.send({side,
                              {p, i * 16, 16},
                              op == "write" ? payload(p, i) : std::vector<Fp32Bits>{},
                              i}))
          throw std::logic_error("TMEM 旁路请求超额");
      }
      WarpCompletion c;
      if (w.results.receive(c)) {
        if (c.tag != done[p] || (op == "write" ? !c.data.empty() : c.data != payload(p, done[p])))
          throw std::logic_error("TMEM 旁路数据或标签错误");
        ++done[p];
        tm_end = now;
      }
    }
  }
  void verify(TensorMemory& tmem) const {
    for (unsigned p = 0; p < 4; ++p) {
      const auto stats = tmem.partitions[p].statistics();
      if (stats.client_reads.at(1) != (op == "read" ? 8192u : 0u) ||
          stats.client_writes.at(1) != (op == "write" ? 8192u : 0u))
        throw std::logic_error("TMEM 旁路流量错误");
      if (op == "write")
        for (unsigned i = 0; i < tiles; ++i)
          if (tmem.snapshot(side, {p * 32, i * 16, 32, 16}) != payload(p, i))
            throw std::logic_error("TMEM 旁路写结果错误");
    }
  }
};
}
