// 隔离端口和 bank 的合成探针。读写分列，绝不把无依赖吞吐当作同址 MMA 延迟。
#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <tcmodel/cmodel/tensor_memory.hpp>

namespace {
using namespace tcmodel;
constexpr unsigned warm = 256, window = 4096;
void check(bool ok) {
  if (!ok)
    throw std::runtime_error("TMEM 探针流量、数据或标签不守恒");
}

struct Stream {
  unsigned sent{}, received{}, max_age{};
  // 仅用于校验，不给被测端口增加信用。
  std::array<unsigned, 512> issued{};
  TmemAddress address(TmemAllocation h, unsigned tag, unsigned banks, bool write) const {
    const unsigned col = static_cast<unsigned>(h.base) + (write ? 16 : 0) + (tag / banks) % 16;
    return {(tag % banks) ^ ((col << 2) & 31u), col};
  }
  void inject(PipelineChannel<MemoryRequest>& q, TmemAllocation h, unsigned banks, unsigned width,
              unsigned cycle, bool write) {
    for (unsigned i = 0; i < width && q.free() >= 8; i += 8) {
      for (unsigned j = 0; j < 8; ++j) {
        const auto t     = sent++;
        auto&      stamp = issued[t % issued.size()];
        check(!stamp);
        stamp = cycle + 1;
        check(q.send({t, address(h, t, banks, write).encode(), write ? t + 1 : 0u, h}));
      }
    }
  }
  void consume(PipelineChannel<MemoryResponse>& q, TmemAllocation h, unsigned banks, unsigned width,
               unsigned cycle, bool write, bool tag_only) {
    MemoryResponse r;
    for (unsigned i = 0; i < width && q.receive(r); ++i) {
      const auto t     = static_cast<unsigned>(r.tag);
      auto&      stamp = issued[t % issued.size()];
      check(t < sent && stamp && cycle >= stamp);
      if (write && tag_only)
        check(!r.address && !r.value);
      else
        check(r.address == address(h, t, banks, write).encode() && r.value == (write ? t + 1 : 0u));
      max_age = std::max(max_age, cycle + 1 - stamp);
      stamp   = 0;
      ++received;
    }
  }
};
struct Sample {
  std::array<std::uint64_t, 2> offered{}, accepted{}, granted{}, returned{}, consumed{}, peer{};
};
struct Bench {
  sc_core::sc_signal<bool>                     clk, reset;
  std::array<std::unique_ptr<TensorMemory>, 3> memory;
  Bench() {
    for (unsigned i = 0; i < 3; ++i) {
      TensorMemoryConfig cfg;
      cfg.mma_width = 16 + 8 * i;
      auto& m       = memory[i];
      m             = std::make_unique<TensorMemory>(sc_core::sc_gen_unique_name("tmem"), cfg, 2);
      m->clk(clk);
      m->reset(reset);
    }
  }
  void edge(bool pos) {
    clk = pos;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  // 裸端口同址写后读。故意延迟消费写确认，观测提交、读采样和确认的区别。
  void visibility() {
    auto& mem  = *memory[0];
    auto& part = mem.partitions[0];
    auto& p    = part.ports[0];
    reset      = true;
    edge(false);
    edge(true);
    reset                   = false;
    auto               h    = mem.reserve(1);
    const auto         addr = TmemAddress{0, h.base}.encode();
    constexpr unsigned data = 0x3f800000;
    std::cerr << "read_accept,read_grant,read_return,value,write_commit,ack_consumed\n";
    std::array<MemoryResponse, 4> reads{};
    for (unsigned t = 0; t <= 9; ++t) {
      if (!t)
        check(p.writes.send({9, addr, data, h}));
      if (t < 4)
        check(p.reads.send({t, addr, 0, h}));
      if (t >= 4 && t < 8) {
        auto& r = reads[t - 4];
        check(p.read_results.receive(r) && r.tag == t - 4 && r.cycle == t - 1 &&
              r.address == addr && r.value == (t < 6 ? 0u : data));
      }
      if (t == 9) {
        MemoryResponse ack;
        check(p.write_results.receive(ack) && ack.tag == 9 && ack.cycle == 3);
        for (auto& r : reads)
          std::cerr << r.tag << ',' << r.cycle - 2 << ',' << r.cycle << ',' << r.value << ','
                    << ack.cycle << ',' << t << '\n';
      }
      edge(false);
      edge(true);
    }
    check(part.idle());
    mem.release(h);
  }
  void run(unsigned width, unsigned front, unsigned banks, unsigned peer, bool stalls) {
    auto& mem  = *memory[(width - 16) / 8];
    auto& part = mem.partitions[0];
    reset      = true;
    edge(false);
    edge(true);
    reset = false;
    std::array<TmemAllocation, 2>        h{mem.reserve(1), mem.reserve(2)};
    std::array<std::array<Stream, 2>, 2> streams{};
    auto                                 sample = [&]() {
      Sample     s;
      const auto stats = part.statistics();
      auto&      port  = part.ports[0];
      for (unsigned d = 0; d < 2; ++d) {
        const auto& x = streams[0][d];
        s.offered[d]  = x.sent;
        s.accepted[d] = x.sent - (d ? port.writes : port.reads).available();
        s.granted[d] = d ? stats.client_writes[0] : stats.client_reads[0];
        s.consumed[d] = x.received;
        s.returned[d] = x.received + (d ? port.write_results : port.read_results).available();
        s.peer[d] = d ? stats.client_writes[1] : stats.client_reads[1];
      }
      return s;
    };
    Sample   begin, end;
    unsigned cycle = 0;
    for (;; ++cycle) {
      // 负沿送入有限通道，正沿由分区接收。按相同边界截取稳态窗口。
      if (cycle == warm)
        begin = sample();
      if (cycle == warm + window)
        end = sample();
      if (cycle >= warm + window && part.idle())
        break;
      check(cycle < warm + window + 2048);
      for (unsigned c = 0; c < 2; ++c) {
        auto&      p      = part.ports[c];
        auto&      rd     = streams[c][0];
        auto&      wr     = streams[c][1];
        const auto spread = c ? 32u : banks;
        const auto limit  = c ? peer : front;
        if (c || !stalls || cycle % 16 || cycle >= warm + window) {
          rd.consume(p.read_results, h[c], spread, limit, cycle, false, !c);
          wr.consume(p.write_results, h[c], spread, limit, cycle, true, !c);
        }
        if (cycle < warm + window) {
          rd.inject(p.reads, h[c], spread, limit, cycle, false);
          wr.inject(p.writes, h[c], spread, limit, cycle, true);
        }
      }
      edge(false);
      edge(true);
    }
    const auto stats = part.statistics();
    for (unsigned c = 0; c < 2; ++c) {
      for (unsigned d = 0; d < 2; ++d) {
        const auto& s = streams[c][d];
        check(s.sent == s.received &&
              s.sent == (d ? stats.client_writes[c] : stats.client_reads[c]));
      }
      // 校验每个地址的最后一笔写。读区保持复位后的零。
      const auto  size = c ? 32u : banks;
      const auto& wr   = streams[c][1];
      auto        data = mem.snapshot(h[c], {0, 0, 32, 32});
      for (unsigned t = wr.sent > size * 16 ? wr.sent - size * 16 : 0; t < wr.sent; ++t) {
        const auto at = wr.address(h[c], t, size, true);
        check(data[at.lane * 32 + at.column - h[c].base] == t + 1);
      }
      mem.release(h[c]);
    }
    for (unsigned d = 0; d < 2; ++d) {
      const auto rate = [](auto a, auto b) {
        return static_cast<double>(b - a) / window;
      };
      auto grants = rate(begin.granted[d], end.granted[d]);
      if (!peer && !stalls)
        check(grants == std::min({width, front, banks}));
      std::cout << width << ',' << front << ',' << banks << ',' << peer << ',' << stalls << ','
                << (d ? "write" : "read") << ',' << rate(begin.offered[d], end.offered[d]) << ','
                << rate(begin.accepted[d], end.accepted[d]) << ',' << grants << ','
                << rate(begin.returned[d], end.returned[d]) << ','
                << rate(begin.consumed[d], end.consumed[d]) << ','
                << rate(begin.peer[d], end.peer[d]) << ',' << stats.peak_pending << ','
                << streams[0][d].max_age << ',' << streams[1][d].max_age << ','
                << cycle - warm - window << '\n';
    }
  }
};
}
int sc_main(int, char**) {
  try {
    Bench bench;
    bench.visibility();
    std::cout << "mma_width,front_width,active_banks,peer_width,stall_1_in_16,direction,injected,"
                 "accepted,granted,returned,consumed,peer_granted,peak_pending,max_age,peer_max_"
                 "age,drain\n";
    for (unsigned width : {16u, 24u, 32u})
      for (unsigned front : {16u, 32u}) {
        for (unsigned peer : {0u, 16u, 32u})
          bench.run(width, front, 32, peer, false);
        bench.run(width, front, 8, 0, false);
        bench.run(width, front, 32, 0, true);
      }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
