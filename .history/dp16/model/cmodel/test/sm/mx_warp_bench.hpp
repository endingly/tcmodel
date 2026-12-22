#pragma once
#include <tcmodel/cmodel/tmem_warp.hpp>
#include "mx_bench.hpp"

namespace {
struct MxWarpBench : MxBench {
  sc_core::sc_vector<TmemWarpPort> warp{"warp"};
  MxWarpBench(sc_core::sc_module_name name, unsigned size) : MxBench(name, size) {
    warp.init(4,
              [&](const char* n, std::size_t p) { return new TmemWarpPort(n, tm.partitions[p]); });
    for (auto& w : warp) {
      w.clk(clk);
      w.reset(reset);
    }
  }

  template <typename Run>
  void contention(bool write, Run run_stream) {
    std::array<unsigned, 4> sent{}, done{};
    TmemAllocation          owner;
    peer = [&](unsigned now, TmemAllocation h) {
      if (now < 260)
        return;
      owner = h;
      for (unsigned p = 0; p < 4; ++p) {
        auto& w = warp[p];
        if (sent[p] < 8 && w.requests.free()) {
          const auto i = sent[p]++;
          check(w.requests.send(
                    {h, {p, 16 * i, 16}, write ? Words(512, 0x42000000 + i) : Words{}, i}),
                "旁路发包失败");
        }
        WarpCompletion r;
        if (w.results.receive(r)) {
          check(r.tag == done[p]++ && r.data == (write ? Words{} : Words(512, 0)), "旁路返回错误");
        }
      }
    };
    run_stream();
    peer            = {};
    const auto lost = tm.partitions[0].statistics().mma_lost;
    for (unsigned p = 0; p < 4; ++p) {
      auto m = tm.partitions[p].statistics();
      check(done[p] == 8 && m.client_reads[1] == (write ? 0 : 4096) &&
                m.client_writes[1] == (write ? 4096 : 0) && m.mma_lost == lost &&
                (write ? lost > 0 : lost == 0),
            "旁路未完成或未命中争用");
    }
    if (write) {
      for (unsigned i = 0; i < 8; ++i)
        check(tm.snapshot(owner, {0, i * 16, 128, 16}) == Words(128 * 16, 0x42000000 + i),
              "旁路写回不符");
    } else
      check(path.last_ack == 1112, "独立读服务退化");
    std::cout << "warp," << (write ? "write" : "read") << ',' << path.last_ack << ','
              << path.last_response << ',' << lost << ',' << path.counters().parts[0].credit_wait
              << ',' << path.conflicts / 4 << '\n';
  }
};
}
