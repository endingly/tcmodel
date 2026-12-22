#pragma once
#include <algorithm>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <tcmodel/cmodel/fp16_partition.hpp>

namespace partition_workload {
using namespace tcmodel;
inline void require(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

inline MmaRequest make_request(unsigned m, unsigned n, unsigned k, bool load,
                               bool special = false) {
  MmaRequest r;
  r.tag   = 7;
  r.mode  = load ? AccumulatorMode::accumulate : AccumulatorMode::overwrite;
  r.shape = {m, n, k};
  std::mt19937 rng(20261216 + m * 10000 + n * 100 + k);
  r.a.resize(m * k);
  r.b.resize(k * n);
  auto sample = [&]() {
    const auto bits = rng();
    return static_cast<Fp16Bits>(special ? bits : ((bits & 0x8000u) | (rng() % 0x5000u)));
  };
  std::generate(r.a.begin(), r.a.end(), sample);
  std::generate(r.b.begin(), r.b.end(), sample);
  if (load) {
    r.c.resize(m * n);
    for (auto& v : r.c)
      v = static_cast<Fp32Bits>(special ? rng() : 0x3f000000u + (rng() & 0x7fffffu));
  }
  return r;
}

// 相同 bank、不同地址。读、写各默认持续施加 32 字/拍请求，按有限通道信用节流。
struct Peer {
  TmemAllocation                                   h;
  unsigned                                         lane{};
  std::array<unsigned, 2>                          sent{}, received{};
  std::array<std::map<std::uint64_t, unsigned>, 2> pending;
  unsigned                                         cycle{}, max_latency{};
  void tick(TmemPort& port, bool active, unsigned width = 32) {
    ++cycle;
    for (unsigned dir = 0; dir < 2; ++dir) {
      auto&          request  = dir ? port.writes : port.reads;
      auto&          response = dir ? port.write_results : port.read_results;
      MemoryResponse r;
      while (response.receive(r)) {
        max_latency = std::max(max_latency, cycle - pending[dir].at(r.tag));
        require(
            pending[dir].erase(r.tag) == 1 && r.value == (dir ? static_cast<unsigned>(r.tag) : 0),
            "第三方返回错误");
        ++received[dir];
      }
      for (unsigned i = 0; active && i < width && request.free(); ++i) {
        auto              tag = ++sent[dir];
        const TmemAddress addr{lane + (tag - 1) % 32, h.base + 8 * dir};
        require(request.send({tag, addr.encode(), tag, h}), "第三方入口信用");
        pending[dir].emplace(tag, cycle);
      }
    }
  }
};

}
