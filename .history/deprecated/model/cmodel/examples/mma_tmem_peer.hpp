#pragma once
#include <random>
#include <tcmodel/cmodel/tensor_memory.hpp>
#include <unordered_map>

namespace tcmodel::study {
// 独立保留 32 列。读和写位于不同列，按相同的 lane 顺序循环，禁止访问被测矩阵。
struct TmemPeer {
  TensorMemory&          memory;
  TensorMemoryPartition& partition;
  TmemPort&              port;
  TmemAllocation         allocation;
  std::size_t            client, words, lanes, first_lane, start, write_column;
  std::mt19937           random;
  bool                   jitter, second{};
  std::size_t            remainder[2]{};
  std::uint64_t          sent[2]{};
  std::unordered_map<std::uint64_t, std::uint64_t> pending[2];
  std::uint64_t                                    clock{}, longest[2]{};
  TmemPeer(TensorMemory& mem, std::size_t part, std::size_t rate, std::size_t span,
           std::size_t offset, std::size_t column, std::uint32_t seed, std::size_t source = 1)
      : memory(mem),
        partition(mem.partitions[part]),
        port(partition.ports.at(source)),
        allocation(mem.reserve(source == 2 ? UINT64_MAX - 1 : UINT64_MAX)),
        client(source),
        words(rate),
        lanes(span),
        first_lane(32 * part),
        start(offset),
        write_column(column),
        random(seed),
        jitter(seed != 0) {
    std::vector<Fp32Bits> data(32);
    for (unsigned i = 0; i < 32; ++i)
      data[i] = 0x3f800000U + i;
    mem.initialize(allocation, {first_lane, 0, 32, 1}, data);
  }
  void step(bool inject) {
    for (unsigned d = 0; d < 2; ++d) {
      auto&          in  = d ? port.writes : port.reads;
      auto&          out = d ? port.write_results : port.read_results;
      MemoryResponse r;
      while (out.receive(r)) {
        auto        lane = (r.tag + start) % lanes;
        TmemAddress expected{first_lane + lane, allocation.base + write_column * d};
        longest[d] = std::max(longest[d], clock - pending[d].at(r.tag));
        if (!pending[d].erase(r.tag) || r.address != expected.encode() ||
            r.value != (d ? static_cast<Fp32Bits>(r.tag) : 0x3f800000U + lane))
          throw std::runtime_error("竞争客户端的响应或标签错误");
      }
      // 每方向两拍的目标总量为 2N。因反压未注入的字不累积到下拍。
      auto demand = inject ? words : 0;
      if (inject && jitter) {
        if (!second)
          remainder[d] = random() % (2 * words + 1);
        demand = second ? remainder[d] : 2 * words - remainder[d];
      }
      for (std::size_t j = 0; j < demand; ++j) {
        const auto  tag = sent[d];
        TmemAddress a{first_lane + (tag + start) % lanes, allocation.base + write_column * d};
        if (!in.send({tag, a.encode(), static_cast<Fp32Bits>(tag), allocation}))
          break;
        pending[d].emplace(tag, clock);
        ++sent[d];
      }
    }
    ++clock;
    if (inject && jitter)
      second = !second;
  }
  void finish() {
    const auto stats = partition.statistics();
    if (!pending[0].empty() || !pending[1].empty() || stats.client_reads[client] != sent[0] ||
        stats.client_writes[client] != sent[1])
      throw std::runtime_error("竞争客户端事务未守恒");
    memory.release(allocation);
  }
};
}
