// 方案 D 物理端口反例。请求在两沿之间送入，下一上升沿记作接入沿。
#include <bitset>
#include <iostream>
#include <tcmodel/cmodel/tmem_warp.hpp>
#include "partition_workload.hpp"

namespace {
using namespace tcmodel;
using partition_workload::require;
void mapping() {
  auto                           cfg = TensorMemoryConfig::pair64();
  std::array<bool, 32 * 256 * 2> seen{};
  for (unsigned row = 0; row < 32; ++row)
    for (unsigned col = 0; col < 512; ++col) {
      const auto bank  = cfg.bank({row, col});
      const auto index = bank * 512 + col;
      require(bank < 32 && !seen.at(index) && bank == cfg.bank({row, col ^ 1u}), "列对映射重叠");
      seen[index] = true;
    }
  for (unsigned i = 0; i < 11; ++i) {
    auto bad = cfg;
    switch (i) {
      case 0:
        bad.banks = 64;
        break;
      case 1:
        bad.mma_width = 32;
        break;
      case 2:
        bad.pending = 191;
        break;
      case 3:
        bad.mapping = TmemMapping::column_pair;
        break;
      case 4:
        bad.warp_cycles = 1;
        break;
      case 5:
        bad.arbitration = TmemArbitration::source;
        break;
      case 7:
        bad.read_latency = 1;
        break;
      case 8:
        bad.read_latency = 5;
        break;
      case 9:
        bad.write_latency = 1;
        break;
      case 10:
        bad.write_latency = 5;
        break;
      case 6:
        bad.service = TmemService::legacy;
        break;
    }
    try {
      bad.validate();
    } catch (const std::invalid_argument&) {
      continue;
    }
    throw std::runtime_error("非法列对配置未拒绝");
  }
}

struct Bench {
  sc_core::sc_signal<bool> clk, reset;
  TensorMemory             tm;
  TensorMemoryPartition&   p = tm.partitions[0];
  TmemWarpPort             warp{"warp", tm.partitions[1]};
  TmemAllocation           h;
  explicit Bench(TensorMemoryConfig cfg = TensorMemoryConfig::pair64()) : tm("tm", cfg) {
    tm.clk(clk);
    tm.reset(reset);
    warp.clk(clk);
    warp.reset(reset);
  }
  void cycle(unsigned n = 1) {
    while (n--) {
      clk = false;
      sc_core::sc_start(1, sc_core::SC_NS);
      clk = true;
      sc_core::sc_start(1, sc_core::SC_NS);
    }
  }
  void clear() {
    reset = true;
    cycle();
    reset = false;
    require(p.idle() && !tm.allocated_bytes() && !p.statistics().reads &&
                !p.pair_statistics().writes[0] && !p.fixed_mma_reads(),
            "复位或旧驱动回退错误");
    h = tm.allocate(512, 1);
    require(tm.allocated_bytes() == 256 * 1024, "TMEM 容量错误");
  }
  void put(unsigned client, bool write, unsigned row, unsigned col, unsigned tag,
           unsigned value = 0) {
    auto& port = p.ports[client];
    require(
        (write ? port.writes : port.reads).send({tag, TmemAddress{row, col}.encode(), value, h}),
        "请求失败");
  }
  // 不做预约限流。旧 192 项允许前 3 批并发，延迟超过两拍时第 4 批将失约。
  void timing(unsigned latency, bool limited) {
    clear();
    auto&                           port = p.ports[0];
    std::array<std::bitset<256>, 2> seen{};
    for (unsigned edge = 1; edge <= 12; ++edge) {
      if (edge <= 4)
        for (unsigned j = 0; j < 64; ++j) {
          auto tag = (edge - 1) * 64 + j;
          put(0, false, j / 2, j % 2, tag);
          put(0, true, j / 2, 2 + j % 2, tag, tag + 1);
        }
      cycle();
      for (unsigned dir = 0; dir < 2; ++dir) {
        MemoryResponse r;
        auto&          replies = dir ? port.write_results : port.read_results;
        while (replies.receive(r)) {
          require(r.tag < 256 && !seen[dir].test(r.tag), "列对返回重复或越界");
          seen[dir].set(r.tag);
          unsigned batch = r.tag / 64;
          auto     delay = limited && batch == 3 ? latency - 2 : 0;
          require(edge == batch + 2 + latency + delay, "列对到期沿错误");
          // 生产者在下一沿采样，C 再下一拍可用。原提前两拍时取 C 的时刻为 t+7。
          if (!dir && !batch)
            require((edge + 2 > 7) == (latency == 4), "原 C 时限反例变化");
        }
      }
    }
    require(seen[0].all() && seen[1].all() && p.idle(), "延迟实验未收齐");
  }
  void dual() {
    clear();
    // 两个客户端读写各自一对列。每个 bank 同拍 2R2W，读同沿发起写的旧值。
    for (unsigned c = 0; c < 2; ++c)
      for (unsigned j = 0; j < 64; ++j) {
        const auto col = 2 * c + 1 - j % 2;
        put(c, true, j / 2, col, j, 100 * c + j + 1);
        put(c, false, j / 2, col, j);
      }
    cycle(2);
    auto stats = p.pair_statistics();
    for (unsigned c = 0; c < 2; ++c)
      require(stats.reads[c] == 32 && stats.writes[c] == 32 && !stats.partial_reads[c] &&
                  !stats.partial_writes[c] && !stats.write_collisions,
              "2R2W 未满发");
    for (unsigned c = 0; c < 2; ++c)
      for (unsigned j = 0; j < 64; ++j)
        put(c, false, j / 2, 2 * c + 1 - j % 2, j + 64);
    cycle(2);
    // 写在本沿生效，第二批读本沿授权。首批确认停收不能引起二次提交。
    for (unsigned c = 0; c < 2; ++c) {
      MemoryResponse       r;
      std::array<bool, 64> seen{};
      for (unsigned j = 0; j < 64; ++j) {
        require(p.ports[c].read_results.receive(r) && r.tag < 64 && !seen[r.tag] && !r.value,
                "读旧值或标签错误");
        seen[r.tag] = true;
      }
    }
    cycle(2);
    for (unsigned c = 0; c < 2; ++c) {
      MemoryResponse       r;
      std::array<bool, 64> seen{};
      for (unsigned j = 0; j < 64; ++j) {
        require(p.ports[c].read_results.receive(r) && r.tag >= 64 && r.tag < 128 &&
                    !seen[r.tag - 64] && r.value == 100 * c + r.tag - 63,
                "到期拍读值错误");
        seen[r.tag - 64] = true;
        require(p.ports[c].write_results.receive(r) && r.tag < 64 &&
                    (c ? r.value == 100 * c + r.tag + 1 : (!r.value && !r.address)),
                "双写确认错误");
      }
    }
    cycle();
    require(p.idle(), "在途未清空");
  }
  void conflict() {
    clear();
    for (unsigned c = 0; c < 2; ++c)
      for (unsigned i = 0; i < 4; ++i)
        put(c, true, 0, c, i, 1 + 10 * c + i);
    // 同一行不同半字也要串行，重复写同半字不能合并。
    cycle(3);
    for (unsigned i = 0; i < 8; ++i) {
      cycle();
      const auto data = tm.snapshot(h, {0, 0, 1, 2});
      require(data[0] == i / 2 + 1 && data[1] == (i ? 11 + (i - 1) / 2 : 0), "轮询或半字掩码错误");
    }
    require(p.pair_statistics().write_collisions == 7, "双写冲突计数错误");
    // 同一半字两写，继续沿用上一次冲突留下的优先级。
    put(0, true, 0, 0, 4, 123);
    put(1, true, 0, 0, 4, 456);
    cycle(4);
    require(tm.snapshot(h, {0, 0, 1, 2}) == std::vector<Fp32Bits>{456, 14}, "同半字首写顺序错误");
    cycle();
    require(tm.snapshot(h, {0, 0, 1, 2}) == std::vector<Fp32Bits>{123, 14}, "同半字末写顺序错误");
    for (unsigned c = 0; c < 2; ++c)
      for (unsigned i = 0; i < 5; ++i) {
        MemoryResponse r;
        require(p.ports[c].write_results.receive(r) && r.tag == i, "写确认失序");
      }
    cycle();
    require(p.idle(), "双写未排空");
  }
  void fragments() {
    clear();
    for (unsigned count : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u})
      for (unsigned offset : {0u, 1u}) {
        const TmemWarpFragment fragment{1, offset, count};
        std::vector<Fp32Bits>  data(fragment.words());
        for (unsigned i = 0; i < data.size(); ++i)
          data[i] = 0x80000000u + offset * 8192 + i;
        const TmemLayout region{32, 0, 32, count + 2};
        auto             copy = tm.snapshot(h, region);
        for (unsigned i = 0; i < data.size(); ++i)
          copy[(i % 32) * (count + 2) + offset + i / 32] = data[i];
        auto before = tm.partitions[1].pair_statistics();
        for (bool write : {true, false}) {
          require(warp.requests.send({h, fragment, write ? data : std::vector<Fp32Bits>{}, 17}),
                  "搬运入口失败");
          WarpCompletion result;
          for (unsigned n = 0; !warp.results.available() && n < 512; ++n)
            cycle();
          require(warp.results.receive(result) && result.tag == 17 &&
                      (write ? result.data.empty() : result.data == data),
                  "搬运数据或标签错误");
          if (write)
            require(tm.snapshot(h, region) == copy, "单列写覆盖邻列");
        }
        auto       after    = tm.partitions[1].pair_statistics();
        const auto accesses = 32 * ((offset + count + 1) / 2);
        const auto halves   = 2 * accesses - 32 * count;
        require(after.writes[1] - before.writes[1] == accesses &&
                    after.reads[1] - before.reads[1] == accesses &&
                    after.partial_writes[1] - before.partial_writes[1] == halves &&
                    after.partial_reads[1] - before.partial_reads[1] == halves,
                "奇列或单列物理访问数错误");
      }
  }
};
}
int sc_main(int argc, char** argv) {
  try {
    mapping();
    if (argc == 3) {
      unsigned latency = std::stoul(argv[1]);
      bool     limited = std::string(argv[2]) == "limited";
      auto     cfg     = TensorMemoryConfig::pair64(latency, latency);
      require(cfg.pending == 64 * (latency + 1), "整批信用配置错误");
      if (limited)
        cfg.pending = 192;
      Bench b(cfg);
      b.timing(latency, limited);
      return 0;
    }
    Bench b;
    b.dual();
    b.conflict();
    b.fragments();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
