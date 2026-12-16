#include <iostream>
#include <stdexcept>
#include <tcmodel/cmodel/tensor_memory.hpp>

using namespace tcmodel;
namespace {
void check(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
struct Bench {
  sc_core::sc_signal<bool> clk{"clk"}, reset{"reset"};
  TensorMemory             tm;
  Bench(TensorMemoryConfig c, std::size_t clients = 2, bool dual = false)
      : tm("tm", c, clients, 128, dual, dual) {
    tm.clk(clk);
    tm.reset(reset);
    edge(true);
  }
  void edge(bool clear = false) {
    clk   = false;
    reset = clear;
    sc_core::sc_start(1, sc_core::SC_NS);
    clk = true;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
};
MemoryRequest req(TmemAllocation h, std::size_t lane, std::size_t col, std::uint32_t value = 0) {
  return {lane, TmemAddress{lane, col}.encode(), value, h};
}
// Two MMA sources and an external port saturate the same physical bank.
void three_clients(Bench& b, bool split) {
  auto& part = b.tm.partitions[0];
  auto  fill = [&] {
    std::array<TmemAllocation, 3> handles{};
    for (unsigned i = 0; i < 3; ++i) {
      const auto                    h = handles[i] = b.tm.reserve(i);
      auto&                         p              = part.ports[i];
      const std::array<Fp32Bits, 1> value{i + 1};
      b.tm.initialize(h, {0, 0, 1, 1}, value);
      for (unsigned j = 0; j < 24; ++j) {
        check(p.reads.send({j, TmemAddress{0, h.base}.encode(), 0, h}), "read enqueue");
        check(p.writes.send({j, TmemAddress{0, h.base + 8}.encode(), 100 + j, h}), "write enqueue");
      }
    }
    return handles;
  };
  auto old = fill();
  for (int t = 0; t < 12; ++t)
    b.edge();
  check(!part.idle() && part.statistics().client_reads[2] > 0, "peer never active");
  b.edge(true);
  check(part.idle() && !b.tm.allocated_bytes() && !part.statistics().client_reads[2], "reset leak");
  auto h = fill();
  for (int t = 0; t < 180; ++t)
    b.edge();
  auto stats = part.statistics();
  for (unsigned i = 0; i < 3; ++i) {
    auto& p = part.ports[i];
    check(h[i].generation != old[i].generation && stats.client_max_gap[i] == (split ? 2 : 4) &&
              stats.client_lost[i] && stats.client_reads[i] == 24 && stats.client_writes[i] == 24,
          "fairness or grants");
    for (unsigned j = 0; j < 24; ++j) {
      MemoryResponse r;
      check(p.read_results.receive(r) && r.tag == j && r.value == i + 1, "read isolation");
      check(p.write_results.receive(r) && r.tag == j && r.value == (i == 2 ? 100 + j : 0),
            "peer lost write payload");
    }
    check(b.tm.snapshot(h[i], {0, 8, 1, 1}).at(0) == 123, "write isolation");
    b.tm.release(h[i]);
  }
  b.edge();
  check(part.idle() && !b.tm.allocated_bytes(), "peer leak");
}
void timing(Bench& b) {
  auto& mem   = b.tm;
  auto  h     = mem.reserve(1);
  auto& part  = mem.partitions[0];
  auto& a     = part.ports[0];
  auto& other = part.ports[1];
  auto  x     = req(h, 0, 0, 42);
  check(a.writes.send(x), "写请求失败");
  b.edge();
  check(!part.statistics().writes, "同拍透传");
  b.edge();
  check(part.statistics().writes == 1, "未及时授权");
  b.edge();
  check(other.reads.send(x), "读请求失败");
  b.edge();
  check(!a.write_results.available(), "提前提交");
  b.edge();  // 第 4 拍写提交与读授权同沿
  MemoryResponse r;
  check(a.write_results.receive(r) && r.cycle == 4, "写可见拍错误");
  b.edge();
  b.edge();
  check(other.read_results.receive(r) && r.value == 42 && r.cycle == 6, "读写同拍次序错误");
  b.edge();
  check(part.idle(), "未排空");
  // 不取走客户端 0 的响应，确认提交和另一个客户端继续前进。
  for (int i = 0; i < 140; ++i) {
    x.value = 100 + i;
    check(a.writes.send(x), "写入队列异常");
    b.edge();
  }
  for (int i = 0; i < 8; ++i)
    b.edge();
  check(part.statistics().response_stalls > 0, "未施加反压");
  check(other.reads.send(x), "阻塞后读取失败");
  for (int i = 0; i < 5; ++i)
    b.edge();
  check(other.read_results.receive(r) && r.value == 239, "确认阻塞延迟写提交");
  b.edge(true);
  check(!mem.allocated_bytes() && part.idle() && !part.statistics().writes, "复位残留");
  auto h2 = mem.reserve(1);
  check(h2.generation != h.generation, "复位重用代次");
  bool stale = false;
  try {
    mem.release(h);
  } catch (const std::invalid_argument&) {
    stale = true;
  }
  check(stale, "旧凭据有效");
  // 复位取消尚未到期的写。
  check(a.writes.send(req(h2, 0, 0, 77)), "请求失败");
  b.edge();
  b.edge();
  b.edge(true);
  auto h3 = mem.reserve(3);
  check(other.reads.send(req(h3, 0, 0)), "请求失败");
  for (int i = 0; i < 6; ++i)
    b.edge();
  check(other.read_results.receive(r) && !r.value, "复位后幽灵写");
  mem.release(h3);
}
void limited(Bench& b) {
  auto  h    = b.tm.reserve(1);
  auto& part = b.tm.partitions[0];
  auto& p    = part.ports[0];
  for (std::size_t i = 0; i < 32; ++i)
    check(p.writes.send(req(h, i, 0, i + 1)) && p.reads.send(req(h, i, 1)), "注入失败");
  std::uint64_t        reads = 0, writes = 0;
  std::array<bool, 32> seen{};
  for (int i = 0; i < 20; ++i) {
    b.edge();
    auto s = part.statistics();
    check(s.reads - reads <= 8 && s.writes - writes <= 8, "超出授权带宽");
    reads  = s.reads;
    writes = s.writes;
    check(p.read_results.available() <= 8 && p.write_results.available() <= 8, "超出响应带宽");
    MemoryResponse r;
    while (p.write_results.receive(r)) {
      check(!r.address && !r.value && r.tag < 32 && !seen[r.tag], "写确认内容错误");
      seen[r.tag] = true;
    }
    while (p.read_results.receive(r))
      check(!r.value, "跨列串数");
  }
  check(reads == 32 && writes == 32 && part.idle(), "请求未排空");
  auto data = b.tm.snapshot(h, {0, 0, 32, 1});
  for (std::size_t i = 0; i < 32; ++i)
    check(seen[i] && data.at(i) == i + 1, "快照与确认不一致");
  check(part.statistics().reads == reads, "快照占用读口");
  b.tm.release(h);
}
// 两个读客户端、一个写客户端持续争用同一个 1RW bank。
// 读写交替，读客户端轮换。写流结束后剩余带宽归读，复位恢复初始优先级。
void direction(Bench& b) {
  auto& part = b.tm.partitions[0];
  for (unsigned pass = 0; pass < 2; ++pass) {
    auto h = b.tm.allocate(32, 1);
    for (unsigned j = 0; j < 8; ++j) {
      check(part.ports[0].reads.send(req(h, 0, 0)) && part.ports[1].reads.send(req(h, 0, 0)),
            "读注入失败");
      if (j < 4)
        check(part.ports[0].writes.send(req(h, 0, 0, j + 1)), "写注入失败");
    }
    b.edge();
    for (unsigned t = 1; t <= (pass ? 20U : 3U); ++t) {
      b.edge();
      auto       s      = part.statistics();
      const auto writes = std::min(4U, t / 2);
      const auto reads  = t - writes;
      check(s.writes == writes && s.reads == reads && s.client_reads[0] == (reads + 1) / 2 &&
                s.client_reads[1] == reads / 2,
            "按方向仲裁或空闲回退错误");
    }
    b.edge(true);
    check(part.idle() && !part.statistics().reads && !part.statistics().writes,
          "复位后残留 TMEM 请求");
  }
}
void check_mapping() {
  TensorMemoryConfig c;
  check(c.banks == 32 && c.mapping == TmemMapping::xor_lane && c.xor_shift == 2 &&
            c.arbitration == TmemArbitration::source && c.mode == BankPortMode::separate,
        "TMEM 默认配置漂移");
  for (std::size_t lane = 0; lane < TmemGeometry::lanes; ++lane)
    for (std::size_t col = 0; col < TmemGeometry::columns; ++col) {
      const TmemAddress a{lane, col};
      const auto        local = lane % 32;
      // 独立按位构造预期 bank。低两位取自 lane，高三位与列低三位异或。
      check(c.bank(a) == (local % 4 + 4 * ((local / 4) ^ (col % 8))), "默认 XOR(2) 映射不符");
    }
  c.mapping = TmemMapping::lane;
  check(c.bank({35, 3}) == 3 && c.bank({35, 4}) == 3, "lane 回退失效");
  c.mapping = TmemMapping::linear;
  check(c.bank({35, 4}) == 4, "linear 回退失效");
}

// 三客户端同 bank，客户端 1 仅发读。来源轮询跳过空队列，不能先按方向分配。
void source(Bench& b, bool split) {
  auto& part = b.tm.partitions[0];
  for (unsigned pass = 0; pass < 2; ++pass) {
    const auto h = b.tm.reserve(1);
    for (unsigned client = 0; client < 3; ++client) {
      auto& port = part.ports[client];
      for (unsigned j = 0; j < 10; ++j) {
        check(port.reads.send(req(h, 4 * client, client)), "读入队失败");
        if (client != 1)
          check(port.writes.send(req(h, 4 * client, client + 8, j + 1)), "写入队失败");
      }
    }
    b.edge();
    std::array<unsigned, 6> expected{};
    constexpr unsigned      active[]{0, 1, 2, 4, 5};
    for (unsigned t = 0; t < (pass ? 20U : 7U); ++t) {
      b.edge();
      if (split) {
        ++expected[2 * (t % 3)];
        ++expected[1 + 4 * (t % 2)];
      } else {
        ++expected[active[t % 5]];
      }
      const auto s = part.statistics();
      for (unsigned i = 0; i < 3; ++i)
        check(s.client_reads[i] == expected[2 * i] && s.client_writes[i] == expected[2 * i + 1],
              "同 bank 来源轮询顺序错误");
    }
    b.edge(true);
    check(part.idle() && !part.statistics().writes && !part.statistics().reads,
          "复位未清空候选和在途响应");
  }
}
void parallel(Bench& b, bool split) {
  auto h = b.tm.allocate(512, 1);
  for (std::size_t i = 0; i < 4; ++i) {
    auto& p = b.tm.partitions[i].ports[0];
    for (std::size_t lane = i * 32; lane < (i + 1) * 32; ++lane) {
      auto x = req(h, lane, 1, static_cast<std::uint32_t>(lane + 1));
      check(p.writes.send(x) && p.reads.send(req(h, lane, 2)), "并行请求失败");
    }
  }
  b.edge();
  b.edge();
  for (auto& part : b.tm.partitions) {
    auto s = part.statistics();
    check(s.reads + s.writes == (split ? 64 : 32), "分区端口峰值错误");
  }
  for (int i = 0; i < 6; ++i)
    b.edge();
  for (auto& part : b.tm.partitions) {
    auto&          p = part.ports[0];
    MemoryResponse r;
    for (int i = 0; i < 32; ++i)
      check(p.read_results.receive(r) && !r.value && p.write_results.receive(r), "数据丢失");
  }
  for (std::size_t id = 0; id < 4; ++id) {
    auto& p = b.tm.partitions[id].ports[1];
    for (std::size_t i = 0; i < 32; ++i)
      check(p.reads.send(req(h, id * 32 + i, 1)), "读请求丢失");
  }
  for (int i = 0; i < 5; ++i)
    b.edge();
  for (std::size_t id = 0; id < 4; ++id) {
    auto&          p = b.tm.partitions[id].ports[1];
    MemoryResponse r;
    for (int i = 0; i < 32; ++i)
      check(p.read_results.receive(r) && r.tag / 32 == id && r.value == r.tag + 1, "分区串数");
  }
  // 分区 0 两个客户持续争用一个 bank，其他三个分区仍可满速服务。
  const auto before = b.tm.partitions[0].statistics();
  for (std::size_t i = 0; i < 96; ++i) {
    for (auto& p : b.tm.partitions[0].ports)
      check(p.reads.send(req(h, (i % 8) * 4, i)), "冲突注入失败");
    for (std::size_t j = 1; j < 4; ++j)
      check(b.tm.partitions[j].ports[0].reads.send(req(h, 32 * j + i % 32, i)), "注入失败");
  }
  for (int i = 0; i < 10; ++i)
    b.edge();
  auto s = b.tm.partitions[0].statistics();
  check(s.bank_conflicts > before.bank_conflicts &&
            s.client_reads[0] - before.client_reads[0] == 5 &&
            s.client_reads[1] - before.client_reads[1] == 4,
        "同 bank 轮询失效");
  for (std::size_t j = 1; j < 4; ++j)
    check(b.tm.partitions[j].ports[0].read_results.available() == 96, "跨分区阻塞");
  for (int i = 0; i < 200; ++i)
    b.edge();
  for (auto& part : b.tm.partitions) {
    for (auto& p : part.ports) {
      MemoryResponse r;
      while (p.read_results.receive(r)) {}
    }
  }
  b.edge();
  for (auto& part : b.tm.partitions)
    check(part.idle(), "通道残留");
  b.tm.release(h);
}
}
int sc_main(int argc, char** argv) {
  try {
    std::string        mode = argc > 1 ? argv[1] : "timing";
    TensorMemoryConfig c;
    if (mode == "triple" || mode == "triple_split") {
      const bool split = mode == "triple_split";
      c.mode           = split ? BankPortMode::separate : BankPortMode::shared;
      c.tag_ack        = true;
      c.mapping        = TmemMapping::xor_lane;
      Bench b(c, 3, true);
      three_clients(b, split);
      return 0;
    }
    if (mode == "timing") {
      c.read_latency  = 2;
      c.write_latency = 3;
    }
    if (mode == "direction") {
      c.mode        = BankPortMode::shared;
      c.arbitration = TmemArbitration::direction;
      c.mapping     = TmemMapping::xor_lane;
      for (unsigned shift = 0; shift <= 4; ++shift) {
        c.xor_shift = shift;
        check(c.bank({35, 3}) == ((3U ^ (3U << shift)) % 32), "列移位映射错误");
      }
    }
    if (mode == "source" || mode == "source_split") {
      check_mapping();
      const bool split = mode == "source_split";
      c.mode           = split ? BankPortMode::separate : BankPortMode::shared;
      Bench bench(c, 3);
      source(bench, split);
      return 0;
    }
    if (mode == "shared")
      c.mode = BankPortMode::shared;
    if (mode == "limited") {
      c.mma_width = 8;
      c.tag_ack   = true;
    }
    Bench b(c);
    if (mode == "direction")
      direction(b);
    else if (mode == "timing")
      timing(b);
    else if (mode == "limited")
      limited(b);
    else
      parallel(b, c.mode == BankPortMode::separate);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
