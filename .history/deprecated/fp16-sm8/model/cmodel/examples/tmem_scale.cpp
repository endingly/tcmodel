// 单分区 C/D 带宽上界。用 32 × 256 个独立字回放一次 K16，不构造额外算术流水。
#include <algorithm>
#include <bitset>
#include <iostream>
#include <tcmodel/cmodel/tmem_warp.hpp>

namespace {
using namespace tcmodel;
constexpr unsigned words = 32 * 256, warm = 64;
void check(bool ok) {
  if (!ok)
    throw std::runtime_error("TMEM 扩展探针时序、地址或数据错误");
}
TensorMemoryConfig config(unsigned width, unsigned pending) {
  auto c      = TensorMemoryConfig::blackwell();
  c.mma_width = width;
  c.pending   = pending;
  return c;
}
struct Probe : sc_core::sc_module {
  sc_core::sc_signal<bool>    clk, reset;
  TensorMemory                tm;
  TmemWarpPort                warp;
  const unsigned              width, depth, peer;
  TmemAllocation              h, other;
  const TmemLayout            layout{0, 0, 32, 256};
  std::vector<Fp32Bits>       initial, expected, regs;
  std::array<unsigned, words> requested{};
  std::bitset<words>          read, confirmed;
  unsigned t{}, sent{}, written{}, ack{}, max_age{}, late{}, miss{}, blocked_c{}, blocked_d{},
      peer_sent{}, peer_done{}, peer_service{}, peak_queue{}, read_span{}, write_span{};
  SC_HAS_PROCESS(Probe);
  Probe(sc_core::sc_module_name name, unsigned w, unsigned pending, unsigned traffic)
      : sc_module(name),
        tm("tm", config(w, pending)),
        warp("warp", tm.partitions[0]),
        width(w),
        depth(pending),
        peer(traffic),
        initial(words),
        expected(words),
        regs(512, traffic == 2 ? 0x44123456u : 0u) {
    tm.clk(clk);
    tm.reset(reset);
    warp.clk(clk);
    warp.reset(reset);
    SC_METHOD(tick);
    sensitive << clk.posedge_event();
    dont_initialize();
    for (unsigned i = 0; i < words; ++i) {
      initial[index(i)]  = 0x3f000000u + i;
      expected[index(i)] = 0x41000000u + i;
    }
  }
  // 一批四行两列。连续 8 批恰好覆盖 32 行，下一组平移两列。
  static unsigned index(unsigned i) { return (i % 64 / 2) * 256 + (i / 64) * 2 + i % 2; }
  void tick() {
    if (reset.read())
      return;
    auto& port = tm.partitions[0].ports[0];
    if (peer && !ack && warp.requests.free()) {
      check(warp.requests.send(
          {other, {0, 0, 16}, peer == 2 ? regs : std::vector<Fp32Bits>{}, peer_sent++}));
    }
    WarpCompletion done;
    if (warp.results.receive(done))
      check(done.tag == peer_done++ && (peer == 2 ? done.data.empty() : done.data == regs));
    if (t >= warm && sent < words) {
      if (port.reads.free() >= width) {
        for (unsigned i = 0; i < width; ++i) {
          auto tag       = sent++;
          requested[tag] = t;
          check(port.reads.send({tag, layout.address(h, index(tag)).encode(), 0, h}));
        }
      } else
        ++blocked_c;
    }
    // 理想的 D 到达时刻为读请求后 11 拍。若 C 已迟到，则等整组返回再发送。
    if (written < sent && t >= requested[written] + 11) {
      bool ready = port.writes.free() >= width;
      for (unsigned i = 0; i < width; ++i)
        ready &= read[written + i];
      if (ready) {
        for (unsigned i = 0; i < width; ++i) {
          auto tag = written++;
          check(port.writes.send(
              {tag, layout.address(h, index(tag)).encode(), expected[index(tag)], h}));
        }
      } else
        ++blocked_d;
    }
    MemoryResponse r;
    for (unsigned i = 0; i < width && port.read_results.receive(r); ++i) {
      const auto tag = r.tag;
      check(tag < sent && !read[tag] && r.address == layout.address(h, index(tag)).encode() &&
            r.value == initial[index(tag)]);
      read.set(tag);
      const auto age = t - requested[tag];
      check(age >= 5);
      max_age = std::max(max_age, age);
      late += age > 5;
      miss += age > 6;  // 收到后下一拍可读，+7 为读点。
    }
    for (unsigned i = 0; i < width && port.write_results.receive(r); ++i) {
      check(r.tag < written && !confirmed[r.tag] && !r.address && !r.value);
      confirmed.set(r.tag);
      if (confirmed.all())
        ack = t - warm + 1;
    }
    ++t;
  }
  void cycle() {
    clk = false;
    sc_core::sc_start(1, sc_core::SC_NS);
    clk = true;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void run() {
    reset = true;
    cycle();
    reset = false;
    h     = tm.allocate(256, 1);
    other = tm.reserve(2);
    tm.initialize(h, layout, initial);
    auto&            part    = tm.partitions[0];
    unsigned         first_r = 0, first_w = 0;
    MemoryStatistics prev = part.statistics();
    while (!ack || peer_sent != peer_done) {
      check(t < 5000);
      cycle();
      auto s = part.statistics();
      if (s.client_reads[0] != prev.client_reads[0]) {
        if (!first_r)
          first_r = t;
        read_span = t - first_r + 1;
      }
      if (s.client_writes[0] != prev.client_writes[0]) {
        if (!first_w)
          first_w = t;
        write_span = t - first_w + 1;
      }
      // 在同方向 MMA 首次至最后一次授权的窗口内统计 warp 获得的物理服务。
      if (peer == 1 && first_r && prev.client_reads[0] < words)
        peer_service += s.client_reads[1] - prev.client_reads[1];
      if (peer == 2 && first_w && prev.client_writes[0] < words)
        peer_service += s.client_writes[1] - prev.client_writes[1];
      peak_queue = std::max(peak_queue, static_cast<unsigned>(s.peak_pending_writes));
      prev       = std::move(s);
    }
    check(read.all() && confirmed.all() && part.idle() && tm.snapshot(h, layout) == expected &&
          prev.client_reads[0] == words && prev.client_writes[0] == words &&
          prev.client_reads[1] + prev.client_writes[1] == 512 * peer_sent);
    if (peer == 2)
      check(tm.snapshot(other, {0, 0, 32, 16}) == regs);
    if (!peer && depth >= 3 * width)
      check(read_span == words / width && write_span == words / width && !late);
    std::cout << width << ',' << depth << ',' << peer << ',' << read_span << ',' << write_span
              << ',' << ack << ',' << max_age << ',' << late << ',' << miss << ',' << blocked_c
              << ',' << blocked_d << ',' << peak_queue << ',' << peer_service << '\n';
    tm.release(h);
    tm.release(other);
  }
};
}
int sc_main(int, char**) {
  try {
    std::vector<std::unique_ptr<Probe>> probes;
    for (unsigned w : {16u, 32u, 64u})
      for (unsigned d : {128u, 192u, 256u})
        for (unsigned peer : {0u, 1u, 2u})
          probes.push_back(
              std::make_unique<Probe>(sc_core::sc_gen_unique_name("probe"), w, d, peer));
    std::cout << "width,pending,peer,read_span,write_span,ack,max_age,late5,miss7,c_hold,d_hold,"
                 "peak_pending_d,peer_words\n";
    for (auto& p : probes)
      p->run();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
