#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
#include <tcmodel/cmodel/sm/tc_sm_datapath.hpp>
#include <tcmodel/cmodel/tc_frontend/tc_frontend.hpp>
#include "../../src/pipeline_links.hpp"

namespace {
using namespace tcmodel;

void check(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}

// 独立于地址生成器打包。每八个 32 B 行中，后四行交换前后两个 16 B 半行。
template <class Value>
std::vector<std::uint32_t> sw32(unsigned lines, Value value) {
  std::vector<std::uint32_t> words(lines * 8);
  for (unsigned i = 0; i < lines; ++i)
    for (unsigned k = 0; k < 16; ++k) {
      unsigned element = i % 8 < 4 ? k : (k + 8) % 16;
      words[i * 8 + element / 2] |= std::uint32_t{value(i, k)} << (16 * (element % 2));
    }
  return words;
}

struct Bench : sc_core::sc_module {
  sc_core::sc_signal<bool>       clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>   pause;
  sc_core::sc_signal<TcCommand>  input;
  sc_core::sc_signal<TcResponse> output;
  BankedMemory                   smem{"smem", BankedMemoryConfig{.clients = 2}};
  detail::MemoryLinks            side{"side", 128};
  TensorMemory                   tmem{"tmem"};
  TcSmDatapath                   data{"data", smem, tmem};
  TcFrontend                     frontend{"frontend"};
  std::uint64_t                  tag{1ull << 40};

  explicit Bench(sc_core::sc_module_name name) : sc_module(name) {
    side.bind(smem, 1);
    smem.clk(clk);
    smem.reset(reset);
    tmem.clk(clk);
    tmem.reset(reset);
    frontend.clk(clk);
    frontend.reset(reset);
    frontend.execution(data);
    frontend.in_valid(iv);
    frontend.in_ready(ir);
    frontend.out_valid(ov);
    frontend.out_ready(ready);
    frontend.input(input);
    frontend.output(output);
    frontend.pause(pause);
  }

  void edge(bool up) {
    clk = up;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void cycle() {
    edge(false);
    edge(true);
  }

  void submit(const TcInstruction& raw, TcDecodeStatus expected, unsigned m, unsigned n) {
    const auto                      before = smem.statistics();
    std::array<MemoryStatistics, 4> parts;
    for (unsigned p = 0; p < 4; ++p)
      parts[p] = tmem.partitions[p].statistics();
    input = TcCommand{raw, ++tag};
    iv    = true;
    edge(false);
    check(ir.read(), "原始指令未就绪");
    edge(true);
    iv    = false;
    input = TcCommand{};
    for (unsigned t = 0; !ov.read(); ++t) {
      // 先让撤回的 valid 和新描述符生效。窗口仍有空间时 ready 可以保持有效。
      edge(false);
      check(t < 1000 && !(iv.read() && ir.read()), "原始指令超时或重复接收");
      edge(true);
    }
    for (unsigned t = 0; t < 5; ++t) {
      check(ov.read() && !ir.read() && output.read() == TcResponse{tag, expected},
            "响应停收时状态、标签或握手变化");
      cycle();
    }
    ready = true;
    cycle();
    ready = false;
    check(!ov.read(), "响应未正常退休");

    const bool run   = expected == TcDecodeStatus::executable;
    const auto after = smem.statistics();
    check(after.reads - before.reads == (run ? (m + n) * 8 : 0) && after.writes == before.writes &&
              after.allocated_bytes == before.allocated_bytes,
          "原始指令 SMEM 流量或分配错误");
    for (unsigned p = 0; p < 4; ++p) {
      const auto s = tmem.partitions[p].statistics();
      unsigned   d = run ? m * n / 4 : 0;
      check(s.reads - parts[p].reads == (raw.enable_input_d ? d : 0) &&
                s.writes - parts[p].writes == d && tmem.partitions[p].idle(),
            "原始指令 TMEM 读写范围或确认错误");
    }
  }

  void run(unsigned m, unsigned n) {
    reset = true;
    cycle();
    reset = false;
    cycle();

    // 两个独立的非零、非相邻描述符基址。B 使用 SMEM 地址最高位。
    constexpr unsigned a_base = 256, b_base = 192 * 1024;
    auto               arena = smem.allocate(b_base + 32 * n);
    check(arena == 0, "SMEM 测试分配错误");
    std::mt19937 rng(20261217 + m + n);
    auto         sample = [&]() {
      return static_cast<Fp16Bits>((rng() & 0x8000) | (rng() % 0x4800));
    };
    std::vector<Fp16Bits> a(m * 16), b(16 * n);
    std::generate(a.begin(), a.end(), sample);
    std::generate(b.begin(), b.end(), sample);
    smem.initialize(a_base, sw32(m, [&](unsigned row, unsigned k) { return a[row * 16 + k]; }));
    smem.initialize(b_base, sw32(n, [&](unsigned col, unsigned k) { return b[k * n + col]; }));

    const auto         guard  = tmem.allocate(32, 1);
    const auto         h      = tmem.allocate(256, 2);
    constexpr unsigned offset = 6;
    check(h.base != 0 && offset + n <= h.columns, "TMEM 测试分配错误");
    data.set_allocation(h);
    const TmemLayout      all{0, 0, 128, h.columns};
    std::vector<Fp32Bits> ref(128 * h.columns, 0x3f812345u);
    tmem.initialize(h, all, ref);
    auto position = [&](unsigned i) {
      unsigned row  = i / n;
      unsigned lane = m == 64 ? (row / 16) * 32 + row % 16 : row;
      return lane * h.columns + offset + i % n;
    };
    auto raw = make_fp16_ss(m, n, a_base, b_base, {0, h.base + offset}, false);
    // 同一组分配连续三条，后两条使用完全相同的输入描述符，读回上一条 D。
    for (bool load : {false, true, true}) {
      raw.enable_input_d = load;
      std::vector<Fp32Bits> c;
      if (load)
        for (unsigned i = 0; i < m * n; ++i)
          c.push_back(ref[position(i)]);
      const auto d = evaluate_fp16_sm(
          {m, n, 16}, a, b, c, load ? AccumulatorMode::accumulate : AccumulatorMode::overwrite);
      for (unsigned i = 0; i < m * n; ++i)
        ref[position(i)] = d[i];
      submit(raw, TcDecodeStatus::executable, m, n);
      check(tmem.snapshot(h, all) == ref, "SW32、FP32 位结果或未选 lane/列错误");
    }
    auto bad = raw;
    bad.a |= 1ull << 14;  // SMEM 描述符保留位
    submit(bad, TcDecodeStatus::illegal, m, n);
    auto desc   = TcInstructionDescriptor::decode(raw.kind, raw.idesc);
    desc.a_type = desc.b_type = TcType::bf16;
    raw.idesc                 = desc.encode();
#ifdef TCMODEL_TC_EARLY12
    raw.disable_output_lane[0] = 1;
#endif
    submit(raw, TcDecodeStatus::unsupported, m, n);
    check(tmem.snapshot(h, all) == ref, "拒绝或不支持的指令改写了 TMEM");
    tmem.release(h);
    bool stale = false;
    try {
      data.set_allocation(h);
    } catch (const std::invalid_argument&) {
      stale = true;
    }
    check(stale, "接受了已释放的 TMEM 句柄");
    tmem.release(guard);
    check(smem.contains(b_base, n * 32) && !smem.contains(b_base, n * 32 + 4), "SMEM 跨界检查错误");
    smem.release(arena);
    check(!smem.contains(a_base, m * 32), "释放后仍可绑定 SMEM");
  }
};
}

int sc_main(int, char**) {
  try {
    Bench bench("bench");
    bench.run(64, 24);
    bench.run(128, 248);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
