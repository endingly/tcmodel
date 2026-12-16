// 使用已安装的公共接口也可构建。向主线发送完整矩阵，并用独立 K16 参考逐项核对。
#include <algorithm>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <tcmodel/cmodel/fp16_pipeline.hpp>

namespace {
using namespace tcmodel;
void require(bool ok, const char* what) {
  if (!ok)
    throw std::runtime_error(what);
}
MmaRequest request(Shape shape, bool load, unsigned seed = 2026) {
  MmaRequest r;
  r.shape              = shape;
  r.tag                = 7;  // 有意连续复用外部标记。
  r.mode               = load ? AccumulatorMode::accumulate : AccumulatorMode::overwrite;
  const auto [m, n, k] = shape;
  std::mt19937 rng(seed);
  auto         value = [&]() {
    return static_cast<Fp16Bits>((rng() & 0x8000u) | (rng() % 0x5000u));
  };
  r.a.resize(m * k);
  r.b.resize(k * n);
  std::generate(r.a.begin(), r.a.end(), value);
  std::generate(r.b.begin(), r.b.end(), value);
  if (load) {
    r.c.resize(m * n);
    for (auto& c : r.c)
      c = 0xbf000000u + (rng() & 0x007fffffu);
  }
  return r;
}

// 固定按 8×8 切参考，与被测 16×16 的面板次序无关。
MmaResponse reference(const MmaRequest& r) {
  const auto [m, n, k] = r.shape;
  MmaResponse               result{r.shape, std::vector<Fp32Bits>(m * n), r.tag};
  std::array<Fp16Bits, 128> a, b;
  for (std::size_t i = 0; i < m; i += 8)
    for (std::size_t j = 0; j < n; j += 8) {
      std::vector<Fp32Bits> c;
      if (!r.c.empty())
        for (unsigned row = 0; row < 8; ++row)
          std::copy_n(r.c.begin() + (i + row) * n + j, 8, std::back_inserter(c));
      for (std::size_t u = 0; u < k; u += 16) {
        for (unsigned row = 0; row < 8; ++row)
          std::copy_n(r.a.begin() + (i + row) * k + u, 16, a.begin() + row * 16);
        for (unsigned v = 0; v < 16; ++v)
          std::copy_n(r.b.begin() + (u + v) * n + j, 8, b.begin() + v * 8);
        c = evaluate_mma(a, b, c, {{8, 8, 16}, 8, {}, {DpReduction::deferred, 4}},
                         u ? AccumulatorMode::accumulate : r.mode)
                .structural;
      }
      for (unsigned row = 0; row < 8; ++row)
        std::copy_n(c.begin() + row * 8, 8, result.d.begin() + (i + row) * n + j);
    }
  return result;
}

struct Bench {
  sc_core::sc_signal<bool>        clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<MmaRequest>  input;
  sc_core::sc_signal<MmaResponse> output;
  Fp16Pipeline&                   pipe;
  unsigned                        latency;
  Bench(Fp16Pipeline& dut, unsigned cycles) : pipe(dut), latency(cycles) {
    pipe.clk(clk);
    pipe.reset(reset);
    pipe.in_valid(iv);
    pipe.in_ready(ir);
    pipe.input(input);
    pipe.out_valid(ov);
    pipe.out_ready(ready);
    pipe.output(output);
  }
  void low() {
    clk = false;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void high() {
    clk = true;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void clear() {
    reset = true;
    iv    = false;
    ready = false;
    low();
    require(!ov.read() && !ir.read(), "复位未屏蔽握手");
    high();
    const auto s = pipe.statistics();
    require(!s.accepted && !s.results && !s.smem_words && !s.tmem_writes, "复位未清空");
    reset = false;
  }
  void accept(const MmaRequest& r) {
    input = r;
    iv    = true;
    low();
    require(ir.read() && !ov.read(), "空流水未接收");
    high();
    iv = false;
  }
  void run(const MmaRequest& r, unsigned stalls = 0, bool abort = false,
           const MmaRequest* next = nullptr) {
    const auto ref = reference(r);
    const auto old = pipe.statistics();
    ready          = false;
    accept(r);
    // 如果有下一请求，从本作业执行期间起保持到下一次 accept。
    if (next) {
      input = *next;
      iv    = true;
    }
    const auto [m, n, k] = r.shape;
    const auto batches   = m * n * k / 128;
    for (unsigned wait = 0;; ++wait) {
      require(wait < 1000 + 8 * batches, "写确认超时");
      low();
      require(!ir.read(), "同一时刻接受多个作业");
      if (ov.read())
        break;
      high();
    }
    for (unsigned i = 0; i < stalls; ++i) {
      require(ov.read() && !ir.read() && output.read() == ref, "反压改变结果或标签");
      high();
      low();
    }
    require(output.read() == ref, "FP32 结果或响应身份错误");
    if (abort) {
      clear();
      return;
    }
    ready = true;
    low();
    require(ov.read() && !ir.read() && output.read() == ref, "响应未保持到握手");
    high();
    if (next) {
      low();
      require(ir.read() && !ov.read() && iv.read() && input.read() == *next,
              "挂起请求未在退休后放行");
    }
    const auto s  = pipe.statistics();
    const auto mt = (m + 15) / 16, nt = (n + 15) / 16;
    const auto words = (m * nt + n * mt) * k / 2;
    require(s.accepted == old.accepted + 1 && s.retired == old.retired + 1 &&
                s.tiles == old.tiles + mt * nt && s.batches == old.batches + batches &&
                s.results == s.batches && s.response_stalls == old.response_stalls + stalls &&
                s.smem_words == old.smem_words + words &&
                s.tmem_reads == old.tmem_reads + r.c.size() &&
                s.tmem_writes == old.tmem_writes + m * n &&
                s.a_vectors - old.a_vectors == m * nt * k / 16 &&
                s.b_vectors - old.b_vectors == 2 * batches,
            "事务计数不符");
    require(s.last_result == s.last_issue + latency && s.last_commit > s.last_result &&
                s.last_ack == s.last_commit + 1 && s.retire_cycle == s.last_ack + 1 + stalls,
            "末批时序错误");
    const auto ticks = s.last_ack - s.accept_cycle;
    if (m == 16 && n == 16 && k == 4096)
      require(ticks == (r.c.empty() ? 8222u : 8235u) + latency, "长链主线偏离实验时序");
    std::cout << m << ',' << n << ',' << k << ',' << (r.c.empty() ? "overwrite" : "load") << ','
              << batches << ',' << s.first_issue - s.accept_cycle << ','
              << s.last_issue - s.accept_cycle << ',' << ticks << ','
              << s.retire_cycle - s.accept_cycle << ',' << words * 4 << ',' << r.c.size() * 4 << ','
              << m * n * 4 << ','
              << 384.0 * static_cast<double>(batches) / static_cast<double>(ticks) << '\n';
  }
};
void test(Bench& b) {
  auto bad    = request({16, 16, 16}, false);
  auto reject = [&](auto change) {
    auto x = bad;
    change(x);
    require(!Fp16Pipeline::legal(x), "未拒绝非法请求");
    b.input = x;
    b.iv    = false;
    b.low();
    require(!b.ir.read(), "非法请求就绪");
  };
  reject([](auto& r) { r.a_source = OperandSource::tmem; });
  reject([](auto& r) { r.a_source = OperandSource::copy_to_tmem; });
  reject([](auto& r) { r.steps = 2; });
  reject([](auto& r) { r.step = 1; });
  reject([](auto& r) { r.shape.k = std::size_t(-16); });
  reject([](auto& r) { r.shape.n = 7; });
  reject([](auto& r) { r.shape.m = 0; });
  reject([](auto& r) { r.shape.k = 15; });
  reject([](auto& r) { r.a.pop_back(); });
  reject([](auto& r) { r.c = {0}; });
  reject([](auto& r) { r.mode = AccumulatorMode::accumulate; });
  require(!Fp16Pipeline::legal(request({32, 32, 2064}, false)), "超过 SMEM 容量");
  for (unsigned edges : {2u, 38u, 55u}) {
    b.accept(bad);
    for (unsigned i = 0; i < edges; ++i) {
      b.low();
      b.high();
    }
    b.clear();
  }
  b.run(request({8, 8, 128}, true), 6, true);
  auto special = request({24, 24, 16}, true);
  std::fill_n(special.a.begin(), 16, 0);
  special.a[0] = special.b[0] = 0x3c00;
  special.a[1]                = 1;
  special.b[24]               = 0x2c00;
  special.c[0]                = 0xbf800000;
  special.a[16]               = 0x7c00;
  special.b[1]                = 0;
  special.a[32]               = 0x7e01;
  special.a[48]               = 0xfc00;
  b.run(special, 11);
  for (unsigned m : {8u, 16u, 24u, 32u})
    for (unsigned n : {8u, 16u, 24u, 32u})
      for (bool load : {false, true})
        b.run(request({m, n, 48}, load), 2);
  const auto pending = request({16, 16, 4096}, false, 123);
  b.run(request({16, 16, 4096}, true), 9, false, &pending);
  b.run(pending);
  b.run(request({32, 32, 2048}, false));
}
}
int sc_main(int argc, char** argv) {
  try {
    bool testing = false, baseline = false;
    for (int i = 1; i < argc; ++i) {
      const std::string_view option = argv[i];
      if (option == "--test")
        testing = true;
      else if (option == "--baseline")
        baseline = true;
      else
        throw std::invalid_argument("fp16_study [--test] [--baseline]");
    }
    std::optional<Fp16Pipeline> pipe;
    if (baseline)
      pipe.emplace("fp16", Fp16Finalization::baseline);
    else
      pipe.emplace("fp16");
    Bench b(*pipe, baseline ? 10 : 8);
    b.clear();
    std::cout << "m,n,k,initial,batches,first_issue,last_issue,ack_cycles,retire_cycles,smem_B,"
                 "tmem_read_B,tmem_write_B,ack_GFLOPs\n";
    if (testing)
      test(b);
    else {
      for (unsigned k : {16u, 128u, 4096u})
        for (bool load : {false, true})
          b.run(request({16, 16, k}, load));
      b.run(request({32, 32, 2048}, false));
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
