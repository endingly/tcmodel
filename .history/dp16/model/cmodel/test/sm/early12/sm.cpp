#include <algorithm>
#include <iostream>
#include <tcmodel/cmodel/sm/tc_sm_datapath.hpp>
#include <tcmodel/fmodel/tensor_core/dp16/tc_dot.hpp>

namespace {
using namespace tcmodel;
using Words = std::vector<std::uint32_t>;

void check(bool ok, const char* why) {
  if (!ok)
    throw std::logic_error(why);
}

Words read_words(unsigned count) {
  Words w(count);
  for (auto& x : w)
    check(bool(std::cin >> x), "incomplete input");
  return w;
}

// 按逻辑元素独立装箱。SW32 每块的后四行交换两个 16B 半行。
Words pack(const Words& w, unsigned k) {
  const unsigned slots = k / 8;
  Words          out(w.size() / slots);
  for (unsigned i = 0; i < w.size(); ++i) {
    unsigned at = i / slots;
    if ((i / k) & 4)
      at ^= 4;
    out[at] |= w[i] << ((i % slots) * (32 / slots));
  }
  return out;
}

void decoder_limits() {
  auto raw = make_fp16_ss(128, 64, 0, 4096, {0, 0}, true);
  auto d   = TcInstructionDescriptor::decode(raw.kind, raw.idesc);
  d.kind = raw.kind = TcKind::tf32;
  d.a_type = d.b_type = TcType::tf32;
  raw.idesc           = d.encode();
  using enum TcDecodeStatus;
  check(decode_tc_instruction(raw).status == unsupported &&
            decode_tc_early12(raw).status == executable,
        "execution profiles confused");
  for (unsigned i = 0; i < 7; ++i) {
    auto bad = raw;
    switch (i) {
      case 0:
        bad.a = make_sw32(fp16_smem_bytes - 256).encode();
        break;
      case 1:
        bad.b = make_sw32(fp16_smem_bytes - 256).encode();
        break;
      case 2:
        bad.disable_output_lane[2] = 1;
        break;
      case 3:
        bad.collector = TcCollector::fill;
        break;
      case 4:
        bad.d = 1;
        break;
      case 5:
        bad.idesc |= 1 << 15;
        break;
      default:
        d.kind = bad.kind = TcKind::mxf8f6f4;
        d.a_type = d.b_type = TcType::e4m3;
        d.scale_type        = TcScaleType::ue8m0;
        bad.idesc           = d.encode();
        bad.disable_count   = 0;
        bad.scale_a         = 0;
        bad.scale_b         = 1;
    }
    check(decode_tc_early12(bad).status == (i < 2 || i == 5 ? illegal : unsupported), "execution gate");
  }
}

struct Path : TcSmDatapath {
  using TcSmDatapath::TcSmDatapath;
  unsigned windows{}, issued{}, loads{}, results{}, same_row{};
  void begin(const TcWork& w) override {
    ++windows;
    TcSmDatapath::begin(w);
  }
  void apply(const TcCycle& c) override {
    for (const auto& a : c.parts) {
      issued += a.fire;
      loads += bool(a.c_return);
      results += bool(a.stages[11]);
      if (a.c_return && a.c_read && *a.c_return == *a.c_read + 2)
        ++same_row;
    }
    TcSmDatapath::apply(c);
  }
};

struct Bench : sc_core::sc_module {
  sc_core::sc_signal<bool>       clk, reset, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>   pause;
  sc_core::sc_signal<TcCommand>  input;
  sc_core::sc_signal<TcResponse> output;
  BankedMemory                   sm{"sm"};
  TensorMemory                   tm{"tm"};
  Path                           path{"data", sm, tm};
  TcFrontend                     frontend{"frontend", 4};
  explicit Bench(sc_core::sc_module_name name) : sc_module(name) {
    sm.clk(clk);
    sm.reset(reset);
    tm.clk(clk);
    tm.reset(reset);
    frontend.clk(clk);
    frontend.reset(reset);
    frontend.in_valid(iv);
    frontend.in_ready(ir);
    frontend.out_valid(ov);
    frontend.out_ready(ready);
    frontend.input(input);
    frontend.output(output);
    frontend.pause(pause);
    frontend.execution(path);
  }
  void edge(bool high) {
    clk = high;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void run(unsigned m, unsigned n, unsigned steps, bool stalls) {
    reset = true;
    iv = ready = false;
    pause      = 0;
    edge(false);
    edge(true);
    reset = false;
    edge(false);
    path.windows = path.issued = path.loads = path.results = path.same_row = 0;
    check(sm.allocate(fp16_smem_bytes) == 0, "SMEM");
    const auto h = tm.allocate(256, 1);
    path.set_allocation(h);
    const TmemLayout all{0, 0, 128, h.columns};
    auto             place = [&](unsigned i) {
      unsigned row = i / n;
      if (m == 64)
        row = (row / 16) * 32 + row % 16;
      return row * h.columns + i % n;
    };
    auto  ref = read_words(m * n);
    Words image(128 * h.columns, 0xa55a1234);
    for (unsigned i = 0; i < m * n; ++i)
      image[place(i)] = ref[i];
    tm.initialize(h, all, image);
    std::vector<TcCommand> ops;
    unsigned               loads = 0;
    for (unsigned s = 0; s < steps; ++s) {
      unsigned kind, x, y, z, flags, shift, load;
      check(bool(std::cin >> kind >> x >> y >> z >> flags >> shift >> load), "format");
      TcInstructionDescriptor desc{TcKind(kind), TcType(x), TcType(y), TcType(z), m, n};
      desc.negate_a     = flags & 1;
      desc.negate_b     = flags & 2;
      desc.saturate     = flags & 4;
      const unsigned k  = desc.k();
      const unsigned a0 = s * 4096, b0 = 131072 + s * 8192;
      auto           raw = make_fp16_ss(m, n, a0, b0, {0, h.base}, load);
      raw.kind           = desc.kind;
      raw.idesc          = desc.encode();
      if (shift)
        raw.scale_input_d = shift;
      check(decode_tc_early12(raw).status == TcDecodeStatus::executable, "unexpected rejection");
      ops.push_back({raw, 0x100000100ULL + s});
      loads += load;
      auto a = read_words(m * k), b = read_words(n * k);
      sm.initialize(a0, pack(a, k));
      sm.initialize(b0, pack(b, k));
      for (unsigned i = 0; i < m * n; ++i) {
        TcDotOperands op{std::span(a).subspan((i / n) * k, k),
                         std::span(b).subspan((i % n) * k, k)};
        if (load)
          op.c = desc.d_type == TcType::f16 ? ref[i] & 65535 : ref[i];
        op.scale_input_d = raw.scale_input_d;
        auto result      = evaluate_tc_dot(desc, op);
        ref[i]           = result.fp16_baseline.value_or(result.reference);
      }
    }
    unsigned sent = 0, done = 0;
    for (unsigned t = 0; done < steps; ++t) {
      check(t < 10000, "timeout");
      iv    = sent < steps;
      input = sent < steps ? ops[sent] : TcCommand{};
      ready = !stalls || t % 19 >= 7;
      pause =
          stalls
              ? ((t < 83 ? 16u : 0u) | (t % 7 == 3 ? 1u << 5 : 0u) | (t % 29 < 8 ? 8u << 10 : 0u))
              : 0;
      edge(false);
      const bool push = iv.read() && ir.read();
      if (ov.read()) {
        check(done < sent && output.read() == TcResponse{ops[done].tag, TcDecodeStatus::executable},
              "response tag/status");
        done += ready.read();
      }
      sent += push;
      edge(true);
    }
    check(
        path.issued == steps * n * 2 && path.results == path.issued && path.loads == loads * n * 2,
        "batch conservation");
    check(sm.statistics().reads == steps * (m + n) * 8, "SW32 flow");
    for (auto& p : tm.partitions)
      check(p.statistics().reads == loads * m * n / 4 &&
                p.statistics().writes == steps * m * n / 4 && p.idle(),
            "TMEM flow");
    const auto  actual = tm.snapshot(h, all);
    const auto& stats  = path.counters();
    std::cout << path.windows << ' ' << path.same_row << ' ' << stats.instructions.front().first
              << ' ' << stats.instructions.back().last << ' ' << stats.instructions.back().ack
              << ' ' << stats.max_full_run;
    for (unsigned i = 0; i < m * n; ++i) {
      const auto word = actual[place(i)];
      image[place(i)] = word;
      std::cout << ' ' << word << ' ' << ref[i];
    }
    check(image == actual, "unselected lane or column modified");
    std::cout << '\n';
  }
};
}

int sc_main(int, char**) {
  try {
    decoder_limits();
    Bench    bench("bench");
    unsigned m, n, steps, stalls;
    while (std::cin >> m >> n >> steps >> stalls)
      bench.run(m, n, steps, stalls);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
