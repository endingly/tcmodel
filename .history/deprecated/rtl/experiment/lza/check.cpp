#include <bit>
#include <iostream>
#include <map>
#include <random>
#include <string_view>
#include <tuple>
#include "Vprobe.h"
#include "resident_run.hpp"

namespace {
using namespace tcmodel;
using namespace tcmodel::resident;
using Bits                 = __uint128_t;
constexpr Bits        mask = (Bits{1} << 85) - 1, sign = Bits{1} << 84;
constexpr unsigned    delay[] = {4, 3, 2, 3, 2, 2};
constexpr const char* names[] = {"base", "A", "C", "old7", "old6", "direct_no_lza"};
struct Six {
  Bits     row[6]{};
  unsigned flags{};
};
struct Expected {
  Bits        total{};
  PartialBits root{};
  unsigned    pos{};
  bool        valid{};
};
Expected expected(const Six& in) {
  Bits total = 0;
  for (auto x : in.row)
    total += x;
  total &= mask;
  auto     mag = total & sign ? -total & mask : total;
  unsigned top = 0;
  while (mag >> 1) {
    mag >>= 1;
    ++top;
  }
  auto hi = static_cast<unsigned>(total >> 64);
  if (total & sign)
    hi |= 0x600000;
  CarrySavePair f{};
  f.nan          = in.flags & 8;
  f.pos_inf      = in.flags & 4;
  f.neg_inf      = in.flags & 2;
  f.all_neg_zero = in.flags & 1;
  return {total, round_csa87({static_cast<std::uint64_t>(total), hi}, f), top, true};
}
struct Counters {
  std::uint64_t roots{}, zero{}, special{}, delta[2][3]{};
  using Key = std::tuple<unsigned, unsigned, unsigned>;
  std::map<Key, std::uint64_t> hist;
  bool                         collect{};
  void count(const Expected& e, unsigned predicted, unsigned flags) {
    ++roots;
    if (flags)
      ++special;
    else if (!e.total)
      ++zero;
    else {
      const int correction = int(e.pos) - int(predicted);
      check(std::abs(correction) <= 1, "prediction exceeded one bit");
      ++delta[!!(e.total & sign)][correction + 1];
      if (collect)
        ++hist[{!!(e.total & sign), predicted, e.pos}];
    }
  }
};
struct Lane {
  Vprobe                  rtl;
  std::array<Expected, 5> history{};
  unsigned                flags[5]{};
  unsigned                last_raw{};
  PredictedSum            native{};
  Counters                counts;
  std::uint64_t           flips[6]{}, intervals{};
  std::uint32_t           last[6][11]{};
  bool                    full{};
  void clock(const Six* input, bool reset = false) {
    for (unsigned i = 4; i > 0; --i) {
      history[i] = history[i - 1];
      flags[i]   = flags[i - 1];
    }
    history[0] = input ? expected(*input) : Expected{};
    flags[0]   = input ? input->flags : 0;
    if (reset)
      history = {};
    rtl.clk      = 0;
    rtl.reset    = reset;
    rtl.in_valid = input != nullptr;
    rtl.flags    = flags[0];
    for (unsigned i = 0; i < 16; ++i)
      rtl.six[i] = 0;
    if (input)
      for (unsigned i = 0; i < 6; ++i) {
        const auto word = (input->row[i] & mask) << (85 * i % 32);
        for (unsigned j = 0; j < 4 && 85 * i / 32 + j < 16; ++j)
          rtl.six[85 * i / 32 + j] |= static_cast<unsigned>(word >> (32 * j));
      }
    rtl.eval();
    rtl.clk = 1;
    rtl.eval();
    for (unsigned k = 0; k < 6; ++k) {
      const auto& e = history[delay[k]];
      check(bool(rtl.ready & (1u << k)) == e.valid, "valid shifted to wrong stage");
      if (e.valid)
        check(e.root == rtl.root[k], "36-bit root mismatch");
    }
    for (unsigned i : {1u, 2u}) {
      const auto& e = history[i];
      if (!e.valid)
        continue;
      const auto& w      = i == 1 ? rtl.total_c : rtl.total_a;
      const auto  actual = i == 1 ? rtl.corrected_c : rtl.corrected_a;
      check((Bits{w[0]} | (Bits{w[1]} << 32) | (Bits{w[2]} << 64)) == e.total,
            "85-bit CPA mismatch");
      check(actual == e.pos, "corrected leading position mismatch");
      if (i == 2)
        check(rtl.raw_a == last_raw, "A and C differ before correction");
      else
        counts.count(e, rtl.raw_c, flags[i]);
      if (i == 1) {
        check(native.position == rtl.raw_c, "native/RTL prediction");
        check(native.sum.low == static_cast<std::uint64_t>(e.total) &&
                  native.sum.high == e.total >> 64,
              "native CPA");
        check(correct_and_round(native) == e.root, "native corrected root");
      }
    }
    if (input) {
      dp_detail::Register six{};
      for (unsigned i = 0; i < 6; ++i) {
        six.values[i] = static_cast<std::uint64_t>(input->row[i]);
        six.upper[i]  = static_cast<unsigned>(input->row[i] >> 64);
      }
      six.pair.nan          = input->flags & 8;
      six.pair.pos_inf      = input->flags & 4;
      six.pair.neg_inf      = input->flags & 2;
      six.pair.all_neg_zero = input->flags & 1;
      native                = compress_and_predict(six);
    }
    last_raw          = rtl.raw_c;
    const bool active = std::all_of(history.begin(), history.end(), [](auto e) { return e.valid; });
    if (active) {
      if (full)
        ++intervals;
      for (unsigned j = 0; j < 6; ++j)
        for (unsigned k = 0; k < 11; ++k) {
          auto bits = rtl.payload[j][k];
          if (full)
            flips[j] += std::popcount(last[j][k] ^ bits);
          last[j][k] = bits;
        }
    }
    full = active;
  }
};

void roots() {
  Lane lane;
  lane.clock(nullptr, true);
  lane.counts.collect = true;
  auto drive          = [&](Bits x, Bits y = 0, unsigned flags = 0) {
    Six in{{x & mask, y & mask}, flags};
    lane.clock(&in);
  };
  for (unsigned f = 0; f < 16; ++f)
    drive(0, 0, f);
  drive(1);
  drive(-2);
  drive(-33, 4);
  drive(sign);
  drive(mask);
  for (unsigned bit = 0; bit < 85; ++bit) {
    const Bits x = Bits{1} << bit;
    for (int d : {-1, 0, 1}) {
      drive(x + d);
      drive(-x + d);
      drive(x, -x + d);
      drive(mask, x + d);
      if (bit >= 28) {
        const Bits half = x >> 28;
        for (auto base : {x, x + 2 * half, 2 * x - 2 * half}) {
          drive(base + half + d);
          drive(-(base + half + d));
        }
      }
    }
  }
  std::mt19937_64 rng(20261216);
  for (unsigned j = 0; j < 100000; ++j) {
    Six in;
    for (auto& x : in.row)
      x = ((Bits{rng()} << 64) | rng()) & mask;
    if (j % 4 == 0) {
      Bits sum = 0;
      for (unsigned i = 0; i < 5; ++i)
        sum += in.row[i];
      in.row[5] = (-sum + (j % 12) / 4 - 1) & mask;
    }
    lane.clock(&in);
    if (j % 31 == 0)
      lane.clock(nullptr);
  }
  for (unsigned i = 0; i < 5; ++i)
    lane.clock(nullptr);
  // Drop nonempty arithmetic stages; all subsequent roots must belong to the new stream.
  const auto c = lane.counts;
  check(c.roots == 102067, "missing directed vectors");
  lane.counts.collect = false;
  for (unsigned i = 0; i < 4; ++i)
    drive(i + 3);
  lane.clock(nullptr, true);
  drive(sign);
  for (unsigned i = 0; i < 5; ++i)
    lane.clock(nullptr);

  check(c.delta[0][0] && c.delta[1][0] && c.delta[1][2], "missing correction directions");
  std::cout << "sign,predicted,real,correction,count\n";
  for (auto [key, n] : c.hist) {
    auto [s, p, t] = key;
    std::cout << s << ',' << p << ',' << t << ',' << int(t) - int(p) << ',' << n << '\n';
  }
  std::cout << "zero,,,," << c.zero << "\nflagged,,,," << c.special << '\n';
}

// Clock the real RTL with the six rows produced by the native S0..S3.
// The selected RTL root, never the oracle, feeds finish_partial and the local 1R1W array.
struct RtlArray {
  unsigned                kind;
  std::array<Lane, lanes> lane;
  struct Item {
    unsigned                               id;
    std::array<dp_detail::Register, lanes> dp;
  };
  std::array<std::optional<Item>, 3>     front{};
  std::array<std::optional<unsigned>, 5> id{};
  struct Entry {
    unsigned                       batch;
    std::array<PartialBits, lanes> roots;
    std::optional<Line>            c;
  };
  std::optional<Entry>                 entering;
  std::array<std::optional<Result>, 2> add{};
  std::array<Vector, 4>                held{};
  std::optional<Array>                 native;
  explicit RtlArray(unsigned k) : kind(k) {
    if (kind == 2)
      native.emplace(Fp16Finalization::cpa_lza);
    check(k < std::size(delay), "bad RTL selection");
    for (auto& l : lane)
      l.clock(nullptr, true);
  }
  unsigned latency() const { return delay[kind] + 6; }
  std::optional<Result> tick(const Panel* panel, unsigned batch, bool overwrite, Accumulator& acc,
                             bool hold_a, const Vector* a) {
    using namespace dp_detail;
    // Mirror the input and accumulator state at the start of the edge; the
    // native lane results never feed the RTL or its reference.
    std::optional<Result>   cpu;
    std::optional<unsigned> read_row;
    if (native) {
      auto copy = acc;
      cpu       = native->tick(panel, batch, overwrite, copy, hold_a, a);
      read_row  = copy.read_row;
    }
    auto result = add[1];
    add[1]      = add[0];
    add[0].reset();
    if (entering) {
      add[0] = Result{entering->batch, {}};
      for (unsigned i = 0; i < lanes; ++i)
        add[0]->d[i] = finish_partial(
            entering->roots[i], entering->c ? std::optional{(*entering->c)[i]} : std::nullopt, 4);
    }
    entering.reset();
    for (int i = 4; i > 0; --i)
      id[i] = id[i - 1];
    id[0]              = front[2] ? std::optional<unsigned>{front[2]->id} : std::nullopt;
    const auto current = id[delay[kind]];
    const bool read    = current && (*current >= acc.batches || !overwrite);
    if (current) {
      entering = Entry{*current, {}, std::nullopt};
      if (read)
        entering->c = acc.read(*current);
    }
    for (unsigned i = 0; i < lanes; ++i) {
      Six x;
      if (front[2]) {
        auto& v = front[2]->dp[i];
        execute_dp16(v, {Unit::reduce, 0});
        for (unsigned j = 0; j < 6; ++j)
          x.row[j] = (Bits{v.upper[j]} << 64) | v.values[j];
        const auto& p = v.pair;
        x.flags       = 8 * p.nan + 4 * p.pos_inf + 2 * p.neg_inf + p.all_neg_zero;
      }
      lane[i].clock(front[2] ? &x : nullptr);
      if (current) {
        check(lane[i].rtl.ready & (1u << kind), "invalid lane output");
        entering->roots[i] = lane[i].rtl.root[kind];
      }
    }
    for (unsigned s = 2; s > 0; --s) {
      front[s] = front[s - 1];
      if (front[s])
        for (auto& v : front[s]->dp)
          execute_dp16(v, {s == 1 ? Unit::multiply : Unit::align});
    }
    front[0].reset();
    if (panel) {
      front[0].emplace();
      front[0]->id = batch;
      if (!hold_a || !panel->tile.column(batch))
        std::copy_n(a, 4, held.begin());
      for (unsigned i = 0; i < lanes; ++i) {
        const auto col          = panel->tile.column(batch) + i % 2;
        front[0]->dp[i].request = {held[i / 2], panel->data[panel->tile.m + col], 16, batch};
      }
    }
    if (native) {
      check(read_row == acc.read_row && cpu.has_value() == result.has_value(),
            "native/RTL operand or result phase");
      if (cpu)
        check(cpu->batch == result->batch && cpu->d == result->d,
              "native/RTL batch or FP32 mismatch");
    }
    return result;
  }
};

struct Case {
  Tile                               tile;
  unsigned                           steps;
  bool                               load, pressure;
  std::vector<std::uint32_t>         packed;
  std::vector<std::vector<Fp32Bits>> refs;
  Case(Tile t, unsigned count, bool use_c)
      : tile(t), steps(count), load(use_c), pressure(steps == 3) {
    auto [m, n] = tile;
    std::mt19937 rng(2026);
    auto         half = [&]() {
      return static_cast<Fp16Bits>((rng() & 0x8000u) | (rng() % 0x5000u));
    };
    auto pack = [&](std::uint32_t a, std::uint32_t b) {
      packed.push_back(a | (b << 16));
    };
    refs.emplace_back(load ? m * n : 0);
    for (unsigned s = 0; s < count; ++s) {
      std::vector<Fp16Bits> a(m * 16), b(n * 16);
      std::generate(a.begin(), a.end(), half);
      std::generate(b.begin(), b.end(), half);
      if (s == 0 && load)
        for (auto& c : refs.front())
          c = 0xbf000000u + (rng() & 0x007fffffu);
      if (s == 0 && pressure) {
        std::fill_n(a.begin(), 16, 0);
        a[0] = b[0] = 0x3c00;
        a[1]        = 1;
        b[n]        = 0x2c00;
        if (load) {
          refs[0][0] = 0xbf800000;
          refs[0][1] = 1;
        }
        a[16] = 0x7c00;
        b[1]  = 0;
        a[32] = 0x7e01;
        a[48] = 0xfc00;
        std::fill_n(a.begin() + 64, 16, 0x8000);
        for (unsigned k = 0; k < 16; ++k)
          b[n * k + 7] = 0x3c00;
      }
      for (unsigned j = 0; j < a.size(); j += 2)
        pack(a[j], a[j + 1]);
      for (unsigned j = 0; j < n; ++j)
        for (unsigned k = 0; k < 16; k += 2)
          pack(b[k * n + j], b[(k + 1) * n + j]);
      std::vector<Fp32Bits> d(m * n);
      for (unsigned j = 0; j < n; j += 8) {
        std::vector<Fp16Bits> block;
        std::vector<Fp32Bits> c;
        for (unsigned k = 0; k < 16; ++k)
          std::copy_n(b.begin() + k * n + j, 8, std::back_inserter(block));
        if (s || load)
          for (unsigned i = 0; i < m; ++i)
            std::copy_n(refs.back().begin() + i * n + j, 8, std::back_inserter(c));
        auto expected =
            evaluate_mma(a, block, c, {{m, 8, 16}, 8, {}, {DpReduction::deferred, 4}},
                         (s || load) ? AccumulatorMode::accumulate : AccumulatorMode::overwrite)
                .structural;
        for (unsigned i = 0; i < m; ++i)
          std::copy_n(expected.begin() + i * 8, 8, d.begin() + i * n + j);
      }
      if (s == 0 && pressure && load)
        check(d[0] == 0, "tie then cancellation");
      refs.push_back(std::move(d));
    }
  }
};

struct Bench : sc_core::sc_module {
  sc_core::sc_signal<bool>            clk{"clk"}, reset{"reset"};
  BankedMemory                        smem{"smem", BankedMemoryConfig{capacity}};
  detail::MemoryLinks                 ab{"ab", 128};
  TensorMemory                        tmem{"tmem", MmaPipelineConfig::fp16_root9().tmem};
  std::optional<ComputeRun<RtlArray>> run;
  explicit Bench(sc_core::sc_module_name n) : sc_module(n) {
    smem.clk(clk);
    smem.reset(reset);
    ab.bind(smem);
    tmem.clk(clk);
    tmem.reset(reset);
    SC_METHOD(tick);
    sensitive << clk.posedge_event();
    dont_initialize();
  }
  void tick() {
    if (reset.read())
      run.reset();
    else if (run && !run->done())
      run->tick(ab, tmem.partitions[0].ports[0]);
  }
  void edge(bool clear = false) {
    reset = clear;
    clk   = false;
    sc_core::sc_start(1, sc_core::SC_NS);
    clk = true;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void test(const Case& c, unsigned kind, bool flush = false) {
    edge(true);
    Image image{c.tile, smem.allocate(4 * c.packed.size()), tmem.reserve(1), c.steps, !c.load};
    smem.initialize(image.base, c.packed);
    if (c.load)
      tmem.initialize(image.allocation, image.layout(), c.refs[0]);
    run.emplace(image, c.tile, 0, 0, Path::local, c.pressure ? 4 : 16, c.pressure, 8, 2,
                Feed::b_first, kind);
    auto& p = *run;
    while (!p.done()) {
      edge();
      check(p.now < 1000 + p.total * 50, "progress");
      if (p.observed) {
        auto& x = *p.observed;
        for (unsigned i = 0; i < lanes; ++i)
          check(x.d[i] == c.refs[x.batch / p.batches + 1][p.coordinate(x.batch, i)],
                "FP32 mismatch");
      }
      if (flush && p.credit_wait && p.completed < p.issued) {
        edge(true);
        check(!run && tmem.partitions[0].idle() && !tmem.allocated_bytes(), "reset under pressure");
        return;
      }
    }
    auto port = tmem.partitions[0].statistics();
    check(!flush && p.issued == p.total && p.completed == p.total && !p.reserved &&
              p.writes.empty() && tmem.partitions[0].idle() &&
              port.reads == c.load * c.tile.m * c.tile.n && port.writes == c.tile.m * c.tile.n &&
              p.acks == port.writes && smem.statistics().reads == c.packed.size() &&
              tmem.snapshot(image.allocation, image.layout()) == c.refs.back(),
          "drain/traffic");
    for (unsigned i = 0; i < p.batches; ++i)
      check(p.confirmed[i] == 1 && !p.acc.version[i], "tail");
    std::uint64_t transitions = 0;
    const auto    intervals   = p.compute.lane[0].intervals;
    for (auto& l : p.compute.lane) {
      check(l.intervals == intervals, "lane observation windows differ");
      transitions += l.flips[kind];
    }
    std::cout << names[kind] << ',' << c.tile.m << ',' << c.tile.n << ',' << 16 * c.steps << ','
              << c.load << ',' << c.pressure << ',' << p.issued << ',' << p.first << ',' << p.last
              << ',' << p.last_write << ',' << p.credit_wait << ',' << p.now << ','
              << p.compute.latency() << ',' << intervals << ',' << transitions << '\n';
    tmem.release(image.allocation);
    smem.release(image.base);
    run.reset();
  }
};
void pipeline() {
  Bench b("bench");
  std::cout << "mode,m,n,k,load,pressure,batches,first,last,last_result,credit_wait,ack_cycles,"
               "latency,intervals,transitions\n";
  for (auto k : {1u, 2u})
    b.test({{16, 16}, 3, true}, k, true);
  for (Tile t : {Tile{16, 16}, Tile{8, 8}, Tile{8, 16}, Tile{16, 8}})
    for (unsigned steps : {1u, 3u, 8u, 256u}) {
      if (t.m * t.n != 256 && steps != 3 && steps != 8)
        continue;
      for (bool load : {false, true}) {
        Case job(t, steps, load);
        for (unsigned k = 0; k < 6; ++k)
          b.test(job, k);
      }
    }
}
}
int sc_main(int argc, char** argv) {
  try {
    Verilated::threadContextp()->threads(1);
    if (argc != 2)
      throw std::invalid_argument("lza_check roots|pipeline");
    if (std::string_view(argv[1]) == "roots")
      roots();
    else if (std::string_view(argv[1]) == "pipeline")
      pipeline();
    else
      throw std::invalid_argument("unknown check");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
