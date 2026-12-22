// Independent, public-interface scheduler probes. No access to Fp16Sm internals.
// stdout records one summary per job. stderr records per-edge events and cursors.
// Modes 0..6 are listed in docs/tc_scheduler_audit.md. Mode 7 adds unbalanced
// TMEM writes on the second client, with bank 0 of partition 0 as the target.
#include <algorithm>
#include <array>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <tcmodel/cmodel/fp16_sm.hpp>
#include <tcmodel/cmodel/tensor_core/fp16_timing.hpp>
using namespace tcmodel;
void check(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
struct Bench {
  sc_core::sc_signal<bool>        clk, rst, iv, ir, ov, ready;
  sc_core::sc_signal<unsigned>    pause;
  sc_core::sc_signal<MmaRequest>  in;
  sc_core::sc_signal<MmaResponse> out;
  BankedMemory                    ram{"ram"};
  TensorMemory                    tm{"tm"};
  Fp16Sm                          sm{"sm", ram, tm};
  Bench() {
    ram.clk(clk);
    ram.reset(rst);
    tm.clk(clk);
    tm.reset(rst);
    sm.clk(clk);
    sm.reset(rst);
    sm.input(in);
    sm.output(out);
    sm.in_valid(iv);
    sm.in_ready(ir);
    sm.out_ready(ready);
    sm.out_valid(ov);
    sm.pause(pause);
  }
  void edge(bool v) {
    clk = v;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void tick() {
    edge(false);
    edge(true);
  }
  void run(unsigned m, unsigned n, unsigned count, unsigned mode, bool load) {
    std::mt19937 rng(617);
    MmaRequest   r;
    unsigned     k = count * 16, w = m / 2, per = n / 2, total = count * per;
    r.tag   = 0x7ffb012300002233ull;
    r.shape = {m, n, k};
    r.a.resize(m * k);
    r.b.resize(n * k);
    auto half = [&]() {
      const auto sign = rng() & 0x8000u;
      return sign | (rng() % 0x5400u);
    };
    std::generate(r.a.begin(), r.a.end(), half);
    std::generate(r.b.begin(), r.b.end(), half);
    r.mode = load ? AccumulatorMode::accumulate : AccumulatorMode::overwrite;
    if (load) {
      r.c.resize(m * n);
      for (auto& a : r.c)
        a = 0x3e000000 + (rng() % 0x01000000);
    }
    auto expected = evaluate_fp16_sm(r.shape, r.a, r.b, r.c, r.mode);
    rst           = true;
    iv = ready = false;
    pause      = 0;
    tick();
    const auto side = mode == 7 ? tm.allocate(32, 9) : TmemAllocation{};
    unsigned   sent = 0, received = 0, peak_ack_groups = 0, mixed_acks = 0;
    auto       peer = [&](bool active) {
      if (mode != 7)
        return;
      auto&          port = tm.partitions[0].ports[1];
      MemoryResponse v;
      while (port.write_results.receive(v)) {
        check(v.tag == received && v.value == received && v.address == 0, "peer reply");
        ++received;
      }
      if (active && port.writes.free()) {
        check(port.writes.send({sent, 0, sent, side}), "peer write");
        ++sent;
      }
    };
    rst = false;
    in  = r;
    iv  = true;
    edge(false);
    check(ir.read(), "accept");
    edge(true);
    iv           = false;
    in           = MmaRequest{};
    unsigned now = 0, sim = 0, skew = 0, pausefire = 0, all = 0, nofire = 0, peakstates = 0,
             issued = 0;
    unsigned                                    times[4][4]{}, befores[4]{}, old[4]{}, maxflag = 0;
    std::array<std::set<unsigned>, 4>           rd, wr;
    std::array<std::map<unsigned, unsigned>, 4> book;
    std::optional<MemoryResponse>               held;
    std::array<unsigned, 4>                     seen_acks{};
    while (!ov.read()) {
      check(++now < 5000, "timeout");
      unsigned mask = 0;
      if (mode == 1)
        mask = 7u << ((now % 4) * 5);
      if (mode == 2 && now >= 40 && now <= 99)
        mask = 7;
      if (mode == 3 && now >= 50 && now <= 139)
        mask = 16;
      if (mode == 4 && now < 200)
        mask = 8;
      if (mode == 5) {
        auto& q = tm.partitions[0].ports[0].write_results;
        if (!held && now < 99 && q.available() && !q.peek().tag) {
          MemoryResponse a;
          check(q.receive(a), "late");
          held = a;
        }
      }
      if (mode == 6)
        for (unsigned p = 1; p < 4; ++p)
          if (now < 39 + 3 * p)
            mask |= 7 << (5 * p);
      peer(true);
      pause = mask;
      edge(false);
      // The committed queue is observed before the rising edge. No ack is counted
      // on a paused partition. The receiver consumes at most w logical words.
      unsigned max_groups = 0;
      for (unsigned p = 0; p < 4; ++p)
        if (!(mask >> (5 * p) & 8)) {
          auto&              q = tm.partitions[p].ports[0].write_results;
          std::set<unsigned> groups;
          for (unsigned j = 0; j < w && j < q.available(); ++j) {
            groups.insert(q.peek_at(j).tag / w);
            ++seen_acks[p];
          }
          max_groups = std::max(max_groups, static_cast<unsigned>(groups.size()));
          if (groups.size() > 1)
            ++mixed_acks;
        }
      peak_ack_groups = std::max(peak_ack_groups, max_groups);
      edge(true);
      if (mode == 5 && now == 99) {
        check(held && tm.partitions[0].ports[0].write_results.send(*held), "reinject");
        held.reset();
      }
      auto               s     = sm.statistics();
      unsigned           fired = 0, mark = 0, mi = 999999, ma = 0;
      std::set<unsigned> ids;
      constexpr unsigned pause_requests = 7u | (7u << 5) | (7u << 10) | (7u << 15);
      if (!(mask & pause_requests))
        ++all;
      for (unsigned p = 0; p < 4; ++p) {
        auto& a = s.parts[p];
        check(a.d_words == seen_acks[p], "visible and consumed acknowledgements disagree");
        auto& port = tm.partitions[p].ports[0];
        bool  did  = a.issued > old[p];
        fired += did ? 1 : 0;
        if (did) {
          ids.insert(old[p]);
          if (old[p] == 0)
            times[p][0] = now;
          if (old[p] == per)
            times[p][1] = now;
          if ((mask >> (5 * p)) & 7)
            ++pausefire;
          if (load || old[p] >= per)
            check(book[p].at(old[p]) + Fp16Timing::fire_age == now, "commit changed");
        }
        if (a.retired == per && !times[p][2])
          times[p][2] = now;
        if (a.retired == total && !times[p][3])
          times[p][3] = now;
        mi             = std::min(mi, a.issued);
        ma             = std::max(ma, a.issued);
        unsigned flags = (did ? 1 : 0) | (a.retired != befores[p] ? 2 : 0);
        befores[p]     = a.retired;
        old[p]         = a.issued;
        for (unsigned write = 0; write < 2; ++write) {
          auto& q    = write ? port.writes : port.reads;
          auto& seen = write ? wr[p] : rd[p];
          for (unsigned i = 0; i < q.available(); ++i) {
            unsigned b = q.peek_at(i).tag / w;
            if (seen.insert(b).second) {
              if (!write)
                book[p][b] = now;
              flags |= write ? 4 : 8;
            }
          }
        }
        mark |= flags << (4 * p);
        if (flags == 15)
          ++maxflag;
      }
      peakstates = std::max(peakstates, unsigned(ids.size()));
      skew       = std::max(skew, ma - mi);
      if (!fired)
        ++nofire;
      if (fired == 4)
        ++sim;
      issued += fired;
      std::cerr << m << ',' << n << ',' << k << ',' << mode << ',' << load << ',' << now << ','
                << mask << ',' << mark << ',' << max_groups;
      for (auto& a : s.parts)
        std::cerr << ',' << a.issued << ',' << a.retired;
      std::cerr << '\n';
    }
    auto s = sm.statistics();
    check(out.read().d == expected && out.read().tag == r.tag && issued == 4 * total &&
              s.instructions.back().ack == now,
          "final");
    check(s.smem_words == (m + n) * 8 * count, "single B");
    for (unsigned p = 0; p < 4; ++p)
      check(rd[p].size() == total - per * !load && wr[p].size() == total && times[p][3],
            "transactions");
    if (mode == 7) {
      for (unsigned i = 0; received < sent; ++i) {
        check(i < 2000, "peer timeout");
        peer(false);
        tick();
        check(ov.read() && out.read().d == expected, "peer tail");
      }
      check(tm.snapshot(side, {0, 0, 1, 1})[0] == sent - 1, "peer data");
      tm.release(side);
      if (m == 128)
        check(peak_ack_groups > 1, "single-group ack assumption unchallenged");
    }
    if (mode == 1)
      check(!all && !sim && pausefire, "rotating pause");
    if (m == 128 && n == 256 && mode == 6)
      check(peakstates == 4, "independent cursors");
    std::cout << m << ',' << n << ',' << k << ',' << mode << ',' << load << ',' << now << ',' << all
              << ',' << sim << ',' << nofire << ',' << peakstates << ',' << pausefire << ',' << skew
              << ',' << s.slot_wait << ',' << s.peak_b_pairs << ',' << maxflag << ','
              << peak_ack_groups << ',' << mixed_acks;
    for (auto& a : times)
      for (auto z : a)
        std::cout << ',' << z;
    std::cout << '\n';
    for (unsigned j = 0; j < 11; ++j) {
      tick();
      check(ov.read() && !ir.read() && out.read().d == expected && tm.allocated_bytes(), "stall");
    }
    ready = true;
    tick();
    check(!ov.read() && !tm.allocated_bytes(), "retire");
  }
};
int sc_main(int, char**) {
  std::cout << "m,n,k,mode,load,ack,allOpen,simultaneous,zero,max_distinct,paused_commits,skew,"
               "slot_wait,b_peak,all4_events,max_ack_groups,mixed_acks";
  for (unsigned i = 0; i < 4; ++i)
    std::cout << ",first" << i << ",next" << i << ",first_ack" << i << ",ack" << i;
  std::cout << '\n';
  std::cerr << "m,n,k,mode,load,now,pause,events,max_ack_groups,i0,r0,i1,r1,i2,r2,i3,r3\n";
  try {
    Bench b;
    for (unsigned m : {128u, 64u})
      for (bool l : {true, false})
        for (unsigned mode = 0; mode < 7; ++mode)
          b.run(m, mode == 5 ? 8 : 256, mode == 5 ? 3 : 2, mode, l);
    for (unsigned mode = 0; mode < 7; ++mode)
      b.run(128, 24, 5, mode, true);
    for (unsigned m : {128u, 64u})
      b.run(m, 256, 2, 7, true);
    return 0;
  } catch (std::exception& e) {
    std::cerr << "error " << e.what() << '\n';
    return 1;
  }
}
