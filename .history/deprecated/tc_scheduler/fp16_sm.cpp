#include <tcmodel/cmodel/fp16_sm.hpp>
#include "resident_pack.hpp"
#include "sm_feed.hpp"

namespace tcmodel {
namespace {
using namespace resident;
unsigned columns(const MmaRequest& r) {
  return std::max(32u, std::bit_ceil(static_cast<unsigned>(r.shape.n)));
}

// 每分区独立按连续确认前缀放行。位图仅用来检查重复字，调度只看计数和 next。
struct Retirement {
  std::array<unsigned, 8>        counts{};
  std::array<std::bitset<64>, 8> seen{};
  unsigned                       next{};
  bool full(unsigned sent) const { return sent - next >= counts.size(); }
  void accept(unsigned b, unsigned word) {
    const auto slot = b % counts.size();
    check(b >= next && b - next < counts.size() && !seen[slot].test(word), "D 确认越界或重复");
    seen[slot].set(word);
    ++counts[slot];
  }
  void tick(unsigned width) {
    const auto slot = next % counts.size();
    if (counts[slot] == width) {
      counts[slot] = 0;
      seen[slot].reset();
      ++next;
    }
  }
};
struct Slice {
  static constexpr unsigned lead = 3, rows = 3, depth = 13;
  struct Lane {
    Array              array{Fp16Finalization::cpa_lza};
    CWindow            c;
    std::deque<Result> d;
    explicit Lane(unsigned per) : c(per, 9, rows) {}
  };
  const unsigned    part, width, per, groups, skip;
  TmemAllocation    h;
  Retirement        prefix;
  std::vector<Lane> pipe;
  unsigned          booked{}, issued{}, sent{};
  Slice(unsigned p, const WideFeed& feed, TmemAllocation allocation, bool clear)
      : part(p),
        width(feed.height * 2),
        per(feed.n / 2),
        groups(per * feed.steps),
        skip(clear ? per : 0),
        h(allocation) {
    pipe.reserve(width / lanes);
    for (unsigned i = 0; i < width / lanes; ++i) {
      auto& c = pipe.emplace_back(per).c;
      c.sent = c.used = skip;
    }
  }
  unsigned addr(unsigned b, unsigned j) const {
    return TmemAddress{32 * part + j / 2, h.base + 2 * (b % per) + j % 2}.encode();
  }
  void reserve(const WideFeed& feed, TensorMemoryPartition& tm, Fp16SmPart& s) {
    if (booked == groups)
      return;
    auto&      c     = pipe.front().c;
    auto&      reads = tm.ports[0].reads;
    const bool load  = booked >= skip;
    if (!feed.ready(part, booked))
      ++s.ab_wait;
    else if (booked >= prefix.next + per)
      ++s.dependency_wait;
    // 预约即保留 D 信用。上一个使用相同 C 行的批次要在本次返回前读走。
    else if (booked - sent >= depth ||
             (load &&
              (reads.free() < width || c.sent - c.used >= c.tickets.size() ||
               (booked >= skip + rows && c.ticket(booked - rows).sent + lead + 5 >= c.now + 6))))
      ++s.credit_wait;
    else {
      for (auto& l : pipe) {
        if (load)
          l.c.book();
        else
          l.c.ticket(booked).sent = c.now;
      }
      if (load)
        for (unsigned j = 0; j < width; ++j)
          check(reads.send({booked * width + j, addr(booked, j), 0, h}), "C 预约信用失效");
      ++booked;
      s.peak_d_credits = std::max(s.peak_d_credits, booked - sent);
    }
  }
  void send_d(TensorMemoryPartition& tm, Fp16SmPart& s, bool pause) {
    if (pipe.front().d.empty())
      return;
    auto& writes = tm.ports[0].writes;
    if (pause || prefix.full(sent) || writes.free() < width) {
      ++s.write_wait;
      return;
    }
    for (unsigned j = 0; j < width; ++j) {
      auto& d = pipe[j / lanes].d.front();
      check(d.batch == sent && writes.send({sent * width + j, addr(sent, j), d.d[j % lanes], h}),
            "D 发送错误");
    }
    for (auto& l : pipe)
      l.d.pop_front();
    ++sent;
  }
  unsigned advance(WideFeed& feed, TensorMemoryPartition& tm, unsigned pause, std::uint64_t now,
                   Fp16SmStats& stats) {
    if (prefix.next == groups)
      return 0;
    auto& s = stats.parts[part];
    for (auto& l : pipe)
      l.c.now = now;
    if (!(pause & 7))
      reserve(feed, tm, s);
    send_d(tm, s, pause & 16);
    // 已预约的发射与回包不能撤销。首对锁存 A，后续只替换 S0 的 B。
    const bool fire  = issued < booked && now == pipe.front().c.ticket(issued).sent + lead;
    auto&      local = feed.local[part];
    if (fire) {
      check(feed.ready(part, issued), "预约后 A/B 被逐出");
      auto& step = stats.instructions[issued / per];
      step.first = std::min(step.first, now);
      step.last  = now;
    }
    for (unsigned l = 0; l < pipe.size(); ++l) {
      auto&       lane = pipe[l];
      const auto* a    = fire && issued % per == 0 ? &local.a[l / 4].data[(l % 4) * 4] : nullptr;
      const auto* b    = fire ? local.b[issued % WideFeed::pairs].data.data() : nullptr;
      if (fire && issued >= skip)
        lane.c.ticket(issued).due = now + 5;
      if (auto d = lane.array.tick_vectors(a, b, issued, skip != 0, lane.c)) {
        check(lane.d.size() < depth && d->batch == sent + lane.d.size(), "D 缓冲溢出或乱序");
        lane.d.push_back(*d);
        s.peak_d_rows = std::max(s.peak_d_rows, static_cast<unsigned>(lane.d.size()));
      }
    }
    if (fire)
      feed.consume(part, issued++);
    auto&          port = tm.ports[0];
    MemoryResponse r;
    unsigned       arrived = 0;
    while (port.read_results.receive(r)) {
      const unsigned batch = static_cast<unsigned>(r.tag / width),
                     j     = static_cast<unsigned>(r.tag % width);
      check(r.tag < booked * width && batch >= skip && r.address == addr(batch, j) &&
                ++arrived <= width,
            "C 代次或地址错误");
      auto& c = pipe[j / lanes].c;
      c.put(batch, j % lanes, r.value, 6);
      s.peak_c_rows = std::max(s.peak_c_rows, c.peak_rows);
      ++s.c_words;
    }
    for (unsigned i = 0; !(pause & 8) && i < width && port.write_results.receive(r); ++i) {
      check(r.tag < sent * width && !r.address && !r.value, "D 确认标签错误");
      prefix.accept(static_cast<unsigned>(r.tag / width), static_cast<unsigned>(r.tag % width));
      ++s.d_words;
    }
    // 即使最后一个字已经到达，补洞后仍然每拍只退休一个列对。
    prefix.tick(width);
    if (prefix.next != s.retired && prefix.next % per == 0)
      stats.instructions[prefix.next / per - 1].ack = now;
    s.retired        = prefix.next;
    s.issued         = issued;
    s.peak_c_credits = pipe.front().c.peak_credits;
    if (prefix.next == groups) {
      check(issued == groups && booked == groups && sent == groups && s.d_words == groups * width &&
                s.c_words == (groups - skip) * width,
            "指令链事务不守恒");
      for (auto& l : pipe)
        check(l.d.empty() && !l.c.occupied && l.c.used == groups &&
                  (groups == skip || l.c.min_slack == 1),
              "C/D 未排空或 C 余量错误");
    }
    return fire ? width / lanes : 0;
  }
};
struct SmJob {
  TmemAllocation                      h;
  TmemLayout                          layout;
  WideFeed                            feed;
  std::array<std::optional<Slice>, 4> slices;
  unsigned                            run{};
  SmJob(const MmaRequest& r, std::size_t addr, TmemAllocation allocation)
      : h(allocation), layout{0, 0, r.shape.m, r.shape.n, r.shape.m == 64}, feed(r.shape, addr) {
    for (unsigned p = 0; p < slices.size(); ++p)
      slices[p].emplace(p, feed, h, r.mode == AccumulatorMode::overwrite);
  }
  bool tick(detail::MemoryLinks& bus, TensorMemory& tm, unsigned pause, Fp16SmStats& stats) {
    feed.send(bus);
    bool     done   = true;
    unsigned active = 0;
    for (unsigned p = 0; p < slices.size(); ++p) {
      auto& slice = *slices[p];
      active += slice.advance(feed, tm.partitions[p], pause >> (5 * p), stats.cycles - stats.accept,
                              stats);
      done &= slice.prefix.next == slice.groups;
    }
    feed.receive(bus);
    ++stats.issue_cycles[active];
    run                = active == 32 ? run + 1 : 0;
    stats.max_full_run = std::max(stats.max_full_run, run);
    stats.smem_words   = feed.words;
    stats.peak_b_pairs = feed.high;
    stats.slot_wait    = feed.blocked;
    if (done)
      feed.retire();
    return done;
  }
};
}
struct Fp16Sm::Impl {
  BankedMemory&       smem;
  TensorMemory&       tmem;
  detail::MemoryLinks bus{"ab", 128};

  Fp16SmStats          stats;
  std::optional<SmJob> job;
  MmaResponse          response;
  sc_core::sc_event    changed;
  bool                 done{};
  Impl(BankedMemory& s, TensorMemory& t) : smem(s), tmem(t) {}
  void accept(const MmaRequest& r) {
    auto packed     = pack_operands(r);
    auto old_cycles = stats.cycles, accepted = stats.accepted, retired = stats.retired;
    stats        = {};
    stats.accept = stats.cycles = old_cycles;
    stats.accepted              = accepted + 1;
    stats.retired               = retired;
    auto h                      = tmem.allocate(columns(r), stats.accepted);
    auto addr                   = smem.allocate(packed.size() * 4);
    stats.instructions.resize(r.shape.k / 16);
    auto& j = job.emplace(r, addr, h);
    smem.initialize(addr, packed);
    if (!r.c.empty())
      tmem.initialize(h, j.layout, r.c);
    response = {r.shape, {}, r.tag};
  }
};
Fp16Sm::Fp16Sm(sc_core::sc_module_name name, BankedMemory& s, TensorMemory& t, unsigned client)
    : sc_module(name), impl_(std::make_unique<Impl>(s, t)) {
  if (client >= s.reads.size())
    throw std::invalid_argument("SMEM 客户端越界");
  if (t.config() != TensorMemoryConfig::blackwell())
    throw std::invalid_argument("Fp16Sm 要求三拍 2R1W 列对 TMEM，每方向 256 字信用");
  impl_->bus.bind(s, client);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << input << impl_->changed;
}
Fp16Sm::~Fp16Sm() = default;
bool Fp16Sm::legal(const MmaRequest& r) {
  return r.a_source == OperandSource::smem && !r.step && r.steps == 1 &&
         valid_fp16_sm_operands(r.shape, r.a, r.b, r.c, r.mode);
}
Fp16SmStats Fp16Sm::statistics() const {
  return impl_->stats;
}
void Fp16Sm::drive() {
  auto&       p = *impl_;
  const auto& r = input.read();
  in_ready.write(!reset.read() && !p.job && legal(r) && p.tmem.available(columns(r)) &&
                 p.smem.can_allocate(2 * (r.a.size() + r.b.size())));
  out_valid.write(!reset.read() && p.done);
  output.write(!reset.read() && p.done ? p.response : MmaResponse{});
}
void Fp16Sm::tick() {
  auto& p = *impl_;
  if (reset.read()) {
    p.job.reset();
    p.stats    = {};
    p.response = {};
    p.done     = false;
  } else if (p.done) {
    if (out_ready.read()) {
      p.tmem.release(p.job->h);
      p.job.reset();
      p.response = {};
      p.done     = false;
      ++p.stats.retired;
      p.stats.retire = p.stats.cycles;
    } else
      ++p.stats.response_stalls;
  } else if (p.job) {
    if (p.job->tick(p.bus, p.tmem, pause.read(), p.stats)) {
      p.done       = true;
      p.response.d = p.tmem.snapshot(p.job->h, p.job->layout);
      p.smem.release(p.job->feed.base);
    }
  } else if (in_valid.read()) {
    if (!legal(input.read()))
      SC_REPORT_ERROR("tcmodel/Fp16Sm", "非法指令链");
    if (in_ready.read())
      p.accept(input.read());
  }
  if (!reset.read())
    ++p.stats.cycles;
  p.changed.notify(sc_core::SC_ZERO_TIME);
}
}
