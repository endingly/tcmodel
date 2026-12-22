// TMEM 调度实验。四分区使用真实八拍 DP16 阵列和 C 窗口，--feed 对照理想和受限 A/B。
#include <charconv>
#include <iostream>
#include <string_view>
#include <tcmodel/cmodel/tmem_warp.hpp>
#include "../src/stream_job.hpp"
#include "partition_workload.hpp"
#include "tmem_chain.hpp"
#include "tmem_feed.hpp"

namespace {
using namespace tcmodel;
using namespace tcmodel::resident;
using partition_workload::make_request;
using partition_workload::require;
constexpr unsigned parts = 4;
enum class Traffic {
  idle,
  read,
  write,
  pulse_read,
  pulse_write,
  fixed_read,
  fixed_write,
  split,
  tile_read,
  tile_write
};
// 仅限列对实验。一个分区内八路同步预约、发射和消费。
enum class Profile {
  normal,
  tight,
  fewer_tickets,
  fewer_rows,
  fewer_d,
  old_limits,
  fewer_b,
  min_b
};
struct Timing {
  unsigned lead = 2, tickets = 8, rows = 3, read = 2, window = 0;
};
struct Work {
  unsigned                 n = 256, steps = 1;
  Traffic                  traffic = Traffic::idle;
  unsigned                 phase   = 0;
  bool                     load = true, stall = false, hot = false;
  bool                     wide  = false;
  unsigned                 slots = 0, depth = 16;
  bool                     pressure = false;
  std::optional<APrefetch> prefetch{};
  unsigned                 side_delay{};
  unsigned                 warp_offset{}, fragment{16};
  Timing                   timing{};
  Chain                    chain{};
  bool                     late_word{};
  unsigned warm() const { return 64 + phase; }
  bool tile() const { return traffic == Traffic::tile_read || traffic == Traffic::tile_write; }
  bool fixed() const {
    return tile() || traffic == Traffic::fixed_read || traffic == Traffic::fixed_write;
  }
  bool write(unsigned p) const {
    return traffic == Traffic::tile_write || traffic == Traffic::write ||
           traffic == Traffic::pulse_write || traffic == Traffic::fixed_write ||
           (traffic == Traffic::split && p % 2);
  }
};
struct Lane {
  Array              array{Fp16Finalization::cpa_lza};
  CWindow            c;
  std::deque<Result> d;
  Lane(unsigned batches, PartitionStats& stats, Timing t)
      : c(batches, PartitionConfig{.c_depth = t.tickets, .c_rows = t.rows}, stats) {}
};
struct Metrics {
  unsigned meta_hold{}, row_hold{}, tm_hold{}, ticket_peak{};
  unsigned c_age{}, peak_d{}, peak_credit{}, peak_c{}, c_hold{}, d_hold{}, d_full{}, first{},
      last{}, run{}, longest{}, issue{}, ab_hold{};
};
struct Slice {
  const unsigned    part, width, groups, halves, depth;
  const Timing      timing;
  const Chain       chain;
  const unsigned    per, skip;
  PairRetirement    prefix;
  ChainProbe        probe;
  bool              delay_word{};
  bool              hot;
  PartitionStats    stats;
  std::vector<Lane> pipe;
  std::vector<bool> seen;
  unsigned          booked{}, issued{}, sent{}, ack{};
  Slice(unsigned p, unsigned w, const Work& wq)
      : part(p),
        width(w),
        groups(32 * wq.n / w * (wq.chain == Chain::off ? 1 : wq.steps)),
        halves(wq.wide ? 64 / w : 1),
        depth(wq.depth),
        timing(wq.timing),
        chain(wq.chain),
        per(wq.n / 2),
        skip(chain != Chain::off && !wq.load ? per : 0),
        delay_word(wq.late_word && !p),
        hot(wq.hot),
        seen(groups * w) {
    if (chain != Chain::off) {
      require(w == 64 && halves == 1 && !hot && timing.read == 3, "跨步要求三拍整组列对");
      probe.origin = wq.warm();
      probe.times.resize(groups);
    }
    require(!hot || w == 32, "热点实验需要 32 字宽");
    stats.fixed_reads = true;
    pipe.reserve(halves * width / 8);
    for (unsigned i = 0; i < halves * width / 8; ++i)
      pipe.emplace_back(chain == Chain::off ? groups / halves : per, stats, timing);
    // 覆盖首步没有 C 事务。阵列使用首步批数作为固定的覆盖边界。
    if (skip)
      for (auto& l : pipe)
        l.c.sent = l.c.used = skip;
  }
  // 一组 32 或 64 字。沿 4 行 × 2 列分配给 4 或 8 条流水，每 64 字换一对列。
  // 热点顺序先访问 bank 位 4 为零的全部半组，再访问其余半组。
  // 只变换独立输出的遍历顺序，C/D 和乘数使用相同坐标。
  unsigned physical(unsigned i) const {
    if (!hot)
      return i;
    const auto pair = (i / 32) % (groups / 2);
    const auto half = (i / 32) / (groups / 2) ^ ((pair / 2) & 1);
    return pair * 64 + half * 32 + i % 32;
  }
  unsigned addr(TmemAllocation h, unsigned i) const {
    if (chain != Chain::off)
      i %= 64 * per;
    i = physical(i);
    return TmemAddress{32 * part + (i % 64) / 2, h.base + 2 * (i / 64) + i % 2}.encode();
  }
  // 同一分区 8 路。半宽时按列对交替选择低、高四路，C/D 用各自的局部序号。
  unsigned first_lane(unsigned batch) const { return batch % halves * (width / 8); }
  // 预约和发送均严格交替，奇数个未发送批次仅让其中一半多占一行。
  unsigned outstanding() const { return (booked - sent + halves - 1) / halves; }
  bool blocked(unsigned now, Metrics& m) {
    if (!timing.window)
      return false;
    auto& c = pipe.front().c;
    // 从预约到消费一直保留票据。数据行只在返回后占用，禁止同沿读旧写新。
    if (c.sent - c.used >= timing.tickets) {
      ++m.meta_hold;
      return true;
    }
    if (booked >= skip + timing.rows &&
        c.ticket(booked - timing.rows).sent + timing.lead + 5 >= now + timing.read + 3) {
      ++m.row_hold;
      return true;
    }
    // 限定 R+1 拍内最多 pending/64 个整批，避免请求在接入通道中排队。
    if (timing.window < timing.read + 1 && booked >= timing.window &&
        now < c.ticket(booked - timing.window).sent + timing.read + 1) {
      ++m.tm_hold;
      return true;
    }
    return false;
  }
  bool advance(WideFeed& feed, TensorMemoryPartition& tm, TmemAllocation h, const MmaRequest& r,
               unsigned step, unsigned now, bool stall, Metrics& m) {
    if (ack == seen.size() && (chain == Chain::off || prefix.next == groups))
      return true;
    stats.cycles            = now;
    auto& port              = tm.ports[0];
    const auto [rows, n, k] = r.shape;
    const bool chained      = chain != Chain::off;
    const bool overwrite    = !step && r.c.empty();
    const bool load         = !overwrite || (chained && booked >= per);
    const bool issue_load   = !overwrite || (chained && issued >= per);
    const auto base         = step * 32 * n;
    const bool want         = booked < groups;
    // 在读请求拍同时扣除 D 信用，使预约后的发射不可撤销。信用保留到发送成功。
    if (want && chain == Chain::drain && booked / per > feed.retired)
      ++probe.dependency;
    else if (want && !feed.ready(part, booked * width / 64))
      ++m.ab_hold;
    else if (want && chained &&
             (chain == Chain::prefix ? !prefix.allowed(booked, per) : booked / per > feed.retired))
      ++probe.dependency;
    else if (want && booked - sent >= depth * halves)
      ++m.d_full;
    else if (want && load && (!tm.mma_open(false) || port.reads.free() < width))
      ++m.c_hold;
    else if (want && !(load && blocked(now, m))) {
      for (unsigned j = 0; j < width / 8; ++j) {
        auto&    lane         = pipe[first_lane(booked) + j];
        unsigned local_issued = (issued + halves - 1 - booked % halves) / halves;
        require(!load || timing.window || lane.c.can_send(local_issued, 8), "C 信用不足");
        if (load)
          lane.c.book();
        else
          lane.c.ticket(booked / halves).sent = now;
      }
      if (load)
        for (unsigned j = 0; j < width; ++j) {
          auto i = booked * width + j;
          require(port.reads.send({base + i, addr(h, i), 0, h}), "C 请求失败");
        }
      if (chained)
        probe.times[booked].request = now;
      ++booked;
      m.peak_credit = std::max(m.peak_credit, outstanding());
    }
    if (!pipe[first_lane(sent)].d.empty()) {
      if (!tm.mma_open(true) || port.writes.free() < width || (chained && prefix.full(sent)))
        ++m.d_hold;
      else {
        for (unsigned j = 0; j < width; ++j) {
          auto  i = sent * width + j;
          auto& d = pipe[first_lane(sent) + j / 8].d.front();
          require(
              d.batch == sent / halves && port.writes.send({base + i, addr(h, i), d.d[j % 8], h}),
              "D 发送错误");
        }
        for (unsigned j = 0; j < width / 8; ++j)
          pipe[first_lane(sent) + j].d.pop_front();
        ++sent;
      }
    }
    const bool fire = issued < booked &&
                      now == pipe[first_lane(issued)].c.ticket(issued / halves).sent + timing.lead;
    if (fire) {
      if (chained)
        probe.times[issued].fire = now;
      if (!m.first)
        m.first = now;
      m.last = now;
      ++m.issue;
    }
    m.run     = fire ? m.run + 1 : 0;
    m.longest = std::max(m.longest, m.run);
    std::array<Vector, 2> b;
    const unsigned        pair = physical(issued * width) / 64;
    if (fire) {
      if (feed.pairs) {
        require(feed.ready(part, pair), "预约后 B 被逐出");
        b = feed.local[part].b[pair % feed.pairs].data;
      } else
        for (unsigned y = 0; y < 2; ++y)
          for (unsigned u = 0; u < 16; ++u)
            b[y][u] = r.b[(16 * step + u) * n + 2 * pair + y];
    }
    for (unsigned l = 0; l < pipe.size(); ++l) {
      auto&                 lane   = pipe[l];
      const bool            active = fire && l / (width / 8) == issued % halves;
      std::array<Vector, 4> a;
      if (active) {
        const unsigned first = physical(issued * width) % 64 / 2 + 4 * (l % (width / 8));
        if (feed.pairs) {
          // 一条流水在本步始终计算同四行，首拍装入 S0 后保持。
          require(first == 4 * l, "A 行映射错误");
          if (chained ? issued % per == 0 : issued / halves == 0)
            std::copy_n(feed.local[part].a[first / 16].data.begin() + first % 16, 4, a.begin());
        } else
          for (unsigned x = 0; x < 4; ++x)
            std::copy_n(r.a.begin() + (part * 32 + first + x) * k + 16 * step, 16, a[x].begin());
        if (issue_load)
          lane.c.ticket(issued / halves).due = now + 5;
      }
      auto d = lane.array.tick_vectors(
          active && (!feed.pairs || (chained ? issued % per == 0 : issued / halves == 0)) ? a.data()
                                                                                          : nullptr,
          active ? b.data() : nullptr, issued / halves, overwrite, lane.c);
      if (d) {
        const unsigned local_sent = (sent + halves - 1 - l / (width / 8)) / halves;
        require(lane.d.size() < depth && d->batch == local_sent + lane.d.size(),
                "D 缓冲溢出或乱序");
        lane.d.push_back(*d);
        if (chained)
          probe.observe_queue(lane.d.size(), now);
        m.peak_d = std::max(m.peak_d, static_cast<unsigned>(lane.d.size()));
      }
    }
    if (fire) {
      ++issued;
      if (issued % halves == 0)
        feed.consume(part, pair);
    }
    MemoryResponse ret;
    unsigned       arrived = 0;
    while (port.read_results.receive(ret)) {
      const auto i = static_cast<unsigned>(ret.tag - base);
      require(load && ret.tag == base + i && i < booked * width && ret.address == addr(h, i) &&
                  ++arrived <= width,
              "C 地址、代次或返回宽度错误");
      auto& c = pipe[first_lane(i / width) + i % width / 8].c;
      m.c_age = std::max(m.c_age, static_cast<unsigned>(now - c.ticket(i / width / halves).sent));
      if (chained)
        probe.times[i / width].sample = ret.cycle - probe.origin + 1 - timing.read;
      c.put(i / width / halves, i % 8, ret.value, timing.read + 3);
    }
    m.ticket_peak = std::max(m.ticket_peak, stats.peak_c_credits);
    m.peak_c      = std::max(m.peak_c, stats.peak_c_rows);
    for (unsigned j = 0; !stall && j < width; ++j) {
      // 定向反例只在分区 0 的确认接收端延迟一个字，保留每拍 64 字带宽。
      if (probe.delayed && now >= 100) {
        ret = *probe.delayed;
        probe.delayed.reset();
      } else if (!port.write_results.receive(ret))
        break;
      if (delay_word && !ret.tag && now < 100) {
        probe.delayed = ret;
        continue;
      }
      const auto i = static_cast<unsigned>(ret.tag - base);
      require(ret.tag == base + i && i < sent * width && !seen[i] && !ret.address && !ret.value,
              "D 确认错误");
      if (chained) {
        prefix.accept(i / width);
        auto& x    = probe.times[i / width];
        x.ack      = now;
        x.commit   = std::max(x.commit, static_cast<unsigned>(ret.cycle + 1 - probe.origin));
        probe.hole = std::max(probe.hole, i / width - prefix.next);
      }
      seen[i] = true;
      ++ack;
    }
    if (chained) {
      prefix.tick();
      if (prefix.next != groups)
        return false;
      probe.verify(per, !overwrite, timing.lead);
    }
    if (ack != seen.size())
      return false;
    require(issued == groups && sent == groups && booked == groups &&
                stats.peak_c_credits <= timing.tickets &&
                ((overwrite && (!chained || groups == per)) ||
                 stats.min_slack == timing.lead + 1 - timing.read),
            "指令边界守恒错误");
    for (auto& lane : pipe)
      require(lane.d.empty() && !lane.c.occupied &&
                  lane.c.used == (chained || load ? groups / halves : 0),
              "C/D 未排空");
    return true;
  }
};
struct Bench : sc_core::sc_module {
  sc_core::sc_signal<bool>     clk, reset;
  BankedMemory                 smem{"smem", BankedMemoryConfig{.clients = 2}};
  tcmodel::detail::MemoryLinks bus{"ab", 128}, side{"side", 128};
  std::optional<WideFeed>      feed;
  std::size_t                  addr{}, other_addr{};
  unsigned     side_sent{}, side_done{}, slot_wait{}, b_peak{}, a_ready{}, b_ready{}, beats{};
  unsigned     first_ack{}, next_fire{}, first_last{};
  TensorMemory tm;
  sc_core::sc_vector<TmemWarpPort>        warp{"warp"};
  const TensorMemoryConfig                cfg;
  Work                                    work;
  MmaRequest                              r;
  TmemAllocation                          h, other;
  std::array<std::optional<Slice>, parts> slices;
  std::array<Metrics, parts>              metrics{};
  std::array<unsigned, parts>             sent{}, done{};
  std::vector<Fp32Bits>                   regs, zeros;
  unsigned                                t{}, step{}, ack{}, warp_end{}, warp_latency{};
  bool                                    pair_report{}, latency_report{};
  Profile                                 profile{Profile::normal};
  Chain                                   chain{};
  bool                                    trace{}, late_word{};
  SC_HAS_PROCESS(Bench);
  Bench(sc_core::sc_module_name name, TensorMemoryConfig c) : sc_module(name), tm("tm", c), cfg(c) {
    smem.clk(clk);
    smem.reset(reset);
    bus.bind(smem);
    side.bind(smem, 1);
    tm.clk(clk);
    tm.reset(reset);
    warp.init(parts, [&](const char* name, std::size_t p) {
      return new TmemWarpPort(name, tm.partitions[p]);
    });
    for (auto& w : warp) {
      w.clk(clk);
      w.reset(reset);
    }
    SC_METHOD(tick);
    sensitive << clk.posedge_event();
    dont_initialize();
  }
  void cycle() {
    clk = false;
    sc_core::sc_start(1, sc_core::SC_NS);
    clk = true;
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void begin() {
    if (!step)
      feed.emplace(work.n, work.steps, work.slots, addr, work.prefetch.value_or(APrefetch::off));
    feed->chain      = chain != Chain::off;
    feed->prefetch_b = chain == Chain::early_b || chain == Chain::prefix;
    require(feed->step == step, "A/B 步错位");
    for (unsigned p = 0; p < parts; ++p) {
      slices[p].emplace(p, cfg.width(), work);
      metrics[p].run = 0;
    }
  }
  // 固定压力向上取整到整个 warp 搬运指令。默认 .x16 每笔 512 字。
  unsigned count() const {
    if (work.tile())
      return work.n / work.fragment;
    return (work.n * work.steps + work.fragment - 1) / work.fragment;
  }
  static std::vector<Fp32Bits> pattern(unsigned part, unsigned packet) {
    return std::vector<Fp32Bits>(32 * 16, 0x3f800000u + part * 16 + packet);
  }
  void traffic(unsigned p) {
    if (work.traffic == Traffic::idle)
      return;
    auto& w      = warp[p];
    bool  active = work.fixed() ? t >= work.warm() && sent[p] < count() : !ack;
    if (work.traffic == Traffic::pulse_read || work.traffic == Traffic::pulse_write)
      active &= (t + 7 * p) % 53 == 0;
    if (active && w.requests.free()) {
      unsigned   i      = sent[p]++;
      const auto offset = work.tile() ? i * work.fragment : work.warp_offset;
      require(w.requests.send(
                  {other,
                   {p, offset, work.fragment},
                   work.write(p) ? (work.tile() ? pattern(p, i) : regs) : std::vector<Fp32Bits>{},
                   i}),
              "warp 发送失败");
    }
    WarpCompletion result;
    if (w.results.receive(result)) {
      unsigned   i     = done[p]++;
      const bool valid = work.write(p)
                             ? result.data.empty()
                             : (work.tile() ? result.data == pattern(p, i) : result.data == zeros);
      require(result.tag == i && valid, "warp 完成错误");
      warp_end     = t + 1;
      warp_latency = std::max(warp_latency, static_cast<unsigned>(result.available - result.start));
    }
  }
  void tick() {
    if (reset.read()) {
      side_sent = side_done = slot_wait = b_peak = a_ready = b_ready = beats = 0;
      first_ack = next_fire = first_last = 0;
      feed.reset();
      t = step = ack = warp_end = warp_latency = 0;
      metrics                                  = {};
      sent                                     = {};
      done                                     = {};
      for (auto& s : slices)
        s.reset();
      return;
    }
    for (unsigned p = 0; p < parts; ++p)
      traffic(p);
    if (work.pressure) {
      if (t >= work.warm() + work.side_delay && !ack && side.reads.free() >= 32) {
        for (unsigned i = 0; i < 32; ++i) {
          require(side.reads.send({side_sent++, other_addr + 4 * i}), "SMEM 旁路请求失败");
        }
      }
      MemoryResponse r;
      while (side.read_results.receive(r)) {
        require(r.tag < side_sent && r.address == other_addr + 4 * (r.tag % 32) &&
                    r.value == r.tag % 32 + 1,
                "SMEM 旁路数据错误");
        ++side_done;
      }
    }
    if (t >= work.warm() && !ack) {
      const unsigned now = t - work.warm() + 1;
      feed->send(bus, now);
      bool all = true;
      for (unsigned p = 0; p < parts; ++p) {
        const bool stall = work.stall && p == 0 && now <= 190;
        all &= slices[p]->advance(*feed, tm.partitions[p], h, r, step, now, stall, metrics[p]);
      }
      if (step == 1 && !next_fire)
        for (auto& p : slices)
          if (p->issued)
            next_fire = now;
      feed->receive(bus, now);
      if (feed->chain) {
        auto       retired = work.steps;
        const auto per     = work.n / 2;
        for (auto& v : slices) {
          retired = std::min(retired, v->prefix.next / per);
          if (v->issued > per && !next_fire)
            next_fire = now;
          first_last = std::max(first_last, v->probe.times[per - 1].fire);
        }
        if (retired && !first_ack)
          first_ack = now;
        feed->retired = retired;
      }
      if (all) {
        feed->retire();
        if (!step && !feed->chain) {
          first_ack = now;
          for (auto& m : metrics)
            first_last = std::max(first_last, m.last);
        }
        slot_wait = feed->blocked;
        b_peak    = feed->high;
        beats     = feed->beats;
        a_ready   = feed->a_ready;
        b_ready   = feed->b_ready;
        if (feed->chain || ++step == work.steps)
          ack = now;
        else
          begin();
      }
    }
    ++t;
  }
  void configure(Work& w) const {
    auto& a   = w.timing;
    a.read    = cfg.read_latency;
    a.window  = cfg.pending / 64;
    a.lead    = a.read - (profile == Profile::tight);
    a.tickets = a.lead + 6;
    a.rows    = a.lead + 3 - a.read;
    w.depth   = a.lead + 10;
    switch (profile) {
      case Profile::fewer_tickets:
        --a.tickets;
        break;
      case Profile::fewer_rows:
        --a.rows;
        break;
      case Profile::fewer_d:
        --w.depth;
        break;
      case Profile::old_limits:
        a.tickets = 8;
        w.depth   = 12;
        break;
      case Profile::fewer_b:
        w.slots = a.lead + 6;
        break;
      case Profile::min_b:
        w.slots = a.lead + 7;
        break;
      default:
        break;
    }
  }
  void run(Work w, unsigned abort = 0) {
    if (latency_report)
      configure(w);
    reset = true;
    cycle();
    reset = false;
    require(!tm.allocated_bytes() && !smem.statistics().allocated_bytes, "复位后存储残留");
    w.chain     = chain;
    w.late_word = late_word;
    work        = w;
    r           = make_request(128, w.n, 16 * w.steps, w.load, w.stall);
    require(!w.slots || (w.wide && !w.hot), "受限供数要求八路列对顺序");
    regs.assign(32 * w.fragment, 0x44123456u);
    zeros.assign(32 * w.fragment, 0);
    if (w.slots) {
      auto packed = pack_operands(r);
      addr        = smem.allocate(4 * packed.size());
      smem.initialize(addr, packed);
      if (w.pressure) {
        std::array<std::uint32_t, 32> pattern{};
        for (unsigned i = 0; i < 32; ++i)
          pattern[i] = i + 1;
        other_addr = smem.allocate(128);
        smem.initialize(other_addr, pattern);
      }
    }
    // 单块搬运按列推进，每个分区 16 笔 .x16，遍历另一个完整 128 KiB 分配。
    if (w.tile()) {
      require(w.n == 256 && w.fragment == 16 && !w.warp_offset, "单块搬运要求 N256 .x16");
      other = tm.allocate(256, 2);
      if (!w.write(0))
        for (unsigned p = 0; p < parts; ++p)
          for (unsigned i = 0; i < count(); ++i)
            tm.initialize(other, {32 * p, i * 16, 32, 16}, pattern(p, i));
    } else
      other = tm.reserve(2);
    h = tm.allocate(std::max(32u, std::bit_ceil(w.n)), 1);
    TmemLayout layout{0, 0, 128, w.n};
    if (w.load)
      tm.initialize(h, layout, r.c);
    begin();
    std::array<std::uint64_t, parts> last{};
    std::array<unsigned, parts>      gap{};
    unsigned                         service = 0, max_gap = 0;
    while (!ack || sent != done || (w.fixed() && sent[0] < count())) {
      require(t < 10000, "服务实验超时");
      cycle();
      if (abort && t == work.warm() + abort)
        return;
      for (unsigned p = 0; p < parts; ++p) {
        auto s     = tm.partitions[p].statistics();
        auto total = s.client_reads[1] + s.client_writes[1];
        auto delta = total - last[p];
        last[p]    = total;
        if (t > w.warm() && (!ack || t == work.warm() + ack)) {
          service += delta;
          gap[p]  = delta ? 0 : gap[p] + 1;
          max_gap = std::max(max_gap, gap[p]);
        }
      }
    }
    require(tm.snapshot(h, layout) == evaluate_fp16_sm(r.shape, r.a, r.b, r.c, r.mode),
            "FP32 参考不匹配");
    const auto both = t - work.warm();
    while (side_sent != side_done) {
      require(t < 10000, "SMEM 旁路超时");
      cycle();
    }
    const auto sm = smem.statistics();
    require(sm.client_reads[0] == (w.slots ? 8 * (128 + w.n) * w.steps : 0) &&
                sm.client_reads[1] == side_sent && !bus.read_results.available(),
            "SMEM 流量错误");
    std::uint64_t mma_access = 0, warp_access = 0, partial = 0;
    unsigned      ab_hold = 0;
    unsigned peak = 0, wait = 0, back = 0, full = 0, issued = 0, c_age = 0, c_peak = 0, d_peak = 0,
             credits = 0;
    unsigned first = UINT32_MAX, last_issue = 0, longest = UINT32_MAX, peer_gap = 0;
    for (unsigned p = 0; p < parts; ++p) {
      auto& part = tm.partitions[p];
      auto  s    = part.statistics();
      require(part.idle() && s.client_reads[0] == 32 * w.n * (w.steps - !w.load) &&
                  s.client_writes[0] == 32 * w.n * w.steps &&
                  last[p] == 32ull * w.fragment * done[p] && (!w.fixed() || done[p] == count()),
              "TMEM 端口未排空或流量不守恒");
      if (w.tile() && w.write(p)) {
        for (unsigned i = 0; i < count(); ++i)
          require(tm.snapshot(other, {32 * p, i * 16, 32, 16}) == pattern(p, i), "独立块写入错误");
      } else if (w.write(p))
        require(tm.snapshot(other, {32 * p, w.warp_offset, 32, w.fragment}) == regs,
                "warp 写入错误");
      if (cfg.service == TmemService::pair64) {
        const auto physical = part.pair_statistics();
        const auto m        = physical.reads[0] + physical.writes[0],
                   v        = physical.reads[1] + physical.writes[1];
        const auto split    = physical.partial_reads[1] + physical.partial_writes[1];
        require(!physical.write_collisions && !physical.partial_reads[0] &&
                    !physical.partial_writes[0] &&
                    2 * m == s.client_reads[0] + s.client_writes[0] && 2 * v == last[p] + split &&
                    (w.warp_offset || w.fragment == 1 || !split),
                "列对读写或物理端口计数错误");
        mma_access += m;
        warp_access += v;
        partial += split;
      } else if (pair_report) {
        mma_access += s.client_reads[0] + s.client_writes[0];
        warp_access += last[p];
      }
      auto& m = metrics[p];
      require(m.issue == 32 * w.n * w.steps / cfg.width(), "发射数量错误");
      first      = std::min(first, m.first);
      last_issue = std::max(last_issue, m.last);
      longest    = std::min(longest, m.longest);
      issued += m.issue;
      peak     = std::max(peak, static_cast<unsigned>(s.peak_pending_writes));
      peer_gap = std::max(peer_gap, static_cast<unsigned>(s.client_max_gap[1]));
      ab_hold += m.ab_hold;
      wait += m.c_hold;
      back += m.d_hold;
      full += m.d_full;
      c_age   = std::max(c_age, m.c_age);
      c_peak  = std::max(c_peak, m.peak_c);
      d_peak  = std::max(d_peak, m.peak_d);
      credits = std::max(credits, m.peak_credit);
    }
    const bool saturated =
        w.traffic == Traffic::read || w.traffic == Traffic::write || w.traffic == Traffic::split;
    if (w.wide)
      require(
          credits <= w.depth && d_peak <= w.depth && issued * cfg.width() == 128 * w.n * w.steps,
          "宽阵列资源或发射守恒错误");
    if (w.prefetch) {
      require(w.slots && feed->early_lines <= 128 * (w.steps - 1) &&
                  feed->early_words <= 8 * feed->early_lines &&
                  (feed->chain || w.steps == 1 || next_fire >= first_ack + 7 + w.timing.lead) &&
                  (!feed->first_early || feed->first_early >= feed->first_release),
              "预取时序或字数错误");
      if (*w.prefetch == APrefetch::off || w.steps == 1)
        require(!feed->early_lines && beats == w.steps * (32 + w.n / 2), "意外预取");
      if (!latency_report &&
          (*w.prefetch == APrefetch::packed || *w.prefetch == APrefetch::guarded) && w.n == 256 &&
          w.steps > 1 && w.traffic == Traffic::idle && !w.pressure && !w.stall && w.slots == 12)
        require(ack == (32 * w.n / cfg.width() + 22) * w.steps + 32 && next_fire == first_ack + 9 &&
                    feed->early_words == 1024 * (w.steps - 1),
                "满宽无竞争预取未覆盖 A");
    }
    if (w.prefetch.value_or(APrefetch::off) == APrefetch::off && w.slots && !w.pressure &&
        w.traffic == Traffic::idle && !w.stall && w.load) {
      const bool     full     = cfg.width() == 64;
      const bool     adequate = w.depth >= (full ? 12u : 6u) && w.slots >= (full ? 9u : 5u);
      const unsigned best     = (32 * w.n / cfg.width() + 54) * w.steps;
      require(
          a_ready == 36 && b_ready == 38 && first == 41 && (adequate ? ack == best : ack >= best),
          "受限供数启动或满发周期异常");
      if (w.n == 256 && !adequate)
        require(ack > best, "未能复现低于满发门限的气泡");
    }
    if (!w.slots && w.depth >= 12 && w.traffic == Traffic::idle && w.load)
      require(ack == (32 * w.n / cfg.width() + 16) * w.steps, "空载额外停顿");
    if (w.hot && saturated)
      require(cfg.protect_warp ? max_gap <= 9 : max_gap >= 100, "同侧 bank 长等待反例变化");
    if (saturated && !w.stall && cfg.service == TmemService::window64)
      require(max_gap <= cfg.mma_cycles, "连续搬运未获补偿");
    std::cout << cfg.width() << ',' << cfg.mma_cycles << ',' << cfg.warp_cycles << ',' << w.n << ','
              << w.steps << ',' << w.load << ',' << static_cast<unsigned>(w.traffic) << ','
              << w.phase << ',' << w.stall << ',' << first << ',' << last_issue << ',' << ack << ','
              << 3.0 * 128 * w.n * w.steps * 16 / ack << ',' << longest << ',' << issued << ','
              << c_age << ',' << c_peak << ',' << d_peak << ',' << credits << ',' << peak << ','
              << wait << ',' << back << ',' << full << ',' << service << ','
              << service / (4.0 * ack) << ',' << (saturated ? max_gap : 0) << ',' << peer_gap << ','
              << warp_latency << ',' << (w.fixed() ? warp_end - w.warm() : 0) << ','
              << (w.fixed() ? both : 0) << ',' << cfg.protect_warp << ',' << w.hot;
    if (w.wide)
      std::cout << ',' << w.slots << ',' << w.depth << ',' << w.pressure << ','
                << sm.client_reads[0] << ',' << sm.client_reads[1] << ',' << a_ready << ','
                << b_ready << ',' << beats << ',' << slot_wait << ',' << b_peak << ',' << ab_hold;
    if (w.prefetch)
      std::cout << ',' << static_cast<unsigned>(*w.prefetch) << ',' << feed->first_release << ','
                << feed->first_early << ',' << feed->early_lines << ',' << feed->early_words << ','
                << feed->packed_beats << ',' << first_last << ',' << first_ack << ',' << next_fire
                << ',' << w.side_delay << ',' << feed->guard_at;
    if (pair_report)
      std::cout << ',' << cfg.banks << ',' << w.warp_offset << ',' << mma_access << ','
                << warp_access << ',' << partial << ',' << w.fragment;
    if (latency_report) {
      const auto& a    = w.timing;
      unsigned    meta = 0, row = 0, tm_hold = 0, tickets = 0;
      for (auto& m : metrics) {
        meta += m.meta_hold;
        row += m.row_hold;
        tm_hold += m.tm_hold;
        tickets = std::max(tickets, m.ticket_peak);
      }
      if (!feed->chain && w.n == 256 && w.load && !w.stall && !w.pressure &&
          w.traffic == Traffic::idle) {
        const auto best   = 32 + (128 + 18 + a.lead + cfg.write_latency) * w.steps;
        const bool enough = a.window >= std::max(cfg.read_latency, cfg.write_latency) + 1 &&
                            a.tickets >= a.lead + 6 && a.rows >= a.lead + 3 - a.read &&
                            w.depth >= a.lead + 10 && w.slots >= a.lead + 7;
        require(enough ? ack == best && longest == 128 : ack > best, "列对延迟或满发资源边界异常");
      }
      std::cout << ',' << a.read << ',' << cfg.write_latency << ',' << cfg.pending << ','
                << static_cast<unsigned>(profile) << ',' << a.lead << ',' << a.tickets << ','
                << a.rows << ',' << a.lead + 1 - a.read << ',' << tickets << ',' << meta << ','
                << row << ',' << tm_hold;
    }
    if (feed->chain) {
      unsigned   dependency = 0, hole = 0, third = 0, fifth = 0, next_book = 0;
      const auto per = w.n / 2;
      for (auto& v : slices) {
        auto& log        = v->probe;
        auto  first_seen = [](unsigned a, unsigned b) {
          return !a ? b : (!b ? a : std::min(a, b));
        };
        third = first_seen(third, log.third);
        fifth = first_seen(fifth, log.fifth);
        dependency += log.dependency;
        hole = std::max(hole, log.hole);
        if (w.steps > 1)
          next_book = first_seen(next_book, log.times[per].request);
        if (trace)
          for (unsigned i = 0; i < v->groups; ++i) {
            auto& x = log.times[i];
            std::cerr << v->part << ',' << i / per << ',' << i % per << ',' << x.request << ','
                      << x.sample << ',' << x.fire << ',' << x.commit << ',' << x.ack << '\n';
          }
      }
      if (w.n == 256 && !w.pressure && !w.stall && w.traffic == Traffic::idle) {
        unsigned gap = chain == Chain::drain ? 24 : chain == Chain::early_b ? 18 : 0;
        require(ack == 56 + 128 * w.steps + gap * (w.steps - 1) && first == 42 &&
                    first_ack == 184 && (w.steps == 1 || next_fire == first_last + 1 + gap),
                "跨步空载时序不符");
      }
      if (late_word) {
        require(hole >= 1 && slices[0]->probe.times[0].ack == 100, "确认空洞未触发");
        if (w.steps == 1)
          require(ack == 100 + per - 1, "尾端补洞未逐拍退休");
        else
          require(slices[0]->probe.times[per].request > 100, "延迟确认未截住 C");
      }
      std::cout << ',' << static_cast<unsigned>(chain) << ','
                << static_cast<unsigned>(cfg.pair_ports) << ',' << feed->second_request << ','
                << feed->second_ready << ',' << next_book << ',' << dependency << ',' << hole << ','
                << third << ',' << fifth << ',' << late_word;
    }
    std::cout << '\n';
    tm.release(h);
    tm.release(other);
  }
};
}
int sc_main(int argc, char** argv) {
  try {
    const bool quick      = argc == 2 && std::string(argv[1]) == "--test";
    const bool feed_test  = argc == 2 && std::string(argv[1]) == "--feed-test";
    const bool pairs_test = argc == 2 && std::string(argv[1]) == "--pair64-test";
    const bool chain_test = argc == 3 && std::string(argv[1]) == "--chain-test";
    const bool trace      = argc == 3 && std::string(argv[1]) == "--chain-trace";
    const bool chained    = chain_test || trace || (argc == 3 && std::string(argv[1]) == "--chain");
    Chain      chain      = Chain::off;
    PairPorts  ports      = PairPorts::two_read_two_write;
    if (chained) {
      const std::string_view name = argv[2];
      chain                       = Chain::prefix;
      if (name == "drain")
        chain = Chain::drain;
      else if (name == "b")
        chain = Chain::early_b;
      else if (name == "2r1w")
        ports = PairPorts::two_read_one_write;
      else if (name == "1r1w")
        ports = PairPorts::one_read_one_write;
      else
        require(name == "prefix", "跨步模式为 drain/b/prefix/2r1w/1r1w");
    }
    const bool latency_test = (argc == 4 || argc == 5) && std::string(argv[1]) == "--latency-test";
    const bool tight        = argc == 4 && std::string(argv[1]) == "--latency-tight";
    const bool latency =
        chained || tight || latency_test || (argc == 4 && std::string(argv[1]) == "--latency");
    const bool pairs = latency || pairs_test || (argc == 2 && std::string(argv[1]) == "--pair64");
    const bool prefetch_test = chain_test || latency_test || pairs_test ||
                               (argc == 2 && std::string(argv[1]) == "--prefetch-test");
    const bool prefetch =
        pairs || prefetch_test || (argc == 2 && std::string(argv[1]) == "--prefetch");
    const bool wide = prefetch || feed_test || (argc == 2 && std::string(argv[1]) == "--feed");
    require(quick || wide || argc == 1,
            "tmem_service "
            "[--test|--feed|--feed-test|--prefetch|--prefetch-test|--pair64|--pair64-test|--"
            "latency R W|--latency-tight R W|--latency-test R W [pending]|--chain[-test|-trace] "
            "drain/b/prefix/2r1w/1r1w]");
    std::vector<std::unique_ptr<Bench>> benches;
    auto                                add = [&](TensorMemoryConfig cfg) {
      benches.push_back(std::make_unique<Bench>(sc_core::sc_gen_unique_name("bench"), cfg));
    };
    for (unsigned i = 0; i < 5; ++i) {
      auto bad = TensorMemoryConfig::shared32();
      if (i == 0)
        bad.mma_width = 64;
      if (i == 1)
        bad.pending = 95;
      if (i == 2)
        bad.write_latency = 3;
      if (i == 3)
        bad.mma_cycles = 1;
      if (i == 4)
        bad.mode = BankPortMode::shared;
      bool rejected = false;
      try {
        bad.validate();
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, "非法配置未拒绝");
    }
    for (unsigned i = 0; i < 2; ++i) {
      bool rejected = false;
      try {
        (void)TensorMemoryConfig::window64(i, 1 - i);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, "空补偿或空计算窗口未拒绝");
    }
    if (chained) {
      auto cfg       = TensorMemoryConfig::pair64(3, 3);
      cfg.pair_ports = ports;
      add(cfg);
    } else if (latency) {
      auto number = [](std::string_view s) {
        unsigned   n{};
        const auto end  = s.data() + s.size();
        auto [pos, err] = std::from_chars(s.data(), end, n);
        require(err == std::errc{} && pos == end, "延迟和信用必须是无符号整数");
        return n;
      };
      auto cfg = TensorMemoryConfig::pair64(number(argv[2]), number(argv[3]));
      if (argc == 5)
        cfg.pending = number(argv[4]);
      require(cfg.pending % 64 == 0, "整批实验要求每源每方向信用为 64 字的整数倍");
      cfg.validate();
      add(cfg);
    } else if (pairs)
      add(TensorMemoryConfig::pair64());
    else
      add(TensorMemoryConfig::shared32());
    if (!wide)
      add(TensorMemoryConfig::shared32(false));
    for (auto [mma, warp] : std::array<std::pair<unsigned, unsigned>, 6>{
             {{8, 8}, {16, 16}, {32, 32}, {16, 8}, {32, 8}, {64, 8}}})
      if (!latency &&
          (wide ? (mma == 16 && warp == 8) : (!quick || mma == 16 || (mma == 64 && warp == 8))))
        add(TensorMemoryConfig::window64(mma, warp));
    std::cout << "width,mma,warp,n,steps,load,traffic,phase,stall,first,last,ack,GFLOPs,min_run,"
                 "issues,c_age,c_rows,d_rows,d_credit,pending_d,c_hold,d_hold,d_full,peer_words,"
                 "peer_per_part,gap,queued_gap,warp_latency,warp_ack,both,protect,hot";
    if (wide)
      std::cout << ",slots,depth,pressure,sm_words,side_words,a_ready,b_ready,beats,slot_wait,b_"
                   "peak,ab_hold";
    if (prefetch)
      std::cout << ",prefetch,release_a,first_early,early_lines,early_words,packed_beats,first_"
                   "last,first_ack,next_fire,side_delay,guard_at";
    if (pairs)
      std::cout << ",banks,warp_offset,mma_access,warp_access,partial,fragment";
    if (latency)
      std::cout << ",read_lat,write_lat,pending,profile,lead,tickets,rows,slack,ticket_peak,meta_"
                   "hold,row_hold,tm_hold";
    if (chained)
      std::cout
          << ",chain,ports,b1_request,b1_ready,c1_request,dep_hold,reorder,over2,over4,late_word";
    std::cout << '\n';
    for (auto& b : benches) {
      using T = Traffic;
      if (chained) {
        b->chain       = chain;
        b->pair_report = b->latency_report = true;
        b->trace                           = trace;
        if (trace) {
          std::cerr << "part,step,pair,book,sample,fire,commit,ack\n";
          b->run({256, 2, T::idle, 0, true, false, false, true, 12, 13, false, APrefetch::guarded});
          continue;
        }
      } else if (latency) {
        b->pair_report = b->latency_report = true;
        auto probe                         = [&](Profile profile, T traffic = T::idle) {
          b->profile = profile;
          b->run({256, 2, traffic, 0, true, false, false, true, 12, 12, false, APrefetch::guarded});
        };
        if (!tight && argc != 5)
          for (auto p : {Profile::tight, Profile::fewer_tickets, Profile::fewer_rows,
                         Profile::fewer_d, Profile::old_limits, Profile::fewer_b, Profile::min_b})
            probe(p);
        if (latency_test) {
          probe(Profile::normal, T::fixed_read);
          probe(Profile::normal, T::fixed_write);
        }
        b->profile = tight ? Profile::tight : Profile::normal;
      } else if (pairs) {
        b->pair_report = true;
        // 同一批字数，不同 warp 指令宽度。小片段对非对齐的半字访问更敏感。
        for (unsigned n : {128u, 256u})
          for (unsigned fragment : {1u, 2u, 4u})
            for (unsigned offset : {0u, 1u})
              for (auto t : {T::fixed_read, T::fixed_write}) {
                if (pairs_test && (n != 256 || fragment != 2 || t != T::fixed_read))
                  continue;
                b->run({n, 2, t, 0, true, false, false, true, 12, 12, false, APrefetch::guarded, 0,
                        offset, fragment});
              }
        for (unsigned n : {128u, 256u})
          for (bool pressure : {false, true})
            for (auto t : {T::read, T::write, T::split, T::fixed_read, T::fixed_write}) {
              if (pairs_test && (pressure || n == 128 || t == T::split))
                continue;
              b->run({n, 2, t, 0, true, false, false, true, 12, 12, pressure, APrefetch::guarded, 0,
                      1});
            }
        if (b->cfg.service != TmemService::pair64)
          continue;
      }
      if (prefetch) {
        const bool     full = b->cfg.width() == 64;
        const unsigned d    = full ? 12 : 6;
        for (auto mode : {APrefetch::off, APrefetch::gap, APrefetch::packed, APrefetch::guarded}) {
          if (pairs && mode != APrefetch::guarded)
            continue;
          auto run = [&](unsigned n, unsigned steps, T traffic, unsigned phase = 0,
                         bool pressure = false, bool stall = false, bool load = true,
                         unsigned abort = 0) {
            b->run({n, steps, traffic, phase, load, stall, false, true, 12, d, pressure, mode},
                   abort);
          };
          for (unsigned abort : {45u, 77u, 180u, 317u})
            run(256, 3, T::idle, 0, false, false, true, abort);
          if (chained) {
            run(256, 3, T::fixed_write, 0, false, false, false, 169);
            run(256, 3, T::fixed_read, 0, false, false, true, 171);
          }
          run(256, 1, T::idle);
          run(256, 2, T::idle);
          run(24, 3, T::split, 7, true, true, false);
          run(8, 4, T::read, 2, true);
          run(256, 2, T::fixed_write, 5, true);
          if (chained) {
            run(256, 3, T::idle);
            if (chain_test) {
              run(256, 2, T::fixed_read);
              run(256, 2, T::fixed_write);
            }
            for (auto t : {T::tile_read, T::tile_write}) {
              run(256, 2, t);
              if (!chain_test) {
                run(256, 1, t);
                run(256, 21, t);
              }
            }
            run(256, 3, T::fixed_write, 0, false, true, false);
            b->late_word = true;
            run(8, 1, T::idle);
            run(8, 3, T::idle);
            b->late_word = false;
            if (!chain_test) {
              run(256, 4, T::idle);
              run(256, 8, T::idle);
              run(256, 10, T::idle);
              for (auto t : {T::fixed_read, T::fixed_write, T::read, T::write})
                run(256, 21, t);
            }
          }
          if (prefetch_test)
            continue;
          run(256, 21, T::idle);
          run(8, 60, T::idle);
          for (auto t : {T::idle, T::read, T::write, T::split, T::fixed_read, T::fixed_write}) {
            for (unsigned n : {8u, 24u, 64u, 128u, 256u}) {
              if (t != T::idle || n != 256)
                run(n, 2, t);
              run(n, 2, t, 0, true);
            }
            b->run({256, 2, t, 0, true, false, false, true, 12, d, true, mode, 80});
            run(256, 3, t, 5, false, true);
            run(256, 3, t, 5, true, true);
            run(128, 4, t, 11, true, false, false);
            if (full && (t == T::split || t == T::fixed_read || t == T::fixed_write))
              for (unsigned phase = 1; phase < 24; ++phase)
                run(256, 2, t, phase);
          }
        }
        continue;
      }
      if (wide) {
        for (unsigned abort : {2u, 37u, 75u})
          b->run({256, 2, T::split, 0, true, false, false, true, 8, 12, true}, abort);
        const unsigned compact = b->cfg.width() == 32 ? 6 : 12;
        for (auto traffic : {T::idle, T::read, T::write, T::fixed_read, T::fixed_write, T::split}) {
          auto run = [&](unsigned slots, unsigned depth = 16, unsigned phase = 0,
                         bool pressure = false, unsigned steps = 1, unsigned n = 256,
                         bool stall = false, bool load = true) {
            b->run({n, steps, traffic, phase, load, stall, false, true, slots, depth, pressure});
          };
          run(0);
          run(32);
          run(12, compact);
          run(8, 8, 7, true, 3, 24, true, false);
          if (feed_test) {
            if (traffic == T::idle) {
              const unsigned min_slots = compact == 6 ? 5 : 9;
              run(min_slots, compact);
              run(min_slots - 1, compact);
              run(min_slots, compact - 1);
            }
            continue;
          }
          // 同一启动时刻逐项对比 32 对 B + 16 行 D 和缩小后的两种服务配置。
          for (unsigned phase = 1; phase < 24; ++phase) {
            run(32, 16, phase);
            run(12, compact, phase);
          }
          for (unsigned n : {8u, 24u, 64u, 128u}) {
            run(32, 16, 0, false, 1, n);
            run(12, compact, 0, false, 1, n);
          }
          for (bool pressure : {false, true}) {
            for (unsigned slots : {4u, 5u, 8u, 9u, 10u, 12u, 16u, 32u})
              if (pressure || slots != 32)
                run(slots, 16, 0, pressure);
            for (unsigned depth : {5u, 6u, 8u, 10u, 11u, 12u, 14u, 16u, 20u}) {
              run(16, depth, 3, pressure, 2);
              if (!pressure && depth != 16)
                run(32, depth);
            }
            for (bool stall : {false, true}) {
              if (!pressure && !stall)
                continue;
              run(12, compact, 5, pressure, 1, 256, stall);
              run(32, 16, 5, pressure, 1, 256, stall);
              if (stall) {
                // 分别恢复 B 容量和 D 深度，隔离确认停收时的退化。
                run(32, compact, 5, pressure, 1, 256, true);
                run(12, 16, 5, pressure, 1, 256, true);
              }
            }
          }
        }
        continue;
      }
      if (b->cfg.service == TmemService::shared32) {
        for (auto traffic : {T::read, T::write, T::fixed_read, T::fixed_write})
          b->run({256, 1, traffic, 0, true, false, true});
        if (!b->cfg.protect_warp)
          continue;
      }
      for (unsigned abort : {2u, 13u, 57u})
        b->run({256, 2, T::read}, abort);
      for (auto traffic : {T::idle, T::read, T::write, T::pulse_read, T::pulse_write, T::fixed_read,
                           T::fixed_write, T::split}) {
        b->run({256, 1, traffic});
        if (quick)
          continue;
        b->run({256, 2, traffic, 3});
        b->run({256, 1, traffic, 0, false});
        for (unsigned n : {8u, 24u, 64u, 128u})
          b->run({n, 1, traffic});
        if (traffic == T::read || traffic == T::write || traffic == T::fixed_read ||
            traffic == T::fixed_write)
          for (unsigned phase : {1u, 7u, 15u, 31u, 63u})
            b->run({256, 1, traffic, phase});
      }
      b->run({24, 3, T::split, 11, false, true});
      b->run({256, 1, T::write, 5, true, true});
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
