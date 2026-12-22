#include <tcmodel/cmodel/sm/tc_sm_datapath.hpp>
#include "../tensor_core/fp16_partition.hpp"
#include "sm_feed.hpp"
#ifdef TCMODEL_TC_MX32
#include <tcmodel/cmodel/tc_frontend/scoreboard/tc_scoreboard.hpp>
#include "../tensor_core/scale_feed/scale_feed.hpp"
#endif
namespace tcmodel {
namespace {
using namespace resident;
struct SmJob {
  TmemAllocation               h;
  WideFeed                     feed;
  std::array<Fp16Partition, 4> pipe;
  unsigned                     run{};
#ifdef TCMODEL_TC_MX32
  struct Scales {
    ScaleWindow            window;
    std::vector<ScaleFeed> parts;
#ifdef TCMODEL_TC_UE4
    static constexpr bool mixed_four = true;
#else
    static constexpr bool mixed_four = false;
#endif
    explicit Scales(const TcWork& w) : window(w.window ? w.window->capacity() : 1, mixed_four) {
      for (unsigned p = 0; p < 4; ++p)
        parts.emplace_back(p, w.n, ScalePolicy::interleave);
    }
  };
  std::optional<Scales> scales;
#endif
  SmJob(const TcWork& w, TmemAllocation alloc, std::size_t base) : h(alloc), feed(w, base) {
#ifdef TCMODEL_TC_MX32
    if (w.sw32 && w.sw32->arithmetic.scaled())
      scales.emplace(w);
#endif
    for (auto& part : pipe)
      part.pipes.resize(std::popcount(w.lane_mask));
  }
  std::size_t addr(unsigned p, unsigned b, unsigned j) const {
    const auto& w      = feed.work;
    const auto  column = w.sw32 ? w.sw32->column : h.base;
    return TmemAddress{32 * p + j / 2, column + 2 * (b % w.per) + j % 2}.encode();
  }
  TcIssueFeedback sample(unsigned p, const TmemPort& port, TcProgress cur, unsigned pause,
                         unsigned a_step) const {
    TcIssueFeedback f;
    f.ab_ready   = feed.ready(p, cur.booked, a_step);
    f.d_ready    = pipe[p].d_size(cur.sent) != 0;
    f.read_free  = static_cast<unsigned>(port.reads.free());
    f.write_free = static_cast<unsigned>(port.writes.free());
    if (!(pause & 8)) {
      f.ack_count =
          std::min(feed.work.width, static_cast<unsigned>(port.write_results.available()));
      for (unsigned i = 0; i < f.ack_count; ++i)
        f.ack_tags[i] = port.write_results.peek_at(i).tag;
    }
#ifdef TCMODEL_TC_MX32
    if (scales)
      scales->parts[p].sample(f, cur, scales->window, false);
#endif
    return f;
  }
  unsigned advance(unsigned p, TmemPort& port, const TcCycle& cycle, Fp16SmStats& stats) {
    const auto& a                              = cycle.parts[p];
    const auto& w                              = feed.work;
    auto&       s                              = stats.parts[p];
    auto&       part                           = pipe[p];
    const auto  now                            = cycle.now;
    const auto [booked, issued, sent, retired] = a.before;
#ifdef TCMODEL_TC_EARLY12
    const ScalePayload* factors = nullptr;
#endif
#ifdef TCMODEL_TC_MX32
    // 已预约的 C 与 SF 返回互斥。先分流 SF，C 仍由原有路径完整接收。
    if (scales) {
      auto& sf = scales->parts[p];
      sf.apply(a, scales->window, port, now);
      if (sf.at(2)) {
        factors = &*sf.at(2);  // R+2 即 S1
        check(factors->step == factors->batch / w.per, "尺度步号与流水批次不匹配");
      }
    }
#endif
    if (retired == w.groups)
      return 0;
    s.ab_wait += a.ab_wait;
    s.dependency_wait += a.dependency_wait;
    s.credit_wait += a.credit_wait;
    s.write_wait += a.write_wait;
    s.peak_c_credits = std::max(s.peak_c_credits, a.c_credits);
    s.peak_d_credits = std::max(s.peak_d_credits, a.d_credits);
    if (a.load)
      for (unsigned j = 0; j < w.width; ++j)
        check(port.reads.send({booked * w.width + j, addr(p, booked, j), 0, h}), "C 预约信用失效");
    if (a.send) {
      const auto& row = part.front(sent);
      for (unsigned j = 0; j < w.width; ++j)
        check(
            port.writes.send({sent * w.width + j, addr(p, sent, j), row[j / lanes][j % lanes], h}),
            "D 发送错误");
    }
    if (a.fire) {
      check(feed.ready(p, issued, cycle.fetch.a_step), "预约后 A/B 被逐出");
      auto& step = stats.instructions[issued / w.per];
      step.first = std::min(step.first, now);
      step.last  = now;
    }
    const auto& local = feed.local[p];
#ifndef TCMODEL_TC_EARLY12
    const auto* bv = a.fire ? local.b[issued % WideFeed::pairs].data.data() : nullptr;
#endif
    const auto* c = part.read_c(a.c_read, now);
    auto*       d = part.push_due(a);
#ifdef TCMODEL_TC_EARLY12
    // R 沿选择本步控制。S0 不依赖之后可能已回收的窗口项。
    const auto mode = a.book && w.sw32 ? w.bases(booked / w.per).arithmetic : TcArithmetic{};
#else
    const ArrayControl<Fp16Timing::latency> control(a.stages, w.skip);
#endif
    for (unsigned l = 0; l < part.pipes.size(); ++l) {
#ifdef TCMODEL_TC_EARLY12
      auto& lane = part.pipes[l];
      lane.advance(a, c ? &(*c)[l] : nullptr, d ? &(*d)[l] : nullptr, factors, l);
      if (a.book) {
        const auto* head = booked % w.per ? nullptr : &local.a[l / 4].data[(l % 4) * 4];
        lane.reserve(booked, mode, a.load, head, local.b[booked % WideFeed::pairs].data.data());
      }
#else
      const auto* av = a.fire && issued % w.per == 0 ? &local.a[l / 4].data[(l % 4) * 4] : nullptr;
      part.pipes[l].tick(av, bv, control, c ? &(*c)[l] : nullptr, d ? &(*d)[l] : nullptr);
#endif
    }
    s.peak_d_rows = std::max(s.peak_d_rows, part.d_size(a.after.sent));
    // 全区均已采样旧 C，才允许回填同一行的新批。
    MemoryResponse r;
    unsigned       arrived = 0;
    while (port.read_results.receive(r)) {
      const auto j = static_cast<unsigned>(r.tag % w.width);
      check(a.c_return && r.tag / w.width == *a.c_return && r.address == addr(p, *a.c_return, j),
            "C 代次或地址错误");
      part.put_c(*a.c_return, j, r.value, now);
#ifdef TCMODEL_TC_EARLY12
      part.pipes[j / lanes].accept_c(*a.c_return, j % lanes, r.value);
#endif
      s.peak_c_rows = std::max(s.peak_c_rows, part.c_size());
      ++arrived;
    }
    check(arrived == (a.c_return ? w.width : 0), "C 未按预约返回");
    s.c_words += arrived;
    for (unsigned i = 0; i < a.ack_count; ++i) {
      check(port.write_results.receive(r) && !r.value && !r.address, "D 确认错误");
      ++s.d_words;
    }
    s.booked  = a.after.booked;
    s.issued  = a.after.issued;
    s.sent    = a.after.sent;
    s.retired = a.after.retired;
    if (s.retired != retired && s.retired % w.per == 0)
      stats.instructions[s.retired / w.per - 1].ack = now;
    if (s.retired == w.groups) {
      check(s.booked == w.groups && s.issued == w.groups && s.sent == w.groups &&
                s.d_words == w.groups * w.width && s.c_words == (w.groups - w.skip) * w.width,
            "指令链事务不守恒");
      check(!part.d_size(s.sent) && !part.c_size(), "C/D 未排空");
    }
    return a.fire ? w.width / lanes : 0;
  }
};
}
struct TcSmDatapath::Impl {
  detail::MemoryLinks  bus{"ab", 128};
  std::optional<SmJob> job;
  BankedMemory&        sm;
  TensorMemory&        tm;
  TmemAllocation       allocation;
#ifdef TCMODEL_TC_MX32
  TmemAllocation scale_a{}, scale_b{};
#endif
  Fp16SmStats stats;
  Impl(BankedMemory& s, TensorMemory& t) : sm(s), tm(t) {}
  void validate(const TcWork& w) const {
    const auto h = allocation;
    if (!w.sw32 || !tm.valid(h) || w.sw32->column < h.base ||
        w.sw32->column + w.n > h.base + h.columns || h.lanes != TmemLanes::full)
      throw std::invalid_argument("原始 MMA 需要覆盖 D 的有效整列分配");
    const auto d = w.bases(w.steps - 1);
    if (!sm.contains(d.a, 32 * w.m) || !sm.contains(d.b, 32 * w.n))
      throw std::invalid_argument("原始 MMA 的 A/B 未完整驻留 SMEM");
  }
};
TcSmDatapath::TcSmDatapath(sc_core::sc_module_name name, BankedMemory& s, TensorMemory& t,
                           unsigned client)
    : sc_module(name), data_(std::make_unique<Impl>(s, t)) {
  if (client >= s.reads.size())
    throw std::invalid_argument("SMEM 客户端越界");
  if (t.config() != TensorMemoryConfig::blackwell())
    throw std::invalid_argument("要求三拍 2R1W 列对 TMEM，每方向 256 字信用");
  data_->bus.bind(s, client);
}
TcSmDatapath::~TcSmDatapath() = default;
void TcSmDatapath::set_allocation(TmemAllocation h) {
  if (data_->job)
    throw std::logic_error("在途 TMEM 句柄不可替换");
  if (!data_->tm.valid(h) || h.lanes != TmemLanes::full)
    throw std::invalid_argument("无效的 TMEM 整列分配");
  data_->allocation = h;
}
#ifdef TCMODEL_TC_MX32
void TcSmDatapath::set_scale_allocations(TmemAllocation a, TmemAllocation b) {
  if (data_->job)
    throw std::logic_error("在途尺度句柄不可替换");
  if (!data_->tm.valid(a) || !data_->tm.valid(b) || a.lanes != TmemLanes::full ||
      b.lanes != TmemLanes::full)
    throw std::invalid_argument("尺度需要有效整列分配");
  data_->scale_a = a;
  data_->scale_b = b;
}
void TcSmDatapath::bind_scale(const TcInstruction& raw, unsigned step) {
  auto&      job   = data_->job.value();
  auto&      w     = job.feed.work;
  const auto d     = TcDecodedCommand::decode(raw);
  const auto bases = w.bases(step);
  check(job.scales && step + 1 == w.steps && d.status == TcDecodeStatus::executable &&
            d.idesc.block_scaled() && d.m == w.m && d.n == w.n && d.a.base == bases.a &&
            d.b.base == bases.b && d.d.column == bases.column &&
            TcArithmetic::from(d) == bases.arithmetic &&
            raw.enable_input_d == (step > 0 || !w.skip),
        "尺度与 MMA 指令不匹配");
  job.scales->window.push(
      ScaleBinding(data_->tm, raw, step, data_->scale_a, data_->scale_b, job.h));
}
void TcSmDatapath::release_scale() {
  data_->job.value().scales.value().window.pop(data_->tm);
}
#endif
void TcSmDatapath::begin(const TcWork& w) {
  data_->validate(w);
  start(w, data_->allocation, 0);
}
void TcSmDatapath::extend(const TcWork& w) {
  data_->validate(w);
  data_->stats.instructions.emplace_back();
}
void TcSmDatapath::start(const TcWork& w, TmemAllocation h, std::size_t base) {
  data_->stats = {};
  data_->stats.instructions.resize(w.steps);
  data_->job.emplace(w, h, base);
}
void TcSmDatapath::cancel() {
  data_->job.reset();
  data_->stats      = {};
  data_->allocation = {};
#ifdef TCMODEL_TC_MX32
  data_->scale_a = data_->scale_b = {};
#endif
}
void TcSmDatapath::retire() {
#ifdef TCMODEL_TC_MX32
  auto& job = data_->job.value();
  if (job.scales) {
    if (!job.feed.work.window)
      release_scale();
    check(job.scales->window.empty(), "尺度完成握手缺失");
    for (const auto& part : job.scales->parts)
      check(part.drained(), "尺度未排空");
  }
#endif
  data_->job.reset();
}
TcSmemCredit TcSmDatapath::credit() const {
  return {data_->bus.reads.free(), data_->bus.reads.capacity()};
}
TcIssueFeedback TcSmDatapath::sample(unsigned p, TcProgress progress, unsigned pause,
                                     unsigned a_step) const {
  return data_->job->sample(p, data_->tm.partitions[p].ports[0], progress, pause, a_step);
}
void TcSmDatapath::apply(const TcCycle& cycle) {
  auto& j     = *data_->job;
  auto& stats = data_->stats;
  j.feed.send(data_->bus, cycle.fetch);
  unsigned active = 0;
  for (unsigned p = 0; p < 4; ++p)
    active += j.advance(p, data_->tm.partitions[p].ports[0], cycle, stats);
  j.feed.receive(data_->bus, cycle.fetch.a_step);
  ++stats.issue_cycles[active];
  j.run              = active == 32 ? j.run + 1 : 0;
  stats.max_full_run = std::max(stats.max_full_run, j.run);
  stats.smem_words   = j.feed.words;
  stats.peak_b_pairs = std::max(stats.peak_b_pairs, cycle.fetch.b_occupied);
  stats.slot_wait += cycle.fetch.blocked;
  if (cycle.complete)
    j.feed.retire();
}
const Fp16SmStats& TcSmDatapath::counters() const {
  return data_->stats;
}
}
