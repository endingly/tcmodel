#include <bitset>
#include <deque>
#include <tcmodel/cmodel/fp16_partition.hpp>
#include "resident_pack.hpp"
#include "stream_job.hpp"

namespace tcmodel {
using namespace resident;
namespace {
struct Assembly {
  Line               data{};
  std::bitset<lanes> mask;
};

struct Pipe {
  unsigned                           id;
  Tile                               tile;
  unsigned                           batches, total;
  Array                              array{Fp16Finalization::cpa_lza};
  Accumulator                        acc;
  unsigned                           issued{}, completed{}, reserved{}, sent_d{};
  std::deque<Result>                 writes;
  std::array<std::bitset<lanes>, 32> ack{};
  unsigned                           confirmed{};
  // C 只有一个接收窗口。当前块装完且进入末步后才允许切给下一块。
  unsigned                               c_block{}, sent_c{}, filled{};
  std::vector<Assembly>                  window;
  std::array<std::optional<unsigned>, 8> flight{};
  Pipe(unsigned p, unsigned width, unsigned steps, unsigned depth)
      : id(p),
        tile{16, width},
        batches(tile.batches()),
        total(steps * batches),
        acc(batches),
        window(depth) {}

  unsigned column(unsigned batch, unsigned block, PairOrder order) const {
    auto pair = tile.column(batch) / 2;
    if (order == PairOrder::swap)
      pair ^= id;
    if (order == PairOrder::row_xor)
      pair ^= ((16 * block + tile.row(batch)) >> 3) ^ (2 * id);
    return 2 * pair;
  }
  unsigned group(unsigned batch, unsigned block, PairOrder order) const {
    return (((block * 16 + tile.row(batch)) >> 3) ^ (column(batch, block, order) >> 1)) & 3;
  }
  bool final(unsigned batch) const { return batch >= total - batches; }
  bool done() const { return confirmed == batches * lanes; }
  void next_block(unsigned block) {
    check(done() && completed == total && !reserved && writes.empty(), "换块早于排空");
    issued = completed = reserved = sent_d = confirmed = 0;
    ack                                                = {};
    if (c_block != block) {
      c_block = block;
      sent_c = filled = 0;
    }
  }
};

struct Candidate {
  PartitionFeed::Slot* slot{};
  const Vector*        a{};
  const Vector*        b{};
};

struct Job {
  PartitionConfig                    config;
  PartitionFeed                      feed;
  TmemAllocation                     allocation;
  TmemLayout                         layout;
  bool                               overwrite;
  unsigned                           count, block{}, a_turn{};
  std::array<unsigned, 2>            turn{};
  std::array<std::optional<Pipe>, 2> pipes;
  Job(const MmaRequest& r, PartitionConfig cfg, std::size_t base, TmemAllocation h,
      unsigned partition)
      : config(cfg),
        feed(r.shape, base, cfg.copy_a),
        allocation(h),
        layout{partition * 32, 0, r.shape.m, r.shape.n},
        overwrite(r.mode == AccumulatorMode::overwrite),
        count(feed.n > 16 ? 2 : 1) {
    for (unsigned i = 0; i < count; ++i)
      pipes[i].emplace(i, std::min(16u, feed.n - 16 * i), feed.steps, cfg.c_depth);
  }

  Candidate prepare(Pipe& p, unsigned pause, PartitionStats& stats) {
    const auto i = p.id, b = p.issued;
    if (b == p.total || (pause & (1u << i)))
      return {};
    const auto  panel = block * feed.steps + b / p.batches;
    auto&       s     = feed.slots[panel % 2];
    const auto& a     = config.copy_a && i ? *s.copy : s.a;
    const auto  col   = p.column(b, block, config.order);
    const auto  row   = p.tile.row(b);
    if (!(s.consumers & (1u << i)) || s.panel != panel || !a.ready(row, 4) ||
        !s.b[i].ready(col, 2)) {
      ++stats.ab_wait[i];
      return {};
    }
    if (b < p.batches ? (!overwrite && p.c_block == block && p.filled != p.batches)
                      : !p.acc.ready(b)) {
      ++stats.c_wait[i];
      return {};
    }
    if (p.final(b) && p.reserved == 16) {
      ++stats.output_wait[i];
      return {};
    }
    return {&s, p.tile.column(b) == 0 ? &a.data[row] : nullptr, &s.b[i].data[col]};
  }
  std::array<Candidate, 2> select(unsigned pause, PartitionStats& stats) {
    std::array<Candidate, 2> picks{};
    for (unsigned i = 0; i < count; ++i)
      picks[i] = prepare(*pipes[i], pause, stats);
    if (count == 2 && config.lockstep) {
      // 24 列时每组前四拍一起走，后四拍只有左路。不得让右路提前换行。
      auto& left  = *pipes[0];
      auto& right = *pipes[1];
      if (left.tile.column(left.issued) >= right.tile.n)
        picks[1] = {};
      else if (!picks[0].b || !picks[1].b) {
        for (unsigned i = 0; i < 2; ++i)
          stats.sync_wait[i] += picks[i].b != nullptr;
        picks = {};
      }
    }
    if (picks[0].a && picks[1].a && picks[0].slot == picks[1].slot && !config.copy_a) {
      if (picks[0].a == picks[1].a)
        ++stats.broadcasts;
      else {
        ++stats.a_conflicts;
        picks[1 - a_turn] = {};
        a_turn ^= 1;
      }
    }
    const bool both = picks[0].b && picks[1].b;
    stats.dual += both;
    stats.dual_run     = both ? stats.dual_run + 1 : 0;
    stats.max_dual_run = std::max(stats.max_dual_run, stats.dual_run);
    return picks;
  }

  void compute(Pipe& p, Candidate picked, PartitionStats& stats) {
    const auto now      = stats.cycles;
    const auto id       = p.issued;
    auto       out      = p.array.tick_vectors(picked.a, picked.b, id, overwrite, p.acc);
    auto&      expected = p.flight[now % 8];
    check(bool(out) == bool(expected) && (!out || out->batch == *expected), "分区发射与结果未对齐");
    expected.reset();
    if (picked.b) {
      if (stats.first == no_cycle)
        stats.first = now;
      if (block && !pipes[0]->issued && (count == 1 || !pipes[1]->issued))
        stats.gap = static_cast<unsigned>(now - stats.last_issue - 1);
      stats.last_issue = now;
      ++stats.issued[p.id];
      expected = id;
      if (p.final(id))
        ++p.reserved;
      if (++p.issued % p.batches == 0) {
        auto& s = *picked.slot;
        check(s.a.ready(0, 16) && s.b[p.id].ready(0, p.tile.n), "提前释放输入面板");
        s.consumers &= ~(1u << p.id);
      }
    }
    if (out) {
      check(out->batch == p.completed++, "分区结果乱序");
      ++stats.results[p.id];
      stats.last_result = now;
      if (p.final(out->batch)) {
        check(p.writes.size() < 16, "分区出口溢出");
        p.writes.push_back(*out);
      } else
        p.acc.write(out->batch + p.batches, out->d);
    }
  }

  // 低 10 位编码区域、流水、批号和字位置。外部 tag 允许重复。
  std::uint64_t tag(unsigned region, unsigned pipe, unsigned batch, unsigned word) const {
    return (allocation.generation << 10) | (region << 9) | (pipe << 8) | (batch << 3) | word;
  }
  auto address(const Pipe& p, unsigned region, unsigned b, unsigned word) const {
    const auto row = region * 16 + p.tile.row(b) + word / 2;
    const auto col = p.id * 16 + p.column(b, region, config.order) + word % 2;
    return layout.address(allocation, row * feed.n + col).encode();
  }

  // 按读写方向分别仲裁，每路仅注入一个批次。真正授权由物理分区逐字完成。
  void send(TmemPort& port, bool write, PartitionStats& stats) {
    auto& channel = write ? port.writes : port.reads;
    if (channel.free() < lanes || (!write && overwrite))
      return;
    std::array<bool, 2>     want{};
    std::array<unsigned, 2> groups{};
    for (unsigned i = 0; i < count; ++i) {
      auto& p = *pipes[i];
      if (!write && config.overlap == PartitionOverlap::ab_c && p.c_block == block &&
          block + 1 < feed.m / 16 && p.filled == p.batches && p.final(p.issued)) {
        ++p.c_block;
        p.sent_c = p.filled = 0;
      }
      want[i] =
          write ? !p.writes.empty() : p.sent_c < p.batches && p.sent_c - p.filled < p.window.size();
      if (want[i])
        groups[i] = p.group(write ? p.sent_d : p.sent_c, write ? block : p.c_block, config.order);
    }
    if (want[0] && want[1]) {
      const bool conflict = groups[0] == groups[1];
      if (conflict)
        ++(write ? stats.write_conflicts : stats.read_conflicts);
      if (conflict || channel.free() < 2 * lanes) {
        auto& next     = turn[write];
        want[1 - next] = false;
        next ^= 1;
      }
    }
    for (unsigned i = 0; i < count; ++i) {
      if (!want[i])
        continue;
      auto&      p      = *pipes[i];
      const auto region = write ? block : p.c_block, b = write ? p.sent_d : p.sent_c;
      for (unsigned j = 0; j < lanes; ++j) {
        const auto value = write ? p.writes.front().d[j] : 0u;
        check(channel.send({tag(region, i, b, j), address(p, region, b, j), value, allocation}),
              "分区入口信用失效");
      }
      if (write) {
        check(p.reserved && p.writes.front().batch % p.batches == p.sent_d, "出口信用或批次失效");
        p.writes.pop_front();
        --p.reserved;
        ++p.sent_d;
      } else
        ++p.sent_c;
    }
  }

  void fill(Pipe& p, PartitionStats& stats) {
    if (p.filled == p.sent_c)
      return;
    auto& slot = p.window[p.filled % p.window.size()];
    if (!slot.mask.all())
      return;
    if (p.c_block != block) {
      // 只复用本块末步已经产生结果的行。不增设第二份累加器。
      if (p.completed <= p.total - p.batches + p.filled)
        return;
      ++stats.preloaded_c;
    }
    p.acc.write(p.filled++, slot.data);
    slot.mask.reset();
  }
  void receive(TmemPort& port, bool write, PartitionStats& stats) {
    auto&                             channel = write ? port.write_results : port.read_results;
    std::array<std::bitset<lanes>, 2> used{};
    for (unsigned n = 0; n < 16 && channel.available(); ++n) {
      const auto r      = channel.peek();
      const auto low    = static_cast<unsigned>(r.tag & 1023u);
      const auto region = low >> 9, i = (low >> 8) & 1, b = (low >> 3) & 31, j = low & 7;
      check(i < count && r.tag == tag(region, i, b, j), "TMEM 返回代次错误");
      auto& p = *pipes[i];
      if (write) {
        check(region == block && b < p.sent_d && !p.ack[b][j], "D 写确认重复或越界");
        p.ack[b].set(j);
        ++p.confirmed;
        ++stats.d_words;
        stats.commit = stats.commit == no_cycle ? r.cycle : std::max(stats.commit, r.cycle);
      } else {
        check(region == p.c_block && b >= p.filled && b < p.sent_c &&
                  r.address == address(p, region, b, j),
              "C 失效响应");
        if (used[i][j]) {
          ++stats.return_stalls;
          break;
        }
        used[i].set(j);
        auto& slot = p.window[b % p.window.size()];
        check(!slot.mask[j], "C 重复响应");
        slot.mask.set(j);
        slot.data[j] = r.value;
        ++stats.c_words;
      }
      MemoryResponse consumed;
      channel.receive(consumed);
    }
  }

  bool tick(detail::MemoryLinks& ab, TmemPort& port, unsigned pause, PartitionStats& stats) {
    const auto picks = select(pause, stats);
    // 发射条件按拍初状态检查，本拍归还的信用不穿透。
    send(port, false, stats);
    if (!(pause & 16))
      send(port, true, stats);
    for (unsigned i = 0; i < count; ++i) {
      auto& p = *pipes[i];
      p.acc.begin_cycle();
      fill(p, stats);
      compute(p, picks[i], stats);
    }
    if (!(pause & 4))
      receive(port, false, stats);
    if (!(pause & 8))
      receive(port, true, stats);
    feed.send(ab, block, config.overlap != PartitionOverlap::drain, stats);
    feed.receive(ab);
    for (unsigned i = 0; i < count; ++i)
      if (!pipes[i]->done())
        return false;
    ++stats.blocks;
    for (unsigned i = 0; i < count; ++i)
      pipes[i]->next_block(block + 1);
    return ++block == feed.m / 16;
  }
};
}

struct Fp16Partition::Impl {
  BankedMemory&            smem;
  TensorMemory&            tmem;
  const unsigned           index;
  detail::MemoryLinks      ab{"ab", 128};
  PartitionConfig          config;
  PartitionStats           stats;
  std::optional<Job>       job;
  std::optional<StreamJob> stream;
  bool busy() const { return job.has_value() || stream.has_value(); }
  auto allocation() const { return job ? job->allocation : stream->allocation; }
  void clear() {
    job.reset();
    stream.reset();
  }
  MmaResponse       response;
  bool              done{};
  sc_core::sc_event changed;
  Impl(BankedMemory& s, TensorMemory& t, unsigned p) : smem(s), tmem(t), index(p) {}
  void accept(const MmaRequest& r) {
    const auto data = pack_operands(r);
    auto       old  = stats;
    stats           = {};
    stats.retired   = old.retired;
    stats.accepted  = old.accepted + 1;
    stats.accept = stats.cycles = old.cycles;
    const auto base             = smem.allocate(data.size() * 4);
    const auto h                = tmem.reserve(stats.accepted);
    if (config.resident_control)
      job.emplace(r, config, base, h, index);
    else {
      stats.fixed_reads = tmem.partitions[index].fixed_mma_reads();
      stream.emplace(r, config, base, h, index, stats);
    }
    smem.initialize(base, data);
    if (r.mode == AccumulatorMode::accumulate)
      tmem.initialize(h, {index * 32, 0, r.shape.m, r.shape.n}, r.c);
    response = {r.shape, {}, r.tag};
  }
};

bool Fp16Partition::legal(const MmaRequest& r) {
  return (r.shape.m == 16 || r.shape.m == 32) && Fp16Pipeline::legal(r);
}
Fp16Partition::Fp16Partition(sc_core::sc_module_name name, BankedMemory& s, TensorMemory& t,
                             unsigned index, unsigned client)
    : sc_module(name), impl_(std::make_unique<Impl>(s, t, index)) {
  if (index >= t.partitions.size() || client >= s.reads.size())
    throw std::invalid_argument("分区端口越界");
  impl_->ab.bind(s, client);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << input << impl_->changed;
}
Fp16Partition::~Fp16Partition() = default;
void Fp16Partition::configure(PartitionConfig cfg) {
  if (impl_->busy())
    throw std::logic_error("作业执行中不能切换配置");
  if (!cfg.c_depth || cfg.c_depth > 32 || cfg.order < PairOrder::natural ||
      cfg.order > PairOrder::row_xor || cfg.overlap < PartitionOverlap::drain ||
      cfg.overlap > PartitionOverlap::ab_c)
    throw std::invalid_argument("非法分区配置");
  if (!cfg.resident_control && (cfg.copy_a || cfg.lockstep || cfg.order != PairOrder::row_xor ||
                                cfg.overlap != PartitionOverlap::ab || cfg.c_rows < 3 ||
                                cfg.c_rows > 32 || !cfg.d_depth || cfg.d_depth > 32))
    throw std::invalid_argument(
        "流式分区仅支持独立发射、共享 A 和行异或排布，C 行 3～32，D 行 1～32");
  impl_->config = cfg;
}
PartitionStats Fp16Partition::statistics() const {
  return impl_->stats;
}
void Fp16Partition::drive() {
  auto&       p = *impl_;
  const auto& r = input.read();
  in_ready.write(!reset.read() && !p.busy() && legal(r) && p.tmem.available() &&
                 p.smem.can_allocate(2 * (r.a.size() + r.b.size())));
  out_valid.write(!reset.read() && p.done);
  output.write(!reset.read() && p.done ? p.response : MmaResponse{});
}
void Fp16Partition::tick() {
  auto& p = *impl_;
  if (reset.read()) {
    p.clear();
    p.done     = false;
    p.response = {};
    p.stats    = {};
    p.changed.notify(sc_core::SC_ZERO_TIME);
    return;
  }
  if (in_valid.read() && !legal(input.read()))
    SC_REPORT_ERROR("tcmodel/Fp16Partition", "非法分区作业");
  if (p.done) {
    if (out_ready.read()) {
      p.tmem.release(p.allocation());
      p.clear();
      p.done     = false;
      p.response = {};
      ++p.stats.retired;
      p.stats.retire = p.stats.cycles;
      p.changed.notify(sc_core::SC_ZERO_TIME);
    } else
      ++p.stats.response_stalls;
  } else if (p.busy()) {
    auto advance = [&](auto& j) {
      if (j.tick(p.ab, p.tmem.partitions[p.index].ports[0], pause.read(), p.stats)) {
        p.done       = true;
        p.stats.ack  = p.stats.cycles;
        p.response.d = p.tmem.snapshot(j.allocation, j.layout);
        p.smem.release(j.feed.base);
        p.changed.notify(sc_core::SC_ZERO_TIME);
      }
    };
    if (p.job)
      advance(*p.job);
    else
      advance(*p.stream);
  } else {
    if (in_valid.read() && in_ready.read())
      p.accept(input.read());
    p.changed.notify(sc_core::SC_ZERO_TIME);
  }
  ++p.stats.cycles;
}
}
