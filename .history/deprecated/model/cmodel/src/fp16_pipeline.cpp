#include <tcmodel/cmodel/fp16_pipeline.hpp>
#include "resident_run.hpp"

namespace tcmodel {
using namespace resident;
namespace {
// 宿主初始化按 K16 步存放 A 行和 B 列，运行期只能通过 BankedMemory 读取。
std::vector<std::uint32_t> pack_operands(const MmaRequest& r) {
  const auto [m, n, k] = r.shape;
  std::vector<std::uint32_t> packed;
  packed.reserve((m + n) * k / 2);
  auto append = [&](Fp16Bits x, Fp16Bits y) {
    packed.push_back(x | (std::uint32_t{y} << 16));
  };
  for (std::size_t base = 0; base < k; base += 16) {
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t u = 0; u < 16; u += 2) {
        const auto at = i * k + base + u;
        append(r.a[at], r.a[at + 1]);
      }
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t u = 0; u < 16; u += 2) {
        const auto at = (base + u) * n + j;
        append(r.b[at], r.b[at + n]);
      }
  }
  return packed;
}
}

struct Fp16Pipeline::Impl {
  const Fp16Finalization mode;
  explicit Impl(Fp16Finalization cut) : mode(cut) {
    if (cut != Fp16Finalization::baseline && cut != Fp16Finalization::cpa_lza)
      throw std::invalid_argument("非法的 FP16 最终化配置");
  }
  BankedMemory                      smem{"smem", BankedMemoryConfig{capacity}};
  detail::MemoryLinks               ab{"ab", 128};
  TensorMemory                      tmem{"tmem", MmaPipelineConfig::fp16_root9().tmem};
  std::optional<Run>                run;
  MmaResponse                       response;
  Fp16PipelineStats                 stats;
  sc_core::sc_event                 changed;
  sc_core::sc_signal<std::uint64_t> issued{"issued"}, results{"results"};
  bool                              done{};

  void start_tile(Image image, unsigned row, unsigned col) {
    const Tile tile{std::min(16u, image.matrix.m - row), std::min(16u, image.matrix.n - col)};
    run.emplace(image, tile, row, col, Path::local, 16, false, 8, 2, Feed::b_first, mode);
  }
  void accept(const MmaRequest& r) {
    const auto packed    = pack_operands(r);
    const auto [m, n, k] = r.shape;
    Image image{{static_cast<unsigned>(m), static_cast<unsigned>(n)},
                smem.allocate(packed.size() * 4),
                tmem.reserve(stats.accepted),
                static_cast<unsigned>(k / 16),
                r.mode == AccumulatorMode::overwrite};
    smem.initialize(image.base, packed);
    if (!image.overwrite)
      tmem.initialize(image.allocation, image.layout(), r.c);
    response = {r.shape, {}, r.tag};
    start_tile(image, 0, 0);
    ++stats.accepted;
    stats.accept_cycle = stats.cycles;
    stats.first_issue = stats.last_issue = stats.last_result = stats.last_commit = stats.last_ack =
        stats.retire_cycle                                                       = no_cycle;
  }
  void advance() {
    auto&      p      = *run;
    const auto before = p.issued;
    p.tick(ab, tmem.partitions[0].ports[0]);
    if (before != p.issued) {
      ++stats.batches;
      if (stats.first_issue == no_cycle)
        stats.first_issue = stats.cycles;
      stats.last_issue = stats.cycles;
    }
    if (p.observed) {
      ++stats.results;
      stats.last_result = stats.cycles;
    }
    if (!p.done())
      return;
    check(p.completed == p.total && !p.reserved && p.writes.empty(), "FP16 写确认先于结果");
    ++stats.tiles;
    stats.ab_wait += p.ab_wait;
    stats.c_wait += p.c_wait;
    stats.output_wait += p.credit_wait;
    stats.a_vectors += p.a_lines;
    stats.b_vectors += p.b_lines;
    const auto image = p.image;
    const auto n = p.origin_n + p.tile.n, m = p.origin_m + p.tile.m;
    if (n < image.matrix.n)
      start_tile(image, p.origin_m, n);
    else if (m < image.matrix.m)
      start_tile(image, m, 0);
    else {
      stats.last_commit = p.committed;
      stats.last_ack    = stats.cycles;
      response.d        = tmem.snapshot(image.allocation, image.layout());
      // SMEM 在下一沿更新阶段释放。TMEM 持有到响应握手为止。
      smem.release(image.base);
      done = true;
    }
  }
};

bool Fp16Pipeline::legal(const MmaRequest& r) {
  const auto [m, n, k] = r.shape;
  if (!m || !n || m > 32 || n > 32 || m % 8 || n % 8 || !k || k % 16 || k > capacity / 2 / (m + n))
    return false;
  return r.a_source == OperandSource::smem && r.steps == 1 && !r.step && r.a.size() == m * k &&
         r.b.size() == n * k &&
         (r.mode == AccumulatorMode::overwrite
              ? r.c.empty()
              : r.mode == AccumulatorMode::accumulate && r.c.size() == m * n);
}
Fp16Pipeline::Fp16Pipeline(sc_core::sc_module_name name)
    : Fp16Pipeline(name, Fp16Finalization::cpa_lza) {}
Fp16Pipeline::Fp16Pipeline(sc_core::sc_module_name name, Fp16Finalization mode)
    : sc_module(name), impl_(std::make_unique<Impl>(mode)) {
  auto& p = *impl_;
  p.smem.clk(clk);
  p.smem.reset(reset);
  p.ab.bind(p.smem);
  p.tmem.clk(clk);
  p.tmem.reset(reset);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << input << p.changed;
}
Fp16Pipeline::~Fp16Pipeline() = default;

void Fp16Pipeline::drive() {
  const auto& p = *impl_;
  in_ready.write(!reset.read() && !p.run && legal(input.read()));
  out_valid.write(!reset.read() && p.done);
  output.write(!reset.read() && p.done ? p.response : MmaResponse{});
}
void Fp16Pipeline::tick() {
  auto& p = *impl_;
  if (reset.read()) {
    p.run.reset();
    p.response = {};
    p.done     = false;
    p.stats    = {};
    p.changed.notify(sc_core::SC_ZERO_TIME);
  } else {
    if (in_valid.read() && !legal(input.read()))
      SC_REPORT_ERROR("tcmodel/Fp16Pipeline", "非法封闭 FP16 作业");
    if (p.done) {
      if (out_ready.read()) {
        p.tmem.release(p.run->image.allocation);
        p.run.reset();
        p.response = {};
        p.done     = false;
        ++p.stats.retired;
        p.stats.retire_cycle = p.stats.cycles;
        p.changed.notify(sc_core::SC_ZERO_TIME);
      } else
        ++p.stats.response_stalls;
    } else if (p.run) {
      p.advance();
      if (p.done)
        p.changed.notify(sc_core::SC_ZERO_TIME);
    } else if (in_valid.read() && in_ready.read()) {
      p.accept(input.read());
      p.changed.notify(sc_core::SC_ZERO_TIME);
    }
    ++p.stats.cycles;
  }
  p.issued  = p.stats.batches;
  p.results = p.stats.results;
}
Fp16PipelineStats Fp16Pipeline::statistics() const {
  const auto& p = *impl_;
  auto        s = p.stats;
  const auto  t = p.tmem.partitions[0].statistics();
  s.smem_words  = p.smem.statistics().reads;
  s.tmem_reads  = t.reads;
  s.tmem_writes = t.writes;
  if (p.run && !p.done) {
    s.ab_wait += p.run->ab_wait;
    s.c_wait += p.run->c_wait;
    s.output_wait += p.run->credit_wait;
    s.a_vectors += p.run->a_lines;
    s.b_vectors += p.run->b_lines;
  }
  return s;
}
void Fp16Pipeline::trace(sc_core::sc_trace_file* f) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  const auto prefix = std::string(name()) + ".";
  sc_core::sc_trace(f, clk, prefix + "clk");
  sc_core::sc_trace(f, reset, prefix + "reset");
  sc_core::sc_trace(f, in_valid, prefix + "in_valid");
  sc_core::sc_trace(f, in_ready, prefix + "in_ready");
  sc_core::sc_trace(f, out_valid, prefix + "out_valid");
  sc_core::sc_trace(f, out_ready, prefix + "out_ready");
  sc_core::sc_trace(f, input, prefix + "input");
  sc_core::sc_trace(f, output, prefix + "output");
  sc_core::sc_trace(f, impl_->issued, prefix + "batches");
  sc_core::sc_trace(f, impl_->results, prefix + "results");
  impl_->smem.trace(f);
  impl_->tmem.trace(f);
}
}
