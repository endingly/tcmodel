#include <tcmodel/cmodel/fp16_pipeline.hpp>
#include "resident_pack.hpp"
#include "single_stream.hpp"

namespace tcmodel {
using namespace resident;

struct Fp16Pipeline::Impl {
  const Fp16Finalization mode;
  explicit Impl(Fp16Finalization cut) : mode(cut) {
    if (cut != Fp16Finalization::baseline && cut != Fp16Finalization::cpa_lza)
      throw std::invalid_argument("非法的 FP16 最终化配置");
  }
  BankedMemory                      smem{"smem", BankedMemoryConfig{fp16_smem_bytes}};
  detail::MemoryLinks               ab{"ab", 128};
  TensorMemory                      tmem{"tmem", TensorMemoryConfig::single_pipeline(), 1};
  std::optional<SingleStream>       run;
  MmaResponse                       response;
  Fp16PipelineStats                 stats;
  sc_core::sc_event                 changed;
  sc_core::sc_signal<std::uint64_t> issued{"issued"}, results{"results"};
  bool                              done{};

  void accept(const MmaRequest& r) {
    auto packed = pack_operands(r);
    auto base   = smem.allocate(packed.size() * 4);
    auto h      = tmem.reserve(stats.accepted);
    smem.initialize(base, packed);
    auto& j = run.emplace(r, mode, base, h);
    if (!j.overwrite)
      tmem.initialize(h, j.layout, r.c);
    response = {r.shape, {}, r.tag};
    ++stats.accepted;
    stats.accept_cycle = stats.cycles;
    stats.first_issue = stats.last_issue = stats.last_result = stats.last_commit = stats.last_ack =
        stats.retire_cycle                                                       = no_cycle;
  }
  void advance() {
    done = run->tick(ab, tmem.partitions[0].ports[0], stats);
    if (done) {
      stats.last_ack = stats.cycles;
      response.d     = tmem.snapshot(run->allocation, run->layout);
      smem.release(run->base);
    }
  }
};

bool Fp16Pipeline::legal(const MmaRequest& r) {
  return r.a_source == OperandSource::smem && r.steps == 1 && !r.step &&
         valid_fp16_operands(r.shape, r.a, r.b, r.c, r.mode);
}
Fp16Pipeline::Fp16Pipeline(sc_core::sc_module_name name)
    : Fp16Pipeline(name, Fp16Timing::latency == 10 ? Fp16Finalization::baseline
                                                   : Fp16Finalization::cpa_lza) {}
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
        p.tmem.release(p.run->allocation);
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
