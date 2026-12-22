#include <tcmodel/cmodel/fp16_sm.hpp>
#include <tcmodel/cmodel/sm/tc_sm_datapath.hpp>
#include "resident_pack.hpp"

namespace tcmodel {
namespace {
unsigned columns(const MmaRequest& r) {
  return std::max(32u, std::bit_ceil(static_cast<unsigned>(r.shape.n)));
}

// 旧接口的宿主责任只包括导入、快照及分配生命周期。所有时序动作来自同一前端。
struct ResidentData : TcSmDatapath {
  BankedMemory&                     smem;
  TensorMemory&                     tmem;
  const sc_core::sc_in<MmaRequest>& request;
  TmemAllocation                    h;
  TmemLayout                        layout;
  std::size_t                       base{};
  std::uint64_t                     owner{};
  MmaResponse                       response;
  ResidentData(sc_core::sc_module_name name, BankedMemory& s, TensorMemory& t, unsigned client,
               const sc_core::sc_in<MmaRequest>& in)
      : TcSmDatapath(name, s, t, client), smem(s), tmem(t), request(in) {}
  void begin(const TcWork& w) override {
    const auto& r      = request.read();
    auto        packed = resident::pack_operands(r);
    h                  = tmem.allocate(columns(r), ++owner);
    base               = smem.allocate(packed.size() * 4);
    layout             = {0, 0, w.m, w.n, w.m == 64};
    start(w, h, base);
    smem.initialize(base, packed);
    if (!r.c.empty())
      tmem.initialize(h, layout, r.c);
    response = {r.shape, {}, w.tag};
  }
  void apply(const TcCycle& cycle) override {
    TcSmDatapath::apply(cycle);
    if (cycle.complete) {
      response.d = tmem.snapshot(h, layout);
      smem.release(base);
    }
  }
  void retire() override {
    tmem.release(h);
    response = {};
    TcSmDatapath::retire();
  }
  void cancel() override {
    owner    = 0;
    response = {};
    TcSmDatapath::cancel();
  }
};
}
struct Fp16Sm::Impl {
  TcFrontend                     frontend{"frontend"};
  ResidentData                   data;
  sc_core::sc_signal<TcCommand>  command{"command"};
  sc_core::sc_signal<TcResponse> result{"result"};
  sc_core::sc_signal<bool>       valid{"valid"}, ready{"ready"}, done{"done"};
  sc_core::sc_event              changed;
  std::uint64_t cycles{}, accepted{}, retired{}, accept{no_cycle}, retire{no_cycle};
  unsigned      stalls{};
  Impl(Fp16Sm& sm, BankedMemory& s, TensorMemory& t, unsigned client)
      : data("datapath", s, t, client, sm.input) {
    frontend.clk(sm.clk);
    frontend.reset(sm.reset);
    frontend.in_valid(valid);
    frontend.in_ready(ready);
    frontend.out_valid(done);
    frontend.out_ready(sm.out_ready);
    frontend.input(command);
    frontend.output(result);
    frontend.pause(sm.pause);
    frontend.execution(data);
  }
};
Fp16Sm::Fp16Sm(sc_core::sc_module_name name, BankedMemory& s, TensorMemory& t, unsigned client)
    : sc_module(name), impl_(std::make_unique<Impl>(*this, s, t, client)) {
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << input << in_valid << impl_->changed << impl_->ready << impl_->done;
}
Fp16Sm::~Fp16Sm() = default;
bool Fp16Sm::legal(const MmaRequest& r) {
  return r.a_source == OperandSource::smem && !r.step && r.steps == 1 &&
         valid_fp16_sm_operands(r.shape, r.a, r.b, r.c, r.mode);
}
Fp16SmStats Fp16Sm::statistics() const {
  const auto& p     = *impl_;
  auto        s     = p.data.counters();
  s.cycles          = p.cycles;
  s.accepted        = p.accepted;
  s.retired         = p.retired;
  s.accept          = p.accept;
  s.retire          = p.retire;
  s.response_stalls = p.stalls;
  return s;
}
void Fp16Sm::drive() {
  auto&       p     = *impl_;
  const auto& r     = input.read();
  const bool  ready = !reset.read() && p.ready.read() && legal(r) &&
                     p.data.tmem.available(columns(r)) &&
                     p.data.smem.can_allocate(2 * (r.a.size() + r.b.size()));
  in_ready.write(ready);
  p.command.write(
      {TcResidentChain{r.shape.m, r.shape.n, r.shape.k / 16, r.mode == AccumulatorMode::accumulate},
       r.tag});
  p.valid.write(ready && in_valid.read());
  const bool done = !reset.read() && p.done.read();
  out_valid.write(done);
  output.write(done ? p.data.response : MmaResponse{});
}
void Fp16Sm::tick() {
  auto& p = *impl_;
  if (reset.read()) {
    p.cycles = p.accepted = p.retired = p.stalls = 0;
    p.accept = p.retire = no_cycle;
  } else {
    if (p.done.read()) {
      if (out_ready.read()) {
        p.retire = p.cycles;
        ++p.retired;
      } else
        ++p.stalls;
    } else if (p.ready.read() && in_valid.read()) {
      if (!legal(input.read()))
        SC_REPORT_ERROR("tcmodel/Fp16Sm", "非法指令链");
      if (in_ready.read()) {
        p.accept = p.cycles;
        p.retire = no_cycle;
        ++p.accepted;
        p.stalls = 0;
      }
    }
    ++p.cycles;
  }
  p.changed.notify(sc_core::SC_ZERO_TIME);
}
}
