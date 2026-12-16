#include <ostream>
#include <stdexcept>
#include <tcmodel/cmodel/fp32_add_pipeline.hpp>
namespace tcmodel {
std::ostream& operator<<(std::ostream& out, const AddToken& v) {
  return out << "{tag=" << v.tag << ", valid=" << v.valid << '}';
}
void sc_trace(sc_core::sc_trace_file* f, const AddToken& v, const std::string& n) {
  sc_core::sc_trace(f, v.valid, n + ".valid");
  sc_core::sc_trace(f, v.tag, n + ".tag");
  sc_core::sc_trace(f, v.a, n + ".a");
  sc_core::sc_trace(f, v.b, n + ".b");
  sc_core::sc_trace(f, v.final, n + ".final");
  sc_core::sc_trace(f, v.mask, n + ".mask");
  sc_core::sc_trace(f, v.result, n + ".result");
}
struct Fp32AddPipeline::Impl {
  unsigned                                         guard{};
  std::size_t                                      ii;
  sc_core::sc_vector<sc_core::sc_signal<AddToken>> stages;
  sc_core::sc_signal<std::size_t>                  cooldown{"cooldown"};
  Impl(std::size_t l, std::size_t i) : ii(i), stages("stage", l) {}
};
Fp32AddPipeline::Fp32AddPipeline(sc_core::sc_module_name n, std::size_t latency, std::size_t ii,
                                 unsigned guard_bits)
    : sc_module(n) {
  if (!latency || !ii)
    throw std::invalid_argument("加法延迟和启动间隔必须为正数");
  validate_partial_guard(guard_bits);
  impl_        = std::make_unique<Impl>(latency, ii);
  impl_->guard = guard_bits;
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << out_ready << impl_->cooldown;
  for (auto& s : impl_->stages)
    sensitive << s;
}
Fp32AddPipeline::~Fp32AddPipeline() = default;
void Fp32AddPipeline::drive() {
  bool ready = out_ready.read();
  for (std::size_t i = impl_->stages.size(); i-- > 0;)
    ready = !impl_->stages[i].read().valid || ready;
  in_ready.write(!reset.read() && ready && impl_->cooldown.read() == 0);
  const auto& last = impl_->stages[impl_->stages.size() - 1].read();
  out_valid.write(!reset.read() && last.valid);
  output.write(reset.read() ? AddToken{} : last);
}
void Fp32AddPipeline::tick() {
  auto& p = *impl_;
  if (reset.read()) {
    for (auto& s : p.stages)
      s.write(AddToken{});
    p.cooldown.write(0);
    return;
  }
  if (p.cooldown.read())
    p.cooldown.write(p.cooldown.read() - 1);
  bool              ready = out_ready.read();
  std::vector<bool> advance(p.stages.size());
  for (std::size_t i = p.stages.size(); i-- > 0;) {
    advance[i] = !p.stages[i].read().valid || ready;
    ready      = advance[i];
  }
  for (std::size_t i = 0; i < p.stages.size(); ++i)
    if (advance[i]) {
      AddToken v;
      if (i)
        v = p.stages[i - 1].read();
      else if (in_valid.read() && in_ready.read()) {
        v = input.read();
        if (v.mask < 1 || v.mask > 3)
          SC_REPORT_FATAL("tcmodel/Fp32AddPipeline", "加法有效掩码无效");
        v.valid = true;
        if (v.final && p.guard)
          v.result = finish_partial(
              v.a, v.mask == 3 ? std::optional{static_cast<Fp32Bits>(v.b)} : std::nullopt, p.guard);
        else
          v.result =
              v.mask == 3 ? MmaArithmetic::add(v.a, v.b, p.guard) : (v.mask == 1 ? v.a : v.b);
        p.cooldown.write(p.ii - 1);
      }
      p.stages[i].write(v);
    }
}
void Fp32AddPipeline::trace(sc_core::sc_trace_file* f) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  for (std::size_t i = 0; i < impl_->stages.size(); ++i)
    sc_trace(f, impl_->stages[i].read(), std::string(name()) + ".stage" + std::to_string(i));
  sc_core::sc_trace(f, impl_->cooldown, std::string(name()) + ".cooldown");
}
}
