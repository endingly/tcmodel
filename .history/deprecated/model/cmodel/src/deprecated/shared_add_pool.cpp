#include <deque>
#include <tcmodel/cmodel/deprecated/shared_add_pool.hpp>
namespace tcmodel {
struct SharedAddPool::Impl {
  struct Lane {
    std::deque<MmaAddTask>    input;
    std::deque<MmaWork>       metadata;
    std::deque<ComputeResult> output;
    std::uint64_t             next_tag{1};
  };
  MmaPipelineConfig                                     config;
  std::vector<Lane>                                     lanes;
  std::size_t                                           next{};
  MmaStatistics                                         stats;
  sc_core::sc_vector<sc_core::sc_signal<std::uint64_t>> queued, in_flight, buffered;
  sc_core::sc_event                                     changed;
  sc_core::sc_vector<Fp32AddPipeline>                   engines;
  sc_core::sc_vector<sc_core::sc_signal<bool>>          iv, ir, ov, ready;
  sc_core::sc_vector<sc_core::sc_signal<AddToken>>      input, output;
  explicit Impl(MmaPipelineConfig c)
      : config(c),
        lanes(c.adders),
        queued("queued", c.adders),
        in_flight("in_flight", c.adders),
        buffered("buffered", c.adders),
        engines("engine"),
        iv("in_valid", c.adders),
        ir("in_ready", c.adders),
        ov("out_valid", c.adders),
        ready("out_ready", c.adders),
        input("input", c.adders),
        output("output", c.adders) {
    engines.init(c.adders, [&](const char* n, std::size_t) {
      return new Fp32AddPipeline(n, c.adder_latency, c.adder_ii);
    });
  }
  void observe() {
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      queued[i].write(lanes[i].input.size());
      in_flight[i].write(lanes[i].metadata.size());
      buffered[i].write(lanes[i].output.size());
    }
  }
};
SharedAddPool::SharedAddPool(sc_core::sc_module_name n, MmaPipelineConfig c)
    : sc_module(n), results("results", c.adders) {
  c.validate();
  impl_ = std::make_unique<Impl>(c);
  for (std::size_t i = 0; i < c.adders; ++i) {
    auto& e = impl_->engines[i];
    e.clk(clk);
    e.reset(reset);
    e.in_valid(impl_->iv[i]);
    e.in_ready(impl_->ir[i]);
    e.input(impl_->input[i]);
    e.out_valid(impl_->ov[i]);
    e.out_ready(impl_->ready[i]);
    e.output(impl_->output[i]);
  }
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
  SC_METHOD(drive);
  sensitive << reset << impl_->changed;
}
SharedAddPool::~SharedAddPool() = default;
MmaStatistics SharedAddPool::statistics() const {
  return impl_->stats;
}
void SharedAddPool::drive() {
  auto& p = *impl_;
  for (std::size_t i = 0; i < p.lanes.size(); ++i) {
    const auto& l = p.lanes[i];
    AddToken    token;
    bool        valid = !reset.read() && !l.input.empty();
    if (valid) {
      const auto& t = l.input.front();
      token         = {false, t.a, t.b, 0, t.mask, l.next_tag};
    }
    p.iv[i].write(valid);
    p.input[i].write(token);
    p.ready[i].write(!reset.read() && l.output.size() < p.config.engine_queue);
  }
}
void SharedAddPool::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  if (reset.read()) {
    for (auto& l : p.lanes)
      l = {};
    p.next  = 0;
    p.stats = {};
    tasks->clear();
    for (auto& o : results)
      o->clear();
    p.observe();
    p.changed.notify(sc_core::SC_ZERO_TIME);
    return;
  }
  for (std::size_t i = 0; i < p.lanes.size(); ++i) {
    auto& l = p.lanes[i];
    if (!l.output.empty() && results[i]->send(l.output.front()))
      l.output.pop_front();
    if (p.ov[i].read() && p.ready[i].read()) {
      if (l.metadata.empty())
        SC_REPORT_FATAL("tcmodel/SharedAddPool", "结果缺少任务描述");
      l.output.push_back({l.metadata.front(), p.output[i].read().result});
      l.metadata.pop_front();
    }
    if (p.iv[i].read() && p.ir[i].read()) {
      const auto t = l.input.front();
      l.metadata.push_back(t.work);
      l.input.pop_front();
      ++l.next_tag;
      ++p.stats.add_tasks;
      if (t.mask == 3)
        ++p.stats.binary_adds;
    }
  }
  /// 每个物理单元每拍至多分配一个新任务，轮询起点在分配后推进。
  const auto begin = p.next;
  for (std::size_t k = 0; k < p.lanes.size(); ++k) {
    const auto i = (begin + k) % p.lanes.size();
    auto&      l = p.lanes[i];
    if (l.input.size() < c.engine_queue) {
      MmaAddTask t;
      if (tasks->receive(t)) {
        l.input.push_back(t);
        p.next = (i + 1) % p.lanes.size();
      }
    }
  }
  p.observe();
  p.changed.notify(sc_core::SC_ZERO_TIME);
}
void SharedAddPool::trace(sc_core::sc_trace_file* f, bool compute) const {
  if (!f)
    throw std::invalid_argument("波形文件不能为空");
  const auto& p = *impl_;
  for (std::size_t i = 0; i < p.lanes.size(); ++i) {
    const auto root = std::string(name()) + ".lane" + std::to_string(i);
    sc_core::sc_trace(f, p.queued[i], root + ".input_count");
    sc_core::sc_trace(f, p.in_flight[i], root + ".in_flight");
    sc_core::sc_trace(f, p.buffered[i], root + ".output_count");
    sc_core::sc_trace(f, p.iv[i], root + ".in_valid");
    sc_core::sc_trace(f, p.ir[i], root + ".in_ready");
    sc_core::sc_trace(f, p.ov[i], root + ".out_valid");
    sc_core::sc_trace(f, p.ready[i], root + ".out_ready");
  }
  if (compute)
    for (const auto& e : p.engines)
      e.trace(f);
}
}
