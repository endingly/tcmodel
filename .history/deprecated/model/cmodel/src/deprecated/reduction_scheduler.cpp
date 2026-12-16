#include <algorithm>
#include <optional>
#include <stdexcept>
#include <tcmodel/cmodel/deprecated/reduction_scheduler.hpp>
namespace tcmodel {
/** @brief 局部算术任务和待 C 根任务共用一份固定表，输出按表项轮询。 */
struct ReductionScheduler::Impl {
  struct Job {
    MmaAddTask    task;
    std::uint64_t tag{};
    bool          requested{}, ready{};
  };
  MmaPipelineConfig                 config;
  std::vector<std::optional<Job>>   jobs;
  std::vector<std::uint64_t>        generations;
  std::size_t                       next_input{}, next_output{}, next_read{};
  std::uint64_t                     cycle{};
  MmaStatistics                     stats;
  sc_core::sc_signal<std::uint64_t> occupied{"occupied"}, waiting{"waiting_c"};
  explicit Impl(MmaPipelineConfig c)
      : config(c), jobs(c.queues.reductions), generations(c.queues.reductions) {}
};
ReductionScheduler::ReductionScheduler(sc_core::sc_module_name name, MmaPipelineConfig c)
    : sc_module(name), inputs("inputs", c.engine_count()), releases("releases", c.engine_count()) {
  c.validate();
  impl_ = std::make_unique<Impl>(c);
  SC_METHOD(tick);
  sensitive << clk.pos();
  dont_initialize();
}
ReductionScheduler::~ReductionScheduler() = default;
MmaStatistics ReductionScheduler::statistics() const {
  return impl_->stats;
}
void ReductionScheduler::tick() {
  auto&       p = *impl_;
  const auto& c = p.config;
  if (reset.read()) {
    for (auto& q : p.jobs)
      q.reset();
    std::fill(p.generations.begin(), p.generations.end(), 0);
    p.next_input = p.next_output = p.next_read = 0;
    p.cycle                                    = 0;
    p.stats                                    = {};
    for (auto& input : inputs)
      input->clear();
    for (auto& output : releases)
      output->clear();
    c_reads->clear();
    c_results->clear();
    tasks->clear();
    p.occupied.write(0);
    p.waiting.write(0);
    return;
  }
  ++p.cycle;
  const auto  output_begin = p.next_output;
  std::size_t sent         = 0;
  for (std::size_t offset = 0; offset < p.jobs.size() && sent < c.adders; ++offset) {
    const auto index = (output_begin + offset) % p.jobs.size();
    if (!p.jobs[index] || !p.jobs[index]->ready)
      continue;
    const auto& task = p.jobs[index]->task;
    if (task.work.final && !c.early_frame_release && !releases[task.work.owner]->free())
      continue;
    if (!tasks->send(task)) {
      ++p.stats.reduction_stalls;
      break;
    }
    if (task.work.final && !c.early_frame_release)
      releases[task.work.owner]->send({task.work.context, task.work.index, task.work.frame});
    p.jobs[index].reset();
    p.next_output = (index + 1) % p.jobs.size();
    ++sent;
  }
  MemoryResponse response;
  for (std::size_t n = 0; n < c.shared.read_bandwidth && c_results->receive(response); ++n) {
    const auto index = response.tag % p.jobs.size();
    if (!p.jobs[index] || p.jobs[index]->tag != response.tag || !p.jobs[index]->requested ||
        p.jobs[index]->ready)
      SC_REPORT_FATAL("tcmodel/ReductionScheduler", "C 响应的表项或代次失效");
    auto& job     = *p.jobs[index];
    job.task.b    = response.value;
    job.task.mask = 3;
    job.ready     = true;
  }
  const auto  read_begin = p.next_read;
  std::size_t issued     = 0;
  for (std::size_t offset = 0; offset < p.jobs.size() && issued < c.shared.read_bandwidth;
       ++offset) {
    const auto index = (read_begin + offset) % p.jobs.size();
    if (!p.jobs[index] || !p.jobs[index]->task.work.final || p.jobs[index]->requested)
      continue;
    auto& job = *p.jobs[index];
    if (!c_reads->send({job.tag, job.task.work.context.c + 4 * job.task.work.index, 0}))
      break;
    job.requested = true;
    p.next_read   = (index + 1) % p.jobs.size();
    ++issued;
  }
  const auto  input_begin = p.next_input;
  std::size_t accepted    = 0;
  for (std::size_t offset = 0; offset < c.engine_count() && accepted < c.adders; ++offset) {
    const auto owner = (input_begin + offset) % c.engine_count();
    if (!inputs[owner]->available())
      continue;
    if (c.early_frame_release && inputs[owner]->peek().work.final && !releases[owner]->free())
      continue;
    const auto free = std::find_if(p.jobs.begin(), p.jobs.end(), [](const auto& q) { return !q; });
    if (free == p.jobs.end()) {
      ++p.stats.reduction_stalls;
      break;
    }
    MmaAddTask task;
    inputs[owner]->receive(task);
    const auto& w = task.work;
    if (!mma_context_valid(w.context, c.dp.dp_width, c.contexts) || w.owner != owner ||
        w.frame.index >= c.local_slots() || !w.frame.generation || !w.credit ||
        w.index >= w.context.shape.m * w.context.shape.n * (w.final ? 1 : w.context.tree_size) ||
        !task.mask || task.mask > 3 || (w.final && task.mask != 1))
      SC_REPORT_FATAL("tcmodel/ReductionScheduler", "局部任务汇入描述无效");
    /// 根值已由局部读响应移入该有界表项，后续仅访问 C/D，不再引用局部帧。
    if (c.early_frame_release && task.work.final &&
        !releases[owner]->send({task.work.context, task.work.index, task.work.frame}))
      SC_REPORT_FATAL("tcmodel/ReductionScheduler", "提前帧释放的通道预留失效");
    const auto index = static_cast<std::size_t>(free - p.jobs.begin());
    const auto tag   = ++p.generations[index] * p.jobs.size() + index;
    *free            = Impl::Job{task, tag, false, !w.final};
    p.next_input     = (owner + 1) % c.engine_count();
    ++accepted;
  }
  const auto occupied = static_cast<std::size_t>(
      std::count_if(p.jobs.begin(), p.jobs.end(), [](const auto& q) { return q.has_value(); }));
  p.stats.peak_reductions = std::max(p.stats.peak_reductions, occupied);
  p.occupied.write(occupied);
  p.waiting.write(static_cast<std::size_t>(
      std::count_if(p.jobs.begin(), p.jobs.end(), [](const auto& q) { return q && !q->ready; })));
}
void ReductionScheduler::trace(sc_core::sc_trace_file* file) const {
  if (!file)
    throw std::invalid_argument("波形文件不能为空");
  const auto root = std::string(name());
  sc_core::sc_trace(file, impl_->occupied, root + ".occupied");
  sc_core::sc_trace(file, impl_->waiting, root + ".waiting_c");
}
}
