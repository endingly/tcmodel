#include <functional>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <tcmodel/cmodel/deprecated/dp_reduction_store.hpp>
#include <tcmodel/cmodel/deprecated/local_reduction_controller.hpp>
using namespace tcmodel;
namespace {
/** @brief 断言在 Release 下同样有效。 */
void check(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}
/** @brief 真实存储与可选局部控制联合夹具，保留与顶层一致的有限通道。 */
struct Fixture {
  sc_core::sc_signal<bool>    clk{"clk"}, reset{"reset"};
  PipelineChannel<LocalFrame> frames{"frames"}, frame_results{"frame_results"},
      releases{"releases"};
  PipelineChannel<LocalCapacity>            capacity{"capacity"};
  PipelineChannel<MmaWork>                  reservations{"reservations"}, reserved{"reserved"};
  PipelineChannel<LocalReadRequest>         reads{"reads"};
  PipelineChannel<LocalReadResponse>        read_results{"read_results"};
  PipelineChannel<LocalWriteRequest>        leaf{"leaf"}, add{"add"};
  PipelineChannel<MemoryResponse>           lr{"lr"}, ar{"ar"};
  PipelineChannel<MmaCommit>                lc{"lc"}, ac{"ac"};
  PipelineChannel<MmaAddTask>               tasks{"tasks"};
  PipelineChannel<ReductionCredit>          credits{"credits"};
  MmaPipelineConfig                         config;
  DpReductionStore                          store;
  std::unique_ptr<LocalReductionController> control;
  std::uint64_t                             cycle{}, tag{};
  bool                                      drain_acks{true};
  explicit Fixture(bool controlled, std::size_t control_latency = 1)
      : config(make_config(control_latency)), store("store", config) {
    store.clk(clk);
    store.reset(reset);
    store.frames(frames);
    store.frame_results(frame_results);
    store.releases(releases);
    store.capacity(capacity);
    store.reservations(reservations);
    store.reserved(reserved);
    store.reads(reads);
    store.read_results(read_results);
    store.leaf_writes(leaf);
    store.add_writes(add);
    store.leaf_results(lr);
    store.add_results(ar);
    store.leaf_commits(lc);
    store.add_commits(ac);
    if (controlled) {
      control = std::make_unique<LocalReductionController>("control", config);
      control->clk(clk);
      control->reset(reset);
      control->leaf_commits(lc);
      control->add_commits(ac);
      control->reads(reads);
      control->read_results(read_results);
      control->tasks(tasks);
      control->credit_returns(credits);
    }
    reset.write(true);
    edge();
    reset.write(false);
    cycle = 0;
  }
  static MmaPipelineConfig make_config(std::size_t latency) {
    auto c = MmaPipelineConfig::profile(8);
    c.rows = c.columns      = 1;
    c.local.control_latency = latency;
    c.local.slots_per_dp    = 16;  ///< 显式保持窄容量，持续覆盖满池与反压。
    return c;
  }
  void edge() {
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void step() {
    edge();
    ++cycle;
    LocalCapacity cap;
    while (capacity.receive(cap)) {}
    if (drain_acks) {
      MemoryResponse ack;
      while (lr.receive(ack)) {}
      while (ar.receive(ack)) {}
    }
    if (!control) {
      MmaCommit commit;
      while (lc.receive(commit)) {}
      while (ac.receive(commit)) {}
    }
    ReductionCredit credit;
    while (credits.receive(credit)) {}
  }
  void wait(const std::function<bool()>& predicate) {
    for (int i = 0; i < 120 && !predicate(); ++i)
      step();
    check(predicate(), "事务超时或失去前进能力");
  }
  MmaContext context(std::size_t groups, std::uint64_t sequence = 1) {
    MmaContext c;
    c.shape  = {1, 1, 8 * groups};
    c.groups = c.leaves = groups;
    c.tree_size         = 2 * groups - 1;
    c.sequence          = sequence;
    return c;
  }
  LocalFrameHandle admit(const MmaContext& c, std::size_t output = 0) {
    check(frames.send({c, output}), "帧通道已满");
    wait([&] { return frame_results.available() != 0; });
    LocalFrame f;
    frame_results.receive(f);
    return f.handle;
  }
  MmaWork reserve(const MmaContext& c, LocalFrameHandle frame, std::size_t group,
                  std::size_t output = 0) {
    MmaWork w{c, output * c.tree_size + c.leaves - 1 + group, false, output * c.groups + group + 1};
    w.frame = frame;
    check(reservations.send(w), "预留通道已满");
    wait([&] { return reserved.available() != 0; });
    reserved.receive(w);
    return w;
  }
  void write(const MmaWork& w, Fp32Bits value, bool returned = false) {
    auto& port = returned ? add : leaf;
    wait([&] { return port.free() != 0; });
    check(port.send({++tag, {w, value}}), "写入通道已满");
  }
};
/** @brief 两个输出占满共享池，第三个输出在子槽释放后获得同一物理槽的新代次。 */
void dynamic() {
  Fixture              f(false);
  const auto           a = f.context(8, 1), b = f.context(8, 2), c = f.context(2, 3);
  const auto           fa = f.admit(a), fb = f.admit(b), fc = f.admit(c);
  std::vector<MmaWork> aw;
  for (std::size_t i = 0; i < 8; ++i) {
    aw.push_back(f.reserve(a, fa, i));
    f.write(aw.back(), 0x3f800000);
  }
  for (std::size_t i = 0; i < 8; ++i) {
    auto w = f.reserve(b, fb, i);
    f.write(w, 0x40000000);
  }
  f.wait([&] { return f.store.statistics().writes == 16; });
  auto s = f.store.statistics();
  check(s.occupied == 16 && s.free_slots == 0 && s.reserved == 10 && s.peak_over_minimum >= 8,
        "仍按逐输出固定分区或动态池超出容量");
  MmaWork cw{c, 1, false, 21};
  cw.frame = fc;
  f.reservations.send(cw);
  for (int i = 0; i < 5; ++i)
    f.step();
  check(!f.reserved.available() && f.store.statistics().reservation_stalls > 0, "满池仍授权新叶");
  MmaWork parent{a, 3, false, 22};
  parent.frame = fa;
  f.reads.send({++f.tag, parent, 3});
  f.wait([&] { return f.read_results.available() != 0; });
  LocalReadResponse r;
  f.read_results.receive(r);
  check(r.a == 0x3f800000 && r.b == 0x3f800000 && r.work.local.index == aw[0].local.index &&
            r.work.local.generation > aw[0].local.generation,
        "父结果未复用第一个子槽");
  f.wait([&] { return f.reserved.available() != 0; });
  MmaWork grant;
  f.reserved.receive(grant);
  check(grant.local.index == aw[1].local.index && grant.local.generation > aw[1].local.generation,
        "空闲子槽未被其他输出动态使用");
  check(f.store.statistics().occupied == 16, "满池归约后容量守恒失败");
}
/** @brief 真实双端提交一次产生父读，空闲路径在最后子提交后三拍回收子槽。 */
void feedback(std::size_t latency, bool blocked) {
  Fixture    f(true, latency);
  const auto c     = f.context(2);
  const auto frame = f.admit(c);
  auto       a = f.reserve(c, frame, 0), b = f.reserve(c, frame, 1);
  f.drain_acks = false;
  f.write(a, 0x3f800000);
  f.write(b, 0x40000000, true);
  f.wait([&] { return f.lr.available() && f.ar.available(); });
  MemoryResponse left, right;
  f.lr.receive(left);
  f.ar.receive(right);
  check(left.cycle == right.cycle, "两个写端未同拍提交");
  const auto committed = left.cycle;
  f.wait([&] { return f.store.statistics().feedback_samples == 1; });
  const auto s = f.store.statistics();
  check(s.feedback_min == latency + 2 && s.feedback_max == latency + 2, "提交至读响应反馈拍数错误");
  check(f.cycle - 1 == committed + latency + 2 && s.occupied == 1, "子槽回收时刻错误");
  f.wait([&] { return f.tasks.available() != 0; });
  check(f.control->statistics().events == 2, "同拍双提交遗漏或重复");
  const auto task = f.tasks.peek();
  check(!task.work.final && task.mask == 3 && task.a == 0x3f800000 && task.b == 0x40000000,
        "父任务数值未由真实存储读取");
  if (blocked) {
    for (int i = 0; i < 20; ++i)
      f.step();
    check(f.tasks.available() == 1 && f.tasks.peek().work.local.index == task.work.local.index &&
              f.tasks.peek().work.local.generation == task.work.local.generation,
          "阻塞任务不稳定或重复发射");
  }
  MmaAddTask consumed;
  f.tasks.receive(consumed);
  f.write(consumed.work, add_fp32(consumed.a, consumed.b), true);
  f.wait([&] { return f.tasks.available() != 0; });
  MmaAddTask root;
  f.tasks.receive(root);
  check(root.work.final && root.mask == 1 && root.a == 0x40400000, "根读取错误");
  f.releases.send({c, 0, frame});
  f.wait([&] { return f.store.statistics().frames == 0; });
  check(f.store.statistics().occupied == 0 && f.store.statistics().free_slots == 16, "帧未排空");
}
/** @brief 填满局部任务与读响应通道，恢复接收后每个帧都恰好前进一次。 */
void pressure() {
  Fixture f(true);
  auto    c = f.context(1);
  c.shape.n = 8;
  std::vector<LocalFrameHandle> handles;
  for (std::size_t out = 0; out < 8; ++out) {
    handles.push_back(f.admit(c, out));
    auto w = f.reserve(c, handles.back(), 0, out);
    f.write(w, 0x3f800000);
  }
  for (int i = 0; i < 80; ++i)
    f.step();
  check(f.tasks.available() == 2 && f.read_results.available() == 2, "任务和读响应未传播真实反压");
  check(f.store.statistics().occupied > 0 && f.control->statistics().pending > 0,
        "响应阻塞时提前释放子槽或未限制 pending");
  std::set<std::size_t> seen;
  for (int i = 0; i < 200 && seen.size() != 8; ++i) {
    if (f.tasks.available() && f.releases.free()) {
      MmaAddTask task;
      f.tasks.receive(task);
      check(task.work.final && task.a == 0x3f800000 && seen.insert(task.work.index).second,
            "轮询任务丢失、重复或数值错误");
      f.releases.send({c, task.work.index, task.work.frame});
    }
    f.step();
  }
  check(seen.size() == 8, "局部轮询存在饥饿");
  f.wait([&] { return f.store.statistics().frames == 0; });
  check(f.control->statistics().events == 8 && f.store.statistics().occupied == 0,
        "持续反压恢复后未正确排空");
}
/** @brief 帧表条目复用后，旧帧句柄不能通过仍相同的上下文和输出绕过检查。 */
void stale_frame() {
  Fixture    f(false);
  const auto c   = f.context(1);
  const auto old = f.admit(c);
  auto       w   = f.reserve(c, old, 0);
  f.write(w, 0x3f800000);
  for (int i = 0; i < 6; ++i)
    f.step();
  MmaWork root{c, 0, true};
  root.frame = old;
  f.reads.send({++f.tag, root, 1});
  f.wait([&] { return f.read_results.available() != 0; });
  LocalReadResponse r;
  f.read_results.receive(r);
  f.releases.send({c, 0, old});
  f.wait([&] { return f.store.statistics().frames == 0; });
  const auto next = f.admit(c);
  check(next.index == old.index && next.generation > old.generation, "帧条目未按代次复用");
  sc_core::sc_report_handler::set_actions(sc_core::SC_FATAL, sc_core::SC_THROW);
  f.reservations.send(w);
  try {
    for (int i = 0; i < 4; ++i)
      f.step();
  } catch (const sc_core::sc_report& e) {
    check(std::string(e.get_msg()).find("帧代次") != std::string::npos, "旧帧诊断不符");
    return;
  }
  throw std::runtime_error("旧帧句柄未被拒绝");
}
}
int sc_main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "dynamic";
    if (mode == "dynamic")
      dynamic();
    else if (mode == "pressure")
      pressure();
    else if (mode == "stale_frame")
      stale_frame();
    else
      feedback(mode == "latency" ? 3 : 1, mode == "blocked");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
