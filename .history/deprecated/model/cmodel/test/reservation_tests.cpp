#include <iostream>
#include <set>
#include <stdexcept>
#include <tcmodel/cmodel/dp_array.hpp>
#include <tcmodel/cmodel/deprecated/dp_reduction_store.hpp>
using namespace tcmodel;
namespace {
/** @brief 不依赖 NDEBUG 的端口、时序与守恒断言。 */
void check(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}
/** @brief 手动时钟统一在上升沿之前提交驱动，在更新阶段后观察事务。 */
struct Clock {
  sc_core::sc_signal<bool> clk{"clk"}, reset{"reset"};
  void edge() {
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  template <class T>
  void bind(T& m) {
    m.clk(clk);
    m.reset(reset);
  }
  void clear() {
    reset.write(true);
    edge();
    reset.write(false);
  }
};
/** @brief 与顶层相同的两项预留通道；其他端口完整显式绑定。 */
struct Wires {
  PipelineChannel<LocalFrame> frames{"frames", 2}, frame_results{"frame_results", 2},
      releases{"releases", 2};
  PipelineChannel<LocalCapacity>     capacity{"capacity", 2};
  PipelineChannel<MmaWork>           reservations{"reservations", 2}, reserved{"reserved", 2};
  PipelineChannel<LocalReadRequest>  reads{"reads", 2};
  PipelineChannel<LocalReadResponse> read_results{"read_results", 2};
  PipelineChannel<LocalWriteRequest> leaf_writes{"leaf_writes", 2}, add_writes{"add_writes", 2};
  PipelineChannel<MemoryResponse>    leaf_results{"leaf_results", 2}, add_results{"add_results", 2};
  PipelineChannel<MmaCommit>         lc{"local_leaf_commits", 2}, ac{"local_add_commits", 2};
  void bind(DpReductionStore& m) {
    m.frames(frames);
    m.frame_results(frame_results);
    m.releases(releases);
    m.capacity(capacity);
    m.reservations(reservations);
    m.reserved(reserved);
    m.reads(reads);
    m.read_results(read_results);
    m.leaf_writes(leaf_writes);
    m.add_writes(add_writes);
    m.leaf_results(leaf_results);
    m.add_results(add_results);
    m.leaf_commits(lc);
    m.add_commits(ac);
  }
};
/** @brief 只为饱和夹具提供足够槽数，不改变被测拼接深度及端口通道深度。 */
MmaPipelineConfig config(std::size_t width, std::size_t window = 4) {
  auto c = MmaPipelineConfig::profile(width);
  c.rows = c.columns   = 1;
  c.contexts           = 1;
  c.local.slots_per_dp = 64;
  c.reservation_window = window;
  return c;
}
/** @brief 六十四个独立输出，每输出只含一组满宽乘积，固定帧恰为一槽。 */
MmaContext context(std::size_t width, std::uint64_t sequence = 42) {
  MmaContext c;
  c.shape    = {8, 8, width};
  c.sequence = sequence;
  c.groups = c.leaves = c.tree_size = 1;
  return c;
}
/** @brief 显式预先准入输出帧，避免将容量不足误判为预留接口的启动间隔。 */
std::vector<LocalFrameHandle> frames(Clock& clock, Wires& wires, const MmaContext& ctx,
                                     std::size_t count) {
  std::vector<LocalFrameHandle> handles;
  for (std::size_t out = 0; out < count; ++out) {
    check(wires.frames.send({ctx, out}), "帧命令通道已满");
    int wait = 0;
    while (!wires.frame_results.available() && wait++ < 20)
      clock.edge();
    LocalFrame ack;
    check(wires.frame_results.receive(ack) && ack.output == out, "帧预留未确认");
    handles.push_back(ack.handle);
  }
  return handles;
}
/** @brief 每个片段包含完整操作数，测试源每拍可供一组，不扩大模型内部输入缓冲。 */
OperandFlit flit(const MmaContext& ctx, std::size_t out, LocalFrameHandle handle = {0, 1}) {
  OperandFlit f;
  f.batch.context  = ctx;
  f.batch.sequence = out;
  f.batch.row      = out / 8;
  f.batch.column   = out % 8;
  f.batch.rows = f.batch.columns = 1;
  f.batch.lanes                  = ctx.shape.k;
  f.count                        = ctx.shape.k;
  f.destinations                 = 1;
  f.values.fill(0x3c00);
  f.batch.frames = {handle};
  return f;
}
/** @brief 真实阵列与局部存储联合验证连续请求、连续授权及六十四拍连续发射。 */
void burst(std::size_t width, const std::string& mode) {
  const auto       cfg = config(width, mode == "window1" ? 1 : 4);
  Clock            clock;
  Wires            wires;
  DpArray          array("array", cfg);
  DpReductionStore store("store", cfg);
  clock.bind(array);
  clock.bind(store);
  wires.bind(store);
  PipelineChannel<OperandFlit>   a("a", 2), b("b", 2);
  PipelineChannel<ComputeResult> output("output", 2);
  PipelineChannel<MmaIssue>      issues("issues", 2);
  PipelineChannel<MmaBatch>      announcements("announcements", 6);
  if (mode == "early")
    array.announcements(announcements);
  array.a_inputs[0](a);
  array.b_inputs[0](b);
  array.results[0](output);
  array.issues(issues);
  array.reservations[0](wires.reservations);
  array.reserved[0](wires.reserved);
  clock.clear();
  auto ctx     = context(width);
  auto handles = frames(clock, wires, ctx, 64);
  if (mode == "reset") {
    std::size_t sent = 0;
    for (int tick = 0; tick < 12; ++tick) {
      if (sent < 8 && a.free() && b.free()) {
        const auto f = flit(ctx, sent, handles[sent]);
        ++sent;
        a.send(f);
        b.send(f);
      }
      clock.edge();
    }
    check(array.statistics().reservation_requests > 0, "未覆盖在途预留复位");
    clock.clear();
    check(array.statistics().reservation_requests == 0 && store.statistics().occupied == 0,
          "复位保留了授权或占用");
    ctx     = context(width, 43);
    handles = frames(clock, wires, ctx, 64);
  }
  std::size_t                                     sent = 0, received = 0;
  std::size_t                                     announced = 0;
  std::vector<std::uint64_t>                      launches;
  std::set<std::pair<std::size_t, std::uint64_t>> seen_handles;
  std::vector<int>                                requests, grants;
  const auto expected = reduce_fp32(std::vector<Fp32Bits>(width, 0x3f800000));
  for (int tick = 0; tick < 5000 && (received < 64 || launches.size() < 64); ++tick) {
    if (mode == "early" && announced < 64 && announcements.free()) {
      announcements.send(flit(ctx, announced, handles[announced]).batch);
      ++announced;
    }
    if ((mode != "early" || tick >= 30) && sent < 64 && a.free() && b.free()) {
      const auto f = flit(ctx, sent, handles[sent]);
      ++sent;
      a.send(f);
      b.send(f);
    }
    const auto before = array.statistics();
    clock.edge();
    const auto after = array.statistics();
    check(after.reservation_requests - before.reservation_requests <= 1 &&
              after.reservation_grants - before.reservation_grants <= 1,
          "单 DP 每拍预留或授权超限");
    if (mode == "early" && tick == 25)
      check(after.reservation_requests == cfg.reservation_window &&
                after.reservation_grants == cfg.reservation_window && after.dp_tasks == 0,
            "提前通知未覆盖供数等待或超出原窗口");
    if (after.reservation_requests != before.reservation_requests)
      requests.push_back(tick);
    if (after.reservation_grants != before.reservation_grants)
      grants.push_back(tick);
    if (mode != "pressure" || tick >= 30) {
      MmaIssue issue;
      while (issues.receive(issue))
        launches.push_back(issue.cycle);
    }
    if (mode != "pressure" || tick >= 50) {
      ComputeResult result;
      while (output.receive(result)) {
        check(result.work.context.sequence == ctx.sequence && result.work.index == received &&
                  result.work.owner == 0 && result.value == expected,
              "饱和流的数值或任务关联错误");
        check(seen_handles.emplace(result.work.local.index, result.work.local.generation).second,
              "重复分配结果槽");
        ++received;
      }
    }
    check(array.statistics().peak_reservation_window <= cfg.reservation_window, "预留窗口越界");
  }
  check(sent == 64 && received == 64 && launches.size() == 64, "预留流水未完成全部任务");
  const auto stats = array.statistics();
  check(stats.reservation_requests == 64 && stats.reservation_grants == 64 && stats.dp_tasks == 64,
        "预留请求、授权与发射不守恒");
  if (mode == "saturated" || mode == "reset") {
    check(requests.size() == 64 && grants.size() == 64, "预留流水采样不完整");
    for (std::size_t i = 1; i < 64; ++i)
      check(requests[i] == requests[i - 1] + 1 && grants[i] == grants[i - 1] + 1,
            "资源充足时预留请求或授权存在气泡");
  }
  if (mode == "saturated" || mode == "reset")
    for (std::size_t i = 1; i < launches.size(); ++i)
      check(launches[i] == launches[i - 1] + 1, "资源充足时未达到连续六十四拍 II=1");
  if (mode == "window1")
    for (std::size_t i = 1; i < launches.size(); ++i)
      check(launches[i] >= launches[i - 1] + 3, "单项窗口绕过了寄存预留往返");
  if (mode == "pressure")
    check(stats.output_stalls > 0, "没有覆盖结果反压");
  clock.clear();
  check(store.statistics().occupied == 0 && array.statistics().peak_reservation_window == 0,
        "复位未回收预留资源");
}
/** @brief 授权响应堵塞时不得继续消耗槽，恢复后每项仅授权一次。 */
void response_blocked() {
  const auto       cfg = config(8);
  Clock            clock;
  Wires            wires;
  DpReductionStore store("store", cfg);
  clock.bind(store);
  wires.bind(store);
  clock.clear();
  const auto            ctx     = context(8);
  auto                  handles = frames(clock, wires, ctx, 8);
  std::size_t           sent = 0, got = 0;
  std::set<std::size_t> slots;
  for (int tick = 0; tick < 100 && got < 8; ++tick) {
    if (sent < 8 && wires.reservations.free()) {
      MmaWork w{ctx, sent, false};
      w.frame = handles[sent++];
      wires.reservations.send(w);
    }
    clock.edge();
    if (tick == 19)
      check(store.statistics().occupied == 2 && wires.reserved.available() == 2,
            "响应堵塞时超额授权");
    if (tick >= 20) {
      MmaWork w;
      if (wires.reserved.receive(w)) {
        check(w.index == got && slots.insert(w.local.index).second, "恢复后授权错序或重复");
        ++got;
      }
    }
  }
  check(got == 8 && store.statistics().occupied == 8, "授权响应恢复后未前进");
}
/** @brief 未请求或重复返回的槽句柄必须报错，不得关联到其他批次。 */
void invalid_grant(bool duplicate) {
  const auto cfg = config(8);
  Clock      clock;
  Wires      wires;
  DpArray    array("array", cfg);
  clock.bind(array);
  PipelineChannel<OperandFlit>   a("a", 2), b("b", 2);
  PipelineChannel<ComputeResult> output("output", 2);
  PipelineChannel<MmaIssue>      issues("issues", 2);
  array.a_inputs[0](a);
  array.b_inputs[0](b);
  array.results[0](output);
  array.issues(issues);
  array.reservations[0](wires.reservations);
  array.reserved[0](wires.reserved);
  clock.clear();
  MmaWork w{context(8), 0, false};
  w.local = {0, 1};
  if (duplicate) {
    a.send(flit(context(8), 0));
    for (int i = 0; i < 10 && !wires.reservations.available(); ++i)
      clock.edge();
    check(wires.reservations.receive(w), "未生成被测预留请求");
    w.local = {0, 1};
    wires.reserved.send(w);
    clock.edge();
  }
  sc_core::sc_report_handler::set_actions(sc_core::SC_FATAL, sc_core::SC_THROW);
  wires.reserved.send(w);
  try {
    clock.edge();
  } catch (const sc_core::sc_report& report) {
    check(std::string(report.get_msg()).find("预留确认") != std::string::npos, "非法授权诊断不符");
    return;
  }
  throw std::runtime_error("非法预留授权未被拒绝");
}
}
/** @brief 一个进程只建立一个测试平台，以免 SystemC 重复初始化。 */
int sc_main(int argc, char** argv) {
  try {
    const std::string mode  = argc > 1 ? argv[1] : "saturated";
    const auto        width = argc > 2 ? std::stoul(argv[2]) : 8;
    if (mode == "blocked")
      response_blocked();
    else if (mode == "unknown" || mode == "duplicate")
      invalid_grant(mode == "duplicate");
    else
      burst(width, mode);
    std::cout << mode << " DP" << width << "：预留流水及守恒通过\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
