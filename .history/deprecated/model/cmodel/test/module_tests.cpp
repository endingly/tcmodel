#include <algorithm>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <tcmodel/cmodel/banked_memory.hpp>
#include <tcmodel/cmodel/broadcast_network.hpp>
#include <tcmodel/cmodel/dp_array.hpp>
#include <tcmodel/cmodel/deprecated/dp_reduction_store.hpp>
#include <tcmodel/cmodel/fp32_add_pipeline.hpp>
#include <tcmodel/cmodel/mma_request_manager.hpp>
#include <tcmodel/cmodel/mma_scheduler.hpp>
#include <tcmodel/cmodel/operand_collector.hpp>
#include <tcmodel/cmodel/deprecated/reduction_scheduler.hpp>
#include <tcmodel/cmodel/deprecated/result_writer.hpp>
#include <tcmodel/cmodel/deprecated/shared_add_pool.hpp>
using namespace tcmodel;
namespace {
/** @brief 在 Debug 和 Release 下都执行协议检查。 */
void check(bool v, const char* message) {
  if (!v)
    throw std::runtime_error(message);
}
/** @brief 单模块测试统一手动时钟，每次调用完成一个上升沿及其更新阶段。 */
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
/** @brief 独立组件测试使用的显式局部端口连线。 */
struct LocalWires {
  PipelineChannel<LocalFrame>        frames, acks, releases;
  PipelineChannel<LocalCapacity>     capacity;
  PipelineChannel<MmaWork>           reservations, reserved;
  PipelineChannel<LocalReadRequest>  reads;
  PipelineChannel<LocalReadResponse> rr;
  PipelineChannel<LocalWriteRequest> leaf, add;
  PipelineChannel<MemoryResponse>    lr, ar;
  LocalWires(const std::string& n)
      : frames((n + "f").c_str(), 16),
        acks((n + "a").c_str(), 16),
        releases((n + "x").c_str(), 16),
        capacity((n + "c").c_str(), 16),
        reservations((n + "q").c_str(), 16),
        reserved((n + "g").c_str(), 16),
        reads((n + "r").c_str(), 16),
        rr((n + "rr").c_str(), 16),
        leaf((n + "lw").c_str(), 16),
        add((n + "aw").c_str(), 16),
        lr((n + "lr").c_str(), 1),
        ar((n + "ar").c_str(), 1) {}
  PipelineChannel<MmaCommit> lc{"local_leaf_commits", 2}, ac{"local_add_commits", 2};
  void bind(DpReductionStore& m) {
    m.frames(frames);
    m.frame_results(acks);
    m.releases(releases);
    m.capacity(capacity);
    m.reservations(reservations);
    m.reserved(reserved);
    m.reads(reads);
    m.read_results(rr);
    m.leaf_writes(leaf);
    m.add_writes(add);
    m.leaf_results(lr);
    m.add_results(ar);
    m.leaf_commits(lc);
    m.add_commits(ac);
  }
};
/** @brief 验证拍内不可穿透，以及满 FIFO 出队时不能同拍补入。 */
void channel() {
  PipelineChannel<int> q("q", 1);
  check(q.send(7), "空队列不能发送");
  check(!q.available(), "发生同拍穿透");
  sc_core::sc_start(1, sc_core::SC_NS);
  int value{};
  check(q.receive(value) && value == 7, "通道数值错误");
  check(!q.send(8), "使用了本拍刚释放的容量");
  sc_core::sc_start(1, sc_core::SC_NS);
  check(q.send(8), "更新后没有恢复容量");
  q.clear();
  sc_core::sc_start(1, sc_core::SC_NS);
  check(!q.available() && q.free() == 1, "复位保留了待提交事务");
}
/** @brief bank 仲裁、固定读延迟、有限在途响应、写确认以及共享端口公平性。 */
void memory(bool shared) {
  Clock              clock;
  BankedMemoryConfig cfg;
  cfg.capacity       = 128;
  cfg.bank.banks     = shared ? 1 : 2;
  cfg.bank.mode      = shared ? BankPortMode::shared : BankPortMode::separate;
  cfg.read_bandwidth = cfg.write_bandwidth = 4;
  cfg.read_latency                         = 2;
  cfg.write_latency                        = 2;
  cfg.pending                              = 4;
  BankedMemory m("memory", cfg);
  clock.bind(m);
  PipelineChannel<MemoryRequest>  reads("reads", 16), writes("writes", 16);
  PipelineChannel<MemoryResponse> rr("rr", 1), wr("wr", 1);
  m.reads[0](reads);
  m.writes[0](writes);
  m.read_results[0](rr);
  m.write_results[0](wr);
  clock.clear();
  const auto                 base = m.allocate(128);
  std::vector<std::uint32_t> initial(32);
  for (std::size_t i = 0; i < 32; ++i)
    initial[i] = static_cast<std::uint32_t>(100 + i);
  m.initialize(base, initial);
  check(!m.can_allocate(4), "分配容量未被占用");
  reads.send({1, 0, 0});
  reads.send({2, 8, 0});
  reads.send({3, 4, 0});
  if (shared)
    writes.send({4, 0, 777});
  clock.edge();
  check(m.statistics().reads == 0, "入口请求绕过了候选寄存级");
  clock.edge();
  check(m.statistics().reads == (shared ? 1 : 2), "bank 每拍读端口约束错误");
  check(!rr.available(), "读取未经过规定延迟");
  std::map<std::uint64_t, MemoryResponse> got;
  for (int t = 0; t < 40; ++t) {
    clock.edge();
    MemoryResponse r;
    while (rr.receive(r))
      got.emplace(r.tag, r);
    while (wr.receive(r))
      got.emplace(r.tag, r);
  }
  check(got.size() == (shared ? 4 : 3), "bank 争用导致丢事务或饥饿");
  check(got[1].value == 100 && got[2].value == 102 && got[3].value == 101, "读数值或读写顺序错误");
  if (shared)
    check(got[4].value == 777, "写确认没有保存数据");
  check(m.statistics().bank_conflicts > 0, "没有记录 bank 冲突");
  for (std::uint64_t i = 10; i < 26; ++i)
    reads.send({i, 0, 0});
  for (int t = 0; t < 30; ++t)
    clock.edge();
  check(m.statistics().peak_pending <= 2 * cfg.pending, "有限响应预留超限");
  check(m.statistics().response_stalls > 0, "响应阻塞没有传播");
  clock.clear();
  for (int t = 0; t < 10; ++t)
    clock.edge();
  check(!rr.available() && !wr.available(), "复位后出现旧存储事务");
  check(m.allocate(128) == 0, "复位未清空分配表");
  m.release(0);
  check(!m.can_allocate(128), "释放同拍就可重新分配");
  clock.edge();
  check(m.can_allocate(128), "释放未在后续时钟生效");
}
/** @brief 同 bank 多客户端读写共享预算；一个响应端阻塞不饿死其余客户端。 */
void memory_clients() {
  Clock              clock;
  BankedMemoryConfig cfg;
  cfg.clients = 4;
  cfg.pending = 2;
  BankedMemory memory("memory", cfg);
  clock.bind(memory);
  sc_core::sc_vector<PipelineChannel<MemoryRequest>>  reads("reads", 4), writes("writes", 4);
  sc_core::sc_vector<PipelineChannel<MemoryResponse>> rr("rr", 4), wr("wr", 4);
  for (std::size_t i = 0; i < 4; ++i) {
    memory.reads[i](reads[i]);
    memory.writes[i](writes[i]);
    memory.read_results[i](rr[i]);
    memory.write_results[i](wr[i]);
  }
  clock.clear();
  const auto                 base = memory.allocate(cfg.capacity);
  std::vector<std::uint32_t> initial(cfg.capacity / 4);
  for (std::size_t i = 0; i < initial.size(); ++i)
    initial[i] = static_cast<std::uint32_t>(i + 100);
  memory.initialize(base, initial);
  std::array<std::size_t, 4>       sent{}, received{};
  std::array<std::vector<bool>, 4> seen;
  for (auto& flags : seen)
    flags.resize(8);
  bool isolated = false;
  for (int cycle = 0; cycle < 180; ++cycle) {
    for (std::size_t client = 0; client < 4; ++client)
      if (sent[client] < 8) {
        const auto          tag = sent[client], address = (client * 16 + tag) * 128;
        const MemoryRequest request{tag, address, static_cast<std::uint32_t>(0x1000 + tag)};
        if ((client == 3 ? writes[client] : reads[client]).send(request))
          ++sent[client];
      }
    const auto before = memory.statistics();
    clock.edge();
    const auto after = memory.statistics();
    check(after.reads - before.reads + after.writes - before.writes <= 1,
          "同一 bank 在一拍授予了多个读写事务");
    for (std::size_t client = 0; client < 4; ++client) {
      if (client == 0 && cycle < 100)
        continue;
      MemoryResponse response;
      auto&          port = client == 3 ? wr[client] : rr[client];
      if (port.receive(response)) {
        check(response.tag < 8 && !seen[client][response.tag], "跨客户端串标签或重复响应");
        seen[client][response.tag] = true;
        const auto expected = client == 3 ? 0x1000 + response.tag : response.address / 4 + 100;
        check(response.value == expected, "共享存储客户端路由或数据错误");
        ++received[client];
      }
    }
    if (cycle == 90) {
      check(received[1] == 8 && received[2] == 8 && received[3] == 8,
            "阻塞客户端耗尽了其他客户端的资源或写回被饿死");
      check(after.client_reads[0] <= cfg.pending + rr[0].capacity(), "阻塞客户端的有限预留超限");
      isolated = true;
    }
  }
  check(isolated && std::all_of(received.begin(), received.end(), [](auto n) { return n == 8; }),
        "多客户端事务未排空");
  check(memory.statistics().peak_allocated_bytes == cfg.capacity, "物理预留字节统计错误");
  memory.release(0);
  check(!memory.can_allocate(4), "释放同拍复用了存储");
  clock.edge();
  check(memory.statistics().allocated_bytes == 0 && memory.can_allocate(cfg.capacity),
        "延迟释放未归还物理容量");
}
/** @brief 独立手算：字节 0 与 128 属于同 bank 的不同字，须分两拍授权。 */
void memory_timing() {
  Clock        clock;
  BankedMemory memory("memory");
  clock.bind(memory);
  PipelineChannel<MemoryRequest>  reads("reads", 2), writes("writes", 2);
  PipelineChannel<MemoryResponse> rr("rr", 2), wr("wr", 2);
  memory.reads[0](reads);
  memory.writes[0](writes);
  memory.read_results[0](rr);
  memory.write_results[0](wr);
  clock.clear();
  const auto                 base = memory.allocate(132);
  std::vector<std::uint32_t> data(33);
  data[0]  = 0x40003c00;
  data[32] = 0xffff4200;
  memory.initialize(base, data);
  reads.send({0, 0, 0});
  reads.send({1, 128, 0});
  clock.edge();
  check(memory.statistics().reads == 0 && !rr.available(), "输入沿发生了同拍授权或穿透");
  clock.edge();
  check(memory.statistics().reads == 1 && !rr.available(), "第一字授权拍错误");
  clock.edge();
  check(memory.statistics().reads == 2 && rr.available() == 1 && rr.peek().cycle == 2,
        "第二字授权或第一字响应拍错误");
  clock.edge();
  MemoryResponse first, second;
  check(rr.receive(first) && rr.receive(second), "第二字响应没有在第三拍入队");
  check(first.address == 0 && first.value == data[0] && first.cycle == 2 && second.address == 128 &&
            second.value == data[32] && second.cycle == 3,
        "同 bank 两字的数值或延迟错误");
  writes.send({2, 0, 0x12345678});
  clock.edge();
  clock.edge();
  check(!wr.available(), "写入未经过完整延迟");
  clock.edge();
  MemoryResponse ack;
  check(wr.receive(ack) && ack.cycle == 6 && ack.value == 0x12345678, "写入实际提交拍错误");
}
/** @brief 在共同上升沿调用管理接口，检查释放与分配都观察拍初区域。 */
struct AllocationProbe : sc_core::sc_module {
  sc_core::sc_in<bool>              clk{"clk"}, reset{"reset"};
  sc_core::sc_port<MemoryControlIf> memory{"memory"};
  std::size_t                       cycle{}, first{999}, second{999};
  explicit AllocationProbe(const char* name) : sc_module(name) {
    SC_METHOD(tick);
    sensitive << clk.pos();
    dont_initialize();
  }
  void tick() {
    if (reset.read()) {
      cycle = 0;
      first = second = 999;
      return;
    }
    if (cycle == 0)
      memory->release(0);
    if (cycle == 1)
      first = memory->allocate(16);
    if (cycle == 2)
      second = memory->allocate(16);
    ++cycle;
  }
};
/** @brief 相反的模块注册顺序不得改变回收地址及新命令的 bank 映射。 */
void allocation_order() {
  Clock           clock;
  BankedMemory    before("before");
  AllocationProbe left("left"), right("right");
  BankedMemory    after("after");
  clock.bind(before);
  clock.bind(after);
  clock.bind(left);
  clock.bind(right);
  left.memory(before.control);
  right.memory(after.control);
  sc_core::sc_vector<PipelineChannel<MemoryRequest>>  reads("reads", 2), writes("writes", 2);
  sc_core::sc_vector<PipelineChannel<MemoryResponse>> rr("rr", 2), wr("wr", 2);
  before.reads[0](reads[0]);
  before.writes[0](writes[0]);
  before.read_results[0](rr[0]);
  before.write_results[0](wr[0]);
  after.reads[0](reads[1]);
  after.writes[0](writes[1]);
  after.read_results[0](rr[1]);
  after.write_results[0](wr[1]);
  clock.clear();
  check(before.allocate(16) == 0 && after.allocate(16) == 0, "首个分配地址错误");
  for (int i = 0; i < 3; ++i)
    clock.edge();
  check(left.first == 16 && right.first == 16 && left.second == 0 && right.second == 0,
        "时钟进程注册顺序改变了物理分配地址");
  check(before.statistics().peak_allocated_bytes == 32 &&
            after.statistics().peak_allocated_bytes == 32,
        "延迟释放的物理峰值统计遗漏");
}
/** @brief 非满树、目标裁剪、逐跳延迟、复制恰好一次及阻塞叶反压。 */
void broadcast() {
  Clock            clock;
  BroadcastConfig  cfg{3, 2, 2, 2, 1};
  BroadcastNetwork tree("tree", cfg);
  clock.bind(tree);
  PipelineChannel<OperandFlit>                     input("input", 2);
  sc_core::sc_vector<PipelineChannel<OperandFlit>> outputs("outputs", 3);
  tree.input(input);
  for (std::size_t i = 0; i < 3; ++i)
    tree.outputs[i](outputs[i]);
  clock.clear();
  OperandFlit f;
  f.batch.lanes  = 2;
  f.count        = 2;
  f.destinations = 5;
  f.values       = {0x3c00, 0x4000};
  check(input.send(f), "广播入口发送失败");
  std::optional<int> first0, first2;
  std::size_t        count0 = 0, count2 = 0, sent = 1;
  bool               blocked = false;
  for (int t = 0; t < 180; ++t) {
    clock.edge();
    OperandFlit v;
    if (outputs[2].receive(v)) {
      check(v.batch.sequence == count2++, "广播叶输出乱序或重复");
      if (!first2)
        first2 = t;
    }
    if (t >= 30 && outputs[0].receive(v)) {
      check(v.batch.sequence == count0++, "阻塞叶重复或乱序");
    }
    if (!first0 && outputs[0].available())
      first0 = t;
    check(!outputs[1].available(), "数据发送到了掩码外的叶");
    if (sent < 8) {
      f.batch.sequence = sent;
      if (input.send(f))
        ++sent;
      else
        blocked = true;
    }
  }
  check(first2 && *first2 == 4 && first0 && *first0 == 6, "寄存树逐跳延迟与手算不符");
  check(sent == 8 && count0 == 8 && count2 == 8, "广播丢片段");
  check(blocked && tree.statistics().stalls > 0, "阻塞未传回入口");
  check(tree.statistics().peak_occupancy <= tree.node_count() * cfg.depth, "广播缓冲超限");
  input.send(f);
  clock.edge();
  clock.clear();
  for (int t = 0; t < 20; ++t)
    clock.edge();
  for (auto& q : outputs)
    check(!q.available(), "广播复位未清空在途片段");
}
/** @brief 独立加法器的启动间隔、固定首项延迟、旁路和输出稳定性。 */
void add() {
  Clock                        clock;
  sc_core::sc_signal<bool>     iv("iv"), ir("ir"), ov("ov"), ready("ready");
  sc_core::sc_signal<AddToken> input("input"), output("output");
  Fp32AddPipeline              m("add", 3, 2);
  clock.bind(m);
  m.in_valid(iv);
  m.in_ready(ir);
  m.input(input);
  m.out_valid(ov);
  m.out_ready(ready);
  m.output(output);
  clock.clear();
  std::deque<std::pair<AddToken, int>> expected;
  int                                  sent = 0, received = 0, last = -100;
  std::optional<AddToken>              held;
  for (int t = 0; t < 300 && received < 30; ++t) {
    AddToken token{false,
                   0x3f800000,
                   0x40000000,
                   0,
                   static_cast<unsigned>(sent % 3 + 1),
                   static_cast<std::uint64_t>(sent)};
    iv.write(sent < 30);
    input.write(token);
    ready.write(t % 17 >= 5);
    clock.clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    if (held)
      check(ov.read() && output.read() == *held, "加法器阻塞时输出改变");
    held = ov.read() && !ready.read() ? std::optional(output.read()) : std::nullopt;
    if (ov.read() && ready.read()) {
      check(!expected.empty(), "无输入的加法结果");
      const auto [e, accepted] = expected.front();
      expected.pop_front();
      const auto value = e.mask == 1 ? e.a : e.mask == 2 ? e.b : add_fp32(e.a, e.b);
      check(output.read().tag == e.tag && output.read().result == value && t - accepted >= 3,
            "加法数值、标记或延迟错误");
      ++received;
    }
    if (iv.read() && ir.read()) {
      check(t - last >= 2, "加法启动间隔失效");
      last = t;
      expected.emplace_back(token, t);
      ++sent;
    }
    clock.edge();
  }
  check(received == 30, "加法器未排空");
}
/** @brief 满容量复用、真正的 2R2W 并发、写确认阻塞与最终帧释放。 */
void local_store(const std::string& mode) {
  Clock clock;
  auto  cfg = MmaPipelineConfig::profile(4);
  cfg.rows = cfg.columns = 1;
  cfg.contexts           = 3;
  cfg.local.slots_per_dp = 5;
  if (mode == "local_latency") {
    cfg.local.read_latency  = 2;
    cfg.local.write_latency = 3;
  }
  LocalWires       l("local");
  DpReductionStore m("store", cfg);
  clock.bind(m);
  l.bind(m);
  clock.clear();
  std::uint64_t                           tag = 1;
  std::map<std::uint64_t, MemoryResponse> acks;
  auto                                    step = [&] {
    clock.edge();
    MmaCommit event;
    while (l.lc.receive(event)) {}
    while (l.ac.receive(event)) {}
    MemoryResponse r;
    while (l.lr.receive(r))
      acks.emplace(r.tag, r);
    while (l.ar.receive(r))
      acks.emplace(r.tag, r);
  };
  auto wait = [&](auto predicate) {
    for (int i = 0; i < 100 && !predicate(); ++i)
      step();
    check(predicate(), "局部存储事务未前进");
  };
  MmaContext a;
  a.shape  = {1, 1, 8};
  a.groups = a.leaves = 2;
  a.tree_size         = 3;
  auto c              = a;
  c.slot              = 1;
  c.sequence          = 1;
  auto b              = a;
  b.slot              = 2;
  b.sequence          = 2;
  b.shape.k           = 1;
  b.groups = b.leaves = b.tree_size = 1;
  std::array<LocalFrameHandle, 3> handles;
  for (const auto& ctx : {a, c, b}) {
    l.frames.send({ctx, 0});
    wait([&] { return l.acks.available() != 0; });
    LocalFrame ack;
    l.acks.receive(ack);
    handles[ctx.sequence] = ack.handle;
  }
  check(m.statistics().reserved == 5 && m.statistics().frames == 3, "帧信用或数据容量错误");
  auto reserve = [&](const MmaContext& ctx, std::size_t node) {
    MmaWork request{ctx, node, false};
    request.frame = handles[ctx.sequence];
    l.reservations.send(request);
    wait([&] { return l.reserved.available() != 0; });
    MmaWork w;
    l.reserved.receive(w);
    return w;
  };
  auto a0 = reserve(a, 1), a1 = reserve(a, 2), c0 = reserve(c, 1), c1 = reserve(c, 2),
       b0 = reserve(b, 0);
  check(m.statistics().occupied == 5, "未把在途结果计入容量");
  auto write = [&](MmaWork w, Fp32Bits value) {
    const auto id = tag++;
    l.leaf.send({id, {w, value}});
    wait([&] { return acks.contains(id); });
  };
  write(a0, 0x3f800000);
  write(a1, 0x40000000);
  write(c0, 0x40400000);
  write(c1, 0x40800000);
  auto read = [&](const MmaContext& ctx, bool final) {
    const auto id = tag++;
    MmaWork    request{ctx, 0, final};
    request.frame = handles[ctx.sequence];
    l.reads.send({id, request, final ? 1U : 3U});
    wait([&] { return l.rr.available() != 0; });
    LocalReadResponse r;
    l.rr.receive(r);
    return r;
  };
  auto parent_c = read(c, false);
  check(parent_c.a == 0x40400000 && parent_c.b == 0x40800000, "父节点读取快照错误");
  if (mode == "local_duplicate" || mode == "local_invalid") {
    sc_core::sc_report_handler::set_actions(sc_core::SC_FATAL, sc_core::SC_THROW);
    if (mode == "local_duplicate") {
      l.leaf.send({tag++, {parent_c.work, 0}});
      l.add.send({tag++, {parent_c.work, 0}});
    } else {
      MmaWork invalid{a, 0, false};
      invalid.frame = handles[0];
      l.reads.send({tag++, invalid, 1});
    }
    try {
      step();
    } catch (const sc_core::sc_report& report) {
      check(std::string(report.get_msg()).find(mode == "local_duplicate" ? "预留状态" : "掩码") !=
                std::string::npos,
            "局部协议错误诊断不符");
      return;
    }
    throw std::runtime_error("非法局部端口事务未被拒绝");
  }
  if (mode == "local_stale") {
    sc_core::sc_report_handler::set_actions(sc_core::SC_FATAL, sc_core::SC_THROW);
    l.add.send({tag++, {c0, 0}});
    try {
      step();
    } catch (const sc_core::sc_report& report) {
      check(std::string(report.get_msg()).find("代次") != std::string::npos, "旧槽位诊断错误");
      return;
    }
    throw std::runtime_error("过期代次结果未被拒绝");
  }
  step();
  const auto before = m.statistics();
  const auto rid = tag++, bid = tag++, cid = tag++;
  MmaWork    read_a{a, 0, false};
  read_a.frame = handles[0];
  l.reads.send({rid, read_a, 3});
  l.leaf.send({bid, {b0, 0x40a00000}});
  l.add.send({cid, {parent_c.work, add_fp32(parent_c.a, parent_c.b)}});
  step();
  const auto after = m.statistics();
  check(after.reads - before.reads == 2 && after.writes - before.writes == 2, "未实现同拍 2R2W");
  check(!l.rr.available() && !acks.contains(bid) && !acks.contains(cid), "读写绕过配置延迟");
  for (std::size_t i = 1; i < cfg.local.read_latency; ++i) {
    step();
    check(!l.rr.available(), "读响应提前出现");
  }
  step();
  check(l.rr.available(), "读响应没有在规定拍出现");
  LocalReadResponse parent_a;
  l.rr.receive(parent_a);
  check(parent_a.a == 0x3f800000 && parent_a.b == 0x40000000, "成对读取数值错误");
  wait([&] { return acks.contains(bid) && acks.contains(cid); });
  check(acks.at(bid).cycle == parent_a.cycle + cfg.local.write_latency &&
            acks.at(cid).cycle == parent_a.cycle + cfg.local.write_latency,
        "写入未在规定拍提交");
  const auto aid = tag++;
  l.add.send({aid, {parent_a.work, add_fp32(parent_a.a, parent_a.b)}});
  wait([&] { return acks.contains(aid); });
  for (const auto& ctx : {a, c, b}) {
    const auto root = read(ctx, true);
    check(root.a == (ctx.sequence == 0   ? 0x40400000U
                     : ctx.sequence == 1 ? 0x40e00000U
                                         : 0x40a00000U),
          "根结果错误");
    l.releases.send({ctx, 0, handles[ctx.sequence]});
    step();
  }
  step();
  check(m.statistics().occupied == 0 && m.statistics().reserved == 0 && m.statistics().frames == 0,
        "局部帧没有排空");
  check(m.statistics().reads == 7 && m.statistics().writes == 7, "局部节点未恰好读写一次");
  /// 响应阻塞时固定到期提交，恢复后仅返回一次；复位清理全部预留。
  l.frames.send({a, 0});
  wait([&] { return l.acks.available() != 0; });
  LocalFrame ack;
  l.acks.receive(ack);
  handles[0] = ack.handle;
  a0         = reserve(a, 1);
  a1         = reserve(a, 2);
  l.leaf.send({tag++, {a0, 0x3f800000}});
  l.leaf.send({tag++, {a1, 0x40000000}});
  for (int i = 0; i < 20; ++i)
    clock.edge();
  check(l.lr.available() == 1, "阻塞响应通道容量失效");
  const auto root = read(a, false);
  check(root.a == 0x3f800000 && root.b == 0x40000000, "确认阻塞改变写入可见性");
  clock.clear();
  step();
  check(m.statistics().occupied == 0 && m.statistics().reserved == 0 && m.statistics().frames == 0,
        "复位没有清除局部资源");
}

/** @brief 一个 DP 缺少 B 时，其他 DP 仍可独立完成任务。 */
void array() {
  Clock clock;
  auto  cfg             = MmaPipelineConfig::profile(4);
  cfg.reduction_credits = 0;
  cfg.rows              = 1;
  cfg.columns           = 2;
  DpArray m("array", cfg);
  clock.bind(m);
  sc_core::sc_vector<PipelineChannel<OperandFlit>>   a("a", 2), b("b", 2);
  sc_core::sc_vector<PipelineChannel<ComputeResult>> results("results", 2);
  sc_core::sc_vector<PipelineChannel<MmaWork>>       rq("rq", 2), rg("rg", 2);
  PipelineChannel<MmaIssue>                          issues("issues", 4);
  for (std::size_t i = 0; i < 2; ++i) {
    m.a_inputs[i](a[i]);
    m.b_inputs[i](b[i]);
    m.results[i](results[i]);
    m.reservations[i](rq[i]);
    m.reserved[i](rg[i]);
  }
  m.issues(issues);
  clock.clear();
  OperandFlit f;
  f.count                = 4;
  f.batch.lanes          = 4;
  f.batch.context.shape  = {1, 2, 4};
  f.batch.context.groups = f.batch.context.leaves = f.batch.context.tree_size = 1;
  f.batch.rows                                                                = 1;
  f.batch.columns                                                             = 2;
  f.batch.frames                                                              = {{0, 1}, {0, 1}};
  f.values.fill(0x3c00);
  a[0].send(f);
  b[0].send(f);
  a[1].send(f);
  for (int t = 0; t < 30; ++t) {
    clock.edge();
    for (std::size_t i = 0; i < 2; ++i) {
      MmaWork w;
      if (rq[i].receive(w)) {
        w.local = {0, 1};
        rg[i].send(w);
      }
    }
  }
  ComputeResult r;
  check(results[0].receive(r) && r.value == 0x40800000 && r.work.index == 0,
        "首个 DP 被缺操作数的同批 DP 阻塞");
  check(!results[1].available(), "未收齐操作数就发射");
  b[1].send(f);
  for (int t = 0; t < 30; ++t) {
    clock.edge();
    for (std::size_t i = 0; i < 2; ++i) {
      MmaWork w;
      if (rq[i].receive(w)) {
        w.local = {0, 1};
        rg[i].send(w);
      }
    }
  }
  check(results[1].receive(r) && r.work.index == 1 && r.value == 0x40800000, "第二个 DP 结果错误");
  check(m.statistics().dp_tasks == 2, "阵列任务数不正确");
}
/** @brief 事件只唤醒依赖节点，数值必须来自存储响应，不能使用提交事件中的值旁路。 */
void reduction(bool early = false) {
  Clock clock;
  auto  cfg = MmaPipelineConfig::profile(4);
  cfg.rows = cfg.columns = cfg.adders = cfg.contexts = 1;
  cfg.queues.reductions                              = 1;
  cfg.reduction_credits                              = 0;
  cfg.early_frame_release                            = early;
  ReductionScheduler m("reduction", cfg);
  clock.bind(m);
  PipelineChannel<MmaAddTask>     input("input", 2), tasks("tasks", 1);
  PipelineChannel<MemoryRequest>  cr("cr", 2);
  PipelineChannel<MemoryResponse> cv("cv", 2);
  PipelineChannel<LocalFrame>     released("released", 2);
  m.inputs[0](input);
  m.tasks(tasks);
  m.c_reads(cr);
  m.c_results(cv);
  m.releases[0](released);
  clock.clear();
  MmaContext ctx;
  ctx.shape  = {1, 1, 8};
  ctx.groups = ctx.leaves = 2;
  ctx.tree_size           = 3;
  ctx.c                   = 80;
  MmaWork work{ctx, 0, false, 11};
  work.frame = {0, 1};
  work.local = {0, 2};
  input.send({work, 0x3f800000, 0x40000000, 3});
  std::size_t                  got = 0, reads = 0;
  bool                         released_early = false;
  std::optional<MemoryRequest> held_c;
  for (int t = 0; t < 100 && got < 2; ++t) {
    clock.edge();
    if (early && t == 8) {
      check(input.available() && reads == 0, "释放通道阻塞时消费了根或发起 C 读取");
      LocalFrame dummy;
      check(released.receive(dummy) && released.receive(dummy), "未覆盖满释放通道");
    }
    if (early && t == 9)
      check(tasks.send({}), "无法注入最终任务出口反压");
    MemoryRequest r;
    if (cr.receive(r)) {
      check(r.address == 80, "最终 C 地址错误");
      ++reads;
      if (early)
        held_c = r;
      else
        cv.send({r.tag, r.address, 0x40800000, 0});
    }
    if (early && held_c && t < 20) {
      LocalFrame release;
      if (released.receive(release)) {
        check(!released_early && release.handle == work.frame, "提前帧信用重复或关联错误");
        released_early = true;
      }
      check(got == 1, "C 阻塞时提前发出最终加法任务");
    }
    if (held_c && t == 20) {
      check(released_early, "根已进入任务表却仍等待 C 才归还帧");
      cv.send({held_c->tag, held_c->address, 0x40800000, 0});
      held_c.reset();
    }
    MmaAddTask task;
    if (early && t >= 9 && t < 24)
      continue;
    if (early && t == 24) {
      check(tasks.receive(task) && task.work.credit == 0, "出口反压时任务内容被替换");
      continue;
    }
    if (tasks.receive(task)) {
      if (got == 0) {
        check(!task.work.final && task.a == 0x3f800000 && task.b == 0x40000000,
              "局部任务数值被改写");
        work.final  = true;
        work.credit = 12;
        if (early)
          check(released.send({}) && released.send({}), "无法注入帧释放反压");
        input.send({work, 0x40400000, 0, 1});
      } else
        check(task.work.final && task.a == 0x40400000 && task.b == 0x40800000 && task.mask == 3,
              "最终 C 任务未补齐操作数");
      ++got;
    }
  }
  LocalFrame release;
  check(got == 2 && reads == 1 &&
            (early ? released_early && !released.available()
                   : released.receive(release) && release.handle == work.frame),
        "最终任务未释放正确帧");
  check(m.statistics().peak_reductions <= 1, "共享任务表超限");
}
/** @brief 写回确认之前不能唤醒依赖，选择级和有限队列必须产生实际阻塞。 */
void writer(bool invalid_owner = false) {
  Clock clock;
  auto  cfg             = MmaPipelineConfig::profile(4);
  cfg.reduction_credits = 0;
  cfg.rows = cfg.columns = cfg.adders = 1;
  cfg.writeback_queue                 = 2;
  cfg.writeback_latency               = 2;
  ResultWriter m("writer", cfg);
  clock.bind(m);
  sc_core::sc_vector<PipelineChannel<ComputeResult>> input("input", 2);
  PipelineChannel<LocalWriteRequest>                 pw("pw", 1), aw("aw", 1);
  PipelineChannel<MemoryRequest>                     dw("dw", 1);
  PipelineChannel<MemoryResponse>                    aa("aa", 1);
  PipelineChannel<MemoryResponse>                    pa("pa", 1), da("da", 1);
  PipelineChannel<MmaCommit>                         done("done", 1);
  for (std::size_t i = 0; i < 2; ++i)
    m.inputs[i](input[i]);
  m.leaf_writes[0](pw);
  m.add_writes[0](aw);
  m.add_results[0](aa);
  m.d_writes(dw);
  m.leaf_results[0](pa);
  m.d_results(da);
  m.completions(done);
  PipelineChannel<ReductionCredit> credits("credits", 2);
  m.credit_returns[0](credits);
  clock.clear();
  MmaContext ctx;
  ctx.shape  = {1, 1, 1};
  ctx.groups = ctx.leaves = ctx.tree_size = 1;
  ctx.d                                   = 36;
  if (invalid_owner) {
    MmaWork bad{ctx, 0, false};
    bad.owner = std::numeric_limits<std::size_t>::max();
    sc_core::sc_report_handler::set_actions(sc_core::SC_FATAL, sc_core::SC_THROW);
    input[0].send({bad, 0x3f800000});
    try {
      for (int t = 0; t < 8; ++t)
        clock.edge();
    } catch (const sc_core::sc_report& report) {
      check(std::string(report.get_msg()).find("所属 DP") != std::string::npos,
            "非法所属 DP 未得到明确诊断");
      return;
    }
    throw std::runtime_error("非法所属 DP 没有被拒绝");
  }
  input[0].send({{ctx, 0, false}, 0x3f800000});
  input[1].send({{ctx, 0, true}, 0x40000000});
  std::optional<LocalWriteRequest> partial;
  for (int t = 0; t < 8; ++t) {
    clock.edge();
    LocalWriteRequest r;
    if (pw.receive(r)) {
      check(t >= 2, "写回绕过选择寄存级");
      partial = r;
    }
    check(!done.available(), "存储确认前发出完成事件");
  }
  check(partial.has_value() && dw.available(), "归约结果没有使用保留的写回容量");
  pa.send({partial->tag, 0, static_cast<Fp32Bits>(partial->result.value), 7});
  credits.send({partial->result.work.credit});
  bool got_final = false;
  for (int t = 0; t < 30; ++t) {
    clock.edge();
    MmaCommit     e;
    MemoryRequest r;
    if (dw.receive(r)) {
      check(r.address == 36, "D 写地址错误");
      da.send({r.tag, r.address, r.value, 12});
    }
    if (done.receive(e)) {
      check(e.work.final && e.value == 0x40000000, "D 完成事件错误");
      got_final = true;
    }
  }
  check(m.statistics().credits_in_use == 0 && got_final && m.statistics().peak_writebacks == 2,
        "写回未完成或容量超限");
}
/** @brief 批次按 K 分组最内层遍历，并裁剪二维尾部。 */
void scheduler() {
  Clock clock;
  auto  cfg             = MmaPipelineConfig::profile(4);
  cfg.reduction_credits = 0;
  cfg.rows              = 2;
  cfg.columns           = 3;
  cfg.operand_reuse     = false;
  MmaScheduler m("scheduler", cfg);
  clock.bind(m);
  PipelineChannel<MmaContext> commands("commands", 1);
  PipelineChannel<MmaBatch>   batches("batches", 1);
  m.commands(commands);
  m.batches(batches);
  PipelineChannel<OperandPanelRelease> panels("panels", 2);
  m.panel_releases(panels);
  sc_core::sc_vector<PipelineChannel<LocalFrame>> frames("frames", cfg.engine_count()),
      acks("acks", cfg.engine_count());
  sc_core::sc_vector<PipelineChannel<LocalCapacity>> credits("credits", cfg.engine_count());
  for (std::size_t i = 0; i < cfg.engine_count(); ++i) {
    m.frames[i](frames[i]);
    m.frame_results[i](acks[i]);
    m.capacity[i](credits[i]);
  }
  clock.clear();
  for (auto& credit : credits)
    credit.send({cfg.local_slots()});
  MmaContext ctx;
  ctx.shape     = {3, 5, 7};
  ctx.groups    = 2;
  ctx.leaves    = 2;
  ctx.tree_size = 3;
  commands.send(ctx);
  std::size_t count = 0;
  for (int t = 0; t < 50; ++t) {
    clock.edge();
    for (std::size_t i = 0; i < cfg.engine_count(); ++i) {
      LocalFrame f;
      if (frames[i].receive(f)) {
        f.handle = {f.output, 1};
        acks[i].send(f);
      }
    }
    MmaBatch b;
    if (batches.receive(b)) {
      check(b.group == count % 2 && b.row == (count / 4) * 2 && b.column == ((count / 2) % 2) * 3,
            "批次地址遍历错误");
      check(b.rows == (b.row ? 1 : 2) && b.columns == (b.column ? 2 : 3) &&
                b.lanes == (b.group ? 3 : 4),
            "批次尾部掩码错误");
      ++count;
    }
  }
  check(count == 8, "调度重复或遗漏批次");
}
/** @brief 独立收集器仅经内存响应取得数值，并为每根广播生成一次片段。 */
void collector() {
  Clock clock;
  auto  cfg             = MmaPipelineConfig::profile(4);
  cfg.reduction_credits = 0;
  cfg.rows = cfg.columns = 1;
  cfg.broadcast_width    = 2;
  cfg.operand_reuse      = false;
  OperandCollector m("collector", cfg);
  clock.bind(m);
  PipelineChannel<MmaBatch>       batches("batches", 1);
  PipelineChannel<MemoryRequest>  ar("ar", 8), br("br", 8);
  PipelineChannel<MemoryResponse> av("av", 8), bv("bv", 8);
  PipelineChannel<OperandFlit>    af("af", 1), bf("bf", 1);
  m.batches(batches);
  PipelineChannel<OperandPanelRelease> panels("panels", 2);
  m.panel_releases(panels);
  m.a_reads(ar);
  m.b_reads(br);
  m.a_results(av);
  m.b_results(bv);
  m.a_roots[0](af);
  m.b_roots[0](bf);
  clock.clear();
  MmaBatch batch;
  batch.context.groups = batch.context.leaves = batch.context.tree_size = 1;
  batch.context.shape                                                   = {1, 1, 3};
  batch.rows = batch.columns = 1;
  batch.lanes                = 3;
  batch.context.b            = 8;
  batch.context.c            = 16;
  batch.context.d            = 20;
  batches.send(batch);
  std::size_t reads = 0, fa = 0, fb = 0;
  for (int t = 0; t < 40; ++t) {
    clock.edge();
    MemoryRequest r;
    while (ar.receive(r)) {
      av.send({r.tag, r.address, r.address == 0 ? 0x40003c00U : 0xffff4200U, 0});
      ++reads;
    }
    while (br.receive(r)) {
      bv.send({r.tag, r.address, r.address == 8 ? 0x45004400U : 0xffff4600U, 0});
      ++reads;
    }
    OperandFlit f;
    if (af.receive(f)) {
      check(f.offset == fa * 2 && f.count == (fa ? 1 : 2) &&
                f.values[0] == (fa ? 0x4200 : 0x3c00) && (fa || f.values[1] == 0x4000),
            "A 广播片段错误");
      ++fa;
    }
    if (bf.receive(f)) {
      check(f.offset == fb * 2 && f.count == (fb ? 1 : 2) &&
                f.values[0] == (fb ? 0x4600 : 0x4400) && (fb || f.values[1] == 0x4500),
            "B 广播片段错误");
      ++fb;
    }
  }
  check(reads == 4 && fa == 2 && fb == 2, "收集器重复读或漏发");
} /** @brief 共享加法池在一个输出被长期阻塞时，其他单元仍可工作并最终排空。 */
void pool() {
  Clock clock;
  auto  cfg             = MmaPipelineConfig::profile(4);
  cfg.reduction_credits = 0;
  cfg.adders            = 2;
  cfg.adder_latency     = 3;
  cfg.adder_ii          = 2;
  cfg.engine_queue      = 1;
  SharedAddPool m("pool", cfg);
  clock.bind(m);
  PipelineChannel<MmaAddTask>                        tasks("tasks", 2);
  sc_core::sc_vector<PipelineChannel<ComputeResult>> results("results", 2);
  m.tasks(tasks);
  for (std::size_t i = 0; i < 2; ++i)
    m.results[i](results[i]);
  clock.clear();
  std::size_t       sent = 0, received = 0;
  bool              early = false;
  std::vector<bool> seen(24);
  for (int t = 0; t < 300 && received < 24; ++t) {
    if (sent < 24) {
      MmaAddTask task;
      task.work.index = sent;
      task.a          = 0x3f800000;
      task.b          = 0x40000000;
      task.mask       = static_cast<unsigned>(sent % 3 + 1);
      if (tasks.send(task))
        ++sent;
    }
    clock.edge();
    for (std::size_t i = 0; i < 2; ++i) {
      if (i == 0 && t < 70)
        continue;
      ComputeResult r;
      if (results[i].receive(r)) {
        const auto index = r.work.index;
        check(index < seen.size() && !seen[index], "共享加法池重复或串任务");
        seen[index]         = true;
        const auto expected = index % 3 == 0   ? 0x3f800000U
                              : index % 3 == 1 ? 0x40000000U
                                               : 0x40400000U;
        check(r.value == expected, "共享加法池数值错误");
        if (t < 70)
          early = true;
        ++received;
      }
    }
  }
  check(sent == 24 && received == 24 && early, "单个加法输出阻塞了整个池或未能排空");
  check(m.statistics().add_tasks == 24 && m.statistics().binary_adds == 8,
        "共享加法池操作计数错误");
}
/** @brief 请求管理器通过公开存储管理接口独立运行，完成返回遵循实际完成顺序。 */
void manager() {
  Clock clock;
  auto  cfg             = MmaPipelineConfig::profile(4);
  cfg.reduction_credits = 0;
  cfg.rows = cfg.columns = 1;
  cfg.contexts           = 2;
  struct Store {
    BankedMemory                    memory;
    PipelineChannel<MemoryRequest>  reads, writes;
    PipelineChannel<MemoryResponse> rr, wr;
    Store(const std::string& name, std::size_t size)
        : memory(name.c_str(), {size}),
          reads((name + "r").c_str()),
          writes((name + "w").c_str()),
          rr((name + "rr").c_str()),
          wr((name + "wr").c_str()) {
      memory.reads[0](reads);
      memory.writes[0](writes);
      memory.read_results[0](rr);
      memory.write_results[0](wr);
    }
  } shared("shared", cfg.shared.capacity);
  clock.bind(shared.memory);
  MmaRequestManager m("manager", cfg);
  clock.bind(m);
  m.shared_memory(shared.memory.control);
  sc_core::sc_signal<bool>        iv("iv"), ir("ir"), ov("ov"), ready("ready");
  sc_core::sc_signal<MmaRequest>  input("input");
  sc_core::sc_signal<MmaResponse> output("output");
  PipelineChannel<MmaContext>     commands("commands", 1);
  PipelineChannel<MmaCommit>      completions("completions", 2);
  PipelineChannel<MmaIssue>       issues("issues", 2);
  m.in_valid(iv);
  m.in_ready(ir);
  m.input(input);
  m.out_valid(ov);
  m.out_ready(ready);
  m.output(output);
  m.commands(commands);
  m.completions(completions);
  m.issues(issues);
  clock.clear();
  MmaRequest request;
  request.shape = {1, 1, 1};
  request.a     = {0x3c00};
  request.b     = {0x3c00};
  request.c     = {0};
  request.tag   = 42;
  std::vector<MmaContext> contexts;
  std::size_t             sent = 0;
  for (int t = 0; t < 20 && contexts.size() < 2; ++t) {
    iv.write(sent < 2);
    input.write(request);
    sc_core::sc_start(1, sc_core::SC_NS);
    if (iv.read() && ir.read())
      ++sent;
    clock.edge();
    MmaContext ctx;
    if (commands.receive(ctx))
      contexts.push_back(ctx);
  }
  check(contexts.size() == 2 && contexts[0].sequence != contexts[1].sequence,
        "管理器没有生成独立内部上下文");
  iv.write(false);
  const auto time = m.statistics().cycles;
  issues.send({contexts[0].slot, contexts[0].sequence, time});
  issues.send({contexts[1].slot, contexts[1].sequence, time});
  completions.send({{contexts[1], 0, true}, 0x40000000, time});
  completions.send({{contexts[0], 0, true}, 0x3f800000, time + 1});
  for (int t = 0; t < 6; ++t)
    clock.edge();
  check(ov.read() && output.read().d == std::vector<Fp32Bits>{0x40000000},
        "没有按计算完成顺序返回");
  const auto held = output.read();
  iv.write(true);
  input.write(request);
  sc_core::sc_start(1, sc_core::SC_NS);
  for (int t = 0; t < 4; ++t) {
    check(!ir.read() && ov.read() && output.read() == held, "阻塞期间释放了资源或改变响应");
    clock.edge();
  }
  iv.write(false);
  ready.write(true);
  std::size_t retired = 0;
  for (int t = 0; t < 12; ++t) {
    sc_core::sc_start(1, sc_core::SC_NS);
    if (ov.read()) {
      const auto expected = retired == 0 ? 0x40000000U : 0x3f800000U;
      check(output.read().tag == 42 && output.read().d == std::vector<Fp32Bits>{expected},
            "重复 tag 导致上下文混淆");
      ++retired;
    }
    clock.edge();
  }
  check(retired == 2 && m.statistics().retired == 2, "管理器没有完成返回");
}

}
/** @brief 每个进程单独验证一个公开组件，避免依赖顶层隐藏状态。 */
int sc_main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "channel")
      channel();
    else if (mode == "memory")
      memory(false);
    else if (mode == "shared_memory")
      memory(true);
    else if (mode == "allocation_order")
      allocation_order();
    else if (mode == "memory_timing")
      memory_timing();
    else if (mode == "memory_clients")
      memory_clients();
    else if (mode == "broadcast")
      broadcast();
    else if (mode == "add")
      add();
    else if (mode == "local_store" || mode == "local_latency" || mode == "local_stale" ||
             mode == "local_duplicate" || mode == "local_invalid")
      local_store(mode);
    else if (mode == "array")
      array();
    else if (mode == "reduction")
      reduction();
    else if (mode == "early_reduction")
      reduction(true);
    else if (mode == "writer")
      writer();
    else if (mode == "writer_invalid_owner")
      writer(true);
    else if (mode == "scheduler")
      scheduler();
    else if (mode == "collector")
      collector();
    else if (mode == "manager")
      manager();
    else if (mode == "pool")
      pool();
    else
      throw std::invalid_argument("未知子模块测试");
    std::cout << mode << " 独立协议及时序验证通过\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
