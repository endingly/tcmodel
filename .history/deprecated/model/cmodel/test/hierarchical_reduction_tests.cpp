#include <array>
#include <iostream>
#include <set>
#include <stdexcept>
#include <tcmodel/cmodel/hierarchical_reduction.hpp>

namespace {
using namespace tcmodel;
void check(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

struct Ports {
  PipelineChannel<LocalFrame>    frames, acks;
  PipelineChannel<LocalCapacity> capacity;
  PipelineChannel<MmaWork>       reservations, reserved;
  PipelineChannel<ComputeResult> data;
  std::array<LocalFrame, 16>     ids{};
  std::size_t                    credits{};
  Ports()
      : frames(sc_core::sc_gen_unique_name("frame")),
        acks(sc_core::sc_gen_unique_name("ack")),
        capacity(sc_core::sc_gen_unique_name("capacity")),
        reservations(sc_core::sc_gen_unique_name("request")),
        reserved(sc_core::sc_gen_unique_name("grant")),
        data(sc_core::sc_gen_unique_name("data")) {}
};
// 每四拍更换 K 分组，连续 128 个批次，跨两条完整 MMA。
void run(bool stale, bool lightweight, bool stale_write, bool burst, bool preference) {
  auto config         = MmaPipelineConfig::profile(8);
  config.architecture = ReductionArchitecture::hierarchical;
  if (burst) {
    config.architecture           = ReductionArchitecture::reconfigurable;
    config.adders                 = 24;
    config.hierarchy.frames       = 8;
    config.hierarchy.l0_burst     = 4;
    config.hierarchy.l0_tail_fifo = 1;
    if (preference) {
      config.use_tmem                = true;
      config.hierarchy.pair_slots    = {8, 4, 4};
      config.hierarchy.l0_priority   = 1;
      config.hierarchy.l0_tail_share = 2;
      config.hierarchy.pair_ports    = BankPortMode::shared;
    }
  }
  if (lightweight) {
    config.architecture      = ReductionArchitecture::reconfigurable;
    config.frame_admission   = FrameAdmissionPolicy::direct_short_k;
    config.short_entries     = 1;
    config.queues.reductions = 1;
    if (stale_write) {
      config.use_tmem             = true;
      config.tmem.tag_ack         = true;
      config.hierarchy.write_tags = 16;
      config.writeback_queue      = 32;
    }
  }
  sc_core::sc_signal<bool> clk, reset;
  HierarchicalReduction    dut("dut", config);
  dut.clk(clk);
  dut.reset(reset);
  std::array<Ports, 16> ports;
  for (std::size_t i = 0; i < 16; ++i) {
    auto& p = ports[i];
    dut.frames[i](p.frames);
    dut.frame_results[i](p.acks);
    dut.capacity[i](p.capacity);
    dut.reservations[i](p.reservations);
    dut.reserved[i](p.reserved);
    dut.inputs[i](p.data);
  }
  PipelineChannel<MemoryRequest>  c("c", 128), d("d", 128);
  PipelineChannel<MemoryResponse> cr("cr", 128), dr("dr", 128);
  PipelineChannel<MmaCommit>      commits("commits", 64);
  dut.c_reads(c);
  dut.d_writes(d);
  dut.c_results(cr);
  dut.d_results(dr);
  dut.completions(commits);
  auto edge = [&] {
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
  };
  reset.write(true);
  edge();
  reset.write(false);
  if (burst) {
    // 两个所有者各准备八组左右值。保持右值队首连续有效，逐拍检查双方的授权界限。
    std::array<std::array<MmaWork, 8>, 2> rights{};
    for (std::size_t j = 0; j < 8; ++j) {
      for (std::size_t i = 0; i < 2; ++i) {
        MmaContext ctx{{16, 8, 16}, 0, 0, 0, 0, 0, 2, 2, 3, 1, 0};
        check(ports[i].frames.send({ctx, j / 2 * 32 + j % 2 * 4 + i}), "连续授权帧阻塞");
      }
      edge();
      for (std::size_t i = 0; i < 2; ++i)
        check(ports[i].acks.receive(ports[i].ids[j]), "未分配测试帧");
      for (std::size_t g = 0; g < 2; ++g) {
        for (std::size_t i = 0; i < 2; ++i) {
          const auto& f = ports[i].ids[j];
          MmaWork     w{f.context, f.output * 3 + 1 + g};
          w.owner = i;
          w.frame = f.handle;
          check(ports[i].reservations.send(w), "测试预留阻塞");
        }
        edge();
        for (std::size_t i = 0; i < 2; ++i) {
          auto& w = rights[i][j];
          check(ports[i].reserved.receive(w), "测试预留未授权");
          if (!g)
            check(ports[i].data.send({w, 0x3f800000}), "测试左值阻塞");
        }
      }
    }
    std::array<std::size_t, 2> sent{};
    for (std::size_t t = 0; t < 16; ++t) {
      for (std::size_t i = 0; i < 2; ++i) {
        auto&         p = ports[i];
        LocalCapacity cap;
        while (p.capacity.receive(cap))
          p.credits += cap.words;
        if (p.data.free() && sent[i] < 8)
          check(p.data.send({rights[i][sent[i]++], 0x3f800000}), "测试右值阻塞");
      }
      const auto before = dut.statistics();
      edge();
      const auto after = dut.statistics();
      // 剩余左值少的一侧在第 5 次必须让出一次。下一拍双方仍就绪，余量为 4 对 7。
      const auto winner = preference ? (t == 4 || t >= 9 ? 1U : 0U) : t / 4 % 2;
      for (std::size_t i = 0; i < 2; ++i)
        check(after.local[i].reads - before.local[i].reads == (winner == i),
              "右值持续竞争时授权顺序错误");
    }
    check(!dut.statistics().bounded.peak_l0_order, "二元根不应留下 L1 顺序位");
    return;
  }
  if (lightweight) {
    auto& p     = ports[0];
    auto  grant = [&](std::uint64_t sequence) {
      MmaWork w{MmaContext{{1, 1, 8}, 0, 0, 0, 0, 0, 1, 1, 1, sequence, 0}, 0};
      w.short_root        = true;
      w.context.overwrite = stale_write;
      check(p.reservations.send(w), "轻量预留阻塞");
      edge();
      check(p.reserved.receive(w) && w.short_root && w.local.generation, "轻量预留失败");
      return w;
    };
    if (stale_write) {
      // 复位后重新占用同一个标签位置，随后注入旧确认。
      auto write = [&](std::uint64_t seq) {
        auto w = grant(seq);
        check(p.data.send({w, 0x3f800000}), "写入前阻塞");
        for (int i = 0; i < 30 && !d.available(); ++i)
          edge();
        MemoryRequest req;
        check(d.receive(req) && dut.statistics().bounded.live_tags == 1, "未分配写标签");
        return req.tag;
      };
      auto old_tag = write(1);
      reset.write(true);
      edge();
      reset.write(false);
      auto new_tag = write(2);
      check(old_tag != new_tag && old_tag % 16 == new_tag % 16, "写标签代次未更新");
      check(dr.send({old_tag, 0, 0, 0}), "旧确认注入失败");
      sc_core::sc_report_handler::set_actions(sc_core::SC_FATAL, sc_core::SC_THROW);
      try {
        edge();
      } catch (const sc_core::sc_report& e) {
        check(std::string(e.get_msg()).find("过期或重复的 D") != std::string::npos, "错误诊断不符");
        return;
      }
      throw std::runtime_error("过期写确认未被拒绝");
    }
    auto old = grant(1);
    check(p.data.send({old, 0x3f800000}), "轻量结果阻塞");
    edge();
    check(!dut.statistics().short_live, "根表接收后未释放标签");
    auto fresh = grant(2);
    check(fresh.local.index == old.local.index && fresh.local.generation > old.local.generation,
          "轻量标签代次未递增");
    // 暂停第一个根的 C 响应，后继根必须在 L0 入口保留有效标签。
    check(p.data.send({fresh, 0x40000000}), "无法发送后继根");
    for (int t = 0; t < 4; ++t) {
      edge();
      const auto st = dut.statistics();
      check(st.short_live == 1 && st.short_releases == 1 &&
                st.root_table_full == std::size_t(t + 1) && p.data.available() &&
                p.data.peek().value == 0x40000000,
            "根表阻塞时释放了标签或丢失数据");
    }
    MemoryRequest first;
    check(c.receive(first) && cr.send({first.tag, first.address, 0x3f800000, 0}),
          "无法恢复 C 响应");
    for (int t = 0; t < 8 && dut.statistics().short_live; ++t)
      edge();
    check(!dut.statistics().short_live && dut.statistics().short_releases == 2,
          "反压解除后未回收标签");
    fresh       = grant(3);
    fresh.local = old.local;
    check(p.data.send({fresh, 0x3f800000}), "无法注入过期标签");
    sc_core::sc_report_handler::set_actions(sc_core::SC_FATAL, sc_core::SC_THROW);
    try {
      edge();
    } catch (const sc_core::sc_report& e) {
      check(std::string(e.get_msg()).find("失效的轻量") != std::string::npos, "错误诊断不符");
      return;
    }
    throw std::runtime_error("过期轻量标签未被拒绝");
  }
  std::set<std::pair<std::uint64_t, std::size_t>> results;
  std::size_t                                     first = 0, last = 0, accepted = 0;
  for (std::size_t t = 0; t < 400; ++t) {
    for (std::size_t i = 0; i < 16; ++i) {
      auto&         p = ports[i];
      LocalCapacity cap;
      while (p.capacity.receive(cap))
        p.credits += cap.words;
      LocalFrame frame;
      if (p.acks.receive(frame))
        p.ids.at(frame.handle.index) = frame;
      if (t < 16) {
        MmaContext ctx{{16, 8, 64}, t / 8, 0, 0, 0, 0, 8, 8, 15, t / 8 + 1, 0};
        const auto output = ((t % 8) / 2 * 4 + i / 4) * 8 + (t % 2) * 4 + i % 4;
        check(p.frames.send({ctx, output}), "帧准入反压");
      }
      if (t >= 20 && t < 148) {
        const auto  b = t - 20;
        const auto& f = p.ids[(b / 32) * 4 + b % 4];
        MmaWork     w{f.context, f.output * 15 + 7 + (b / 4) % 8};
        w.owner = i;
        w.frame = f.handle;
        check(p.reservations.send(w), "连续注入时预留受阻");
      }
      MmaWork w;
      if (p.reserved.receive(w)) {
        if (!accepted)
          first = t;
        last = t;
        ++accepted;
        check(p.data.send({w, 0x3f800000}), "分层入口未能持续接收 16 个部分和/拍");
      }
    }
    MemoryRequest req;
    while (c.receive(req))
      check(cr.send({req.tag, req.address, 0x3f800000, t}), "C 通道溢出");
    while (d.receive(req)) {
      check(req.value == 0x41100000, "8 个部分和与 C 的结果错误");
      check(dr.send({req.tag, req.address, req.value, t}), "D 通道溢出");
    }
    MmaCommit done;
    while (commits.receive(done)) {
      check(done.work.final && done.value == 0x41100000 &&
                results.emplace(done.work.context.sequence, done.work.index).second,
            "完成结果重复或非法");
    }
    edge();
  }
  const auto s = dut.statistics();
  check(results.size() == 256 && accepted == 2048 && last - first == 127 && !s.hierarchy_pending,
        "未连续满速接收或未排空");
  for (auto& p : ports)
    check(p.credits == 32, "帧信用丢失或重复归还");
  check(s.levels[0].issued == 1024 && s.levels[1].issued == 512 && s.levels[2].issued == 256 &&
            s.levels[3].issued == 256,
        "独立归约算术计数不符");
  std::cout << "2048 partials / 128 cycles, 256 results, peak root=" << s.peak_reductions << '\n';
  if (!stale)
    return;
  auto& p   = ports[0];
  auto  old = p.ids[0];
  check(p.frames.send({old.context, old.output}), "无法重用帧");
  edge();
  LocalFrame fresh;
  check(p.acks.receive(fresh) && fresh.handle.index == old.handle.index &&
            fresh.handle.generation > old.handle.generation,
        "帧代次未递增");
  MmaWork stale_work{old.context, old.output * 15 + 7};
  stale_work.frame = old.handle;
  check(p.reservations.send(stale_work), "预留通道阻塞");
  sc_core::sc_report_handler::set_actions(sc_core::SC_FATAL, sc_core::SC_THROW);
  try {
    edge();
  } catch (const sc_core::sc_report& e) {
    check(std::string(e.get_msg()).find("失效的帧代次") != std::string::npos, "错误诊断不符");
    return;
  }
  throw std::runtime_error("旧帧仍可发送预留");
}
}
int sc_main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    run(mode == "stale", mode == "short" || mode == "write", mode == "write",
        mode == "burst" || mode == "preference", mode == "preference");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
