#pragma once
#include <tcmodel/cmodel/tc_frontend/operand_controller/tc_operand_controller.hpp>
#include "../operand_window.hpp"

namespace tcmodel::resident {
// K16 链的有界操作数前端。A 行固定到分区和本地流水，B 列对经一级广播。
struct WideFeed {
  static constexpr unsigned pairs = TcOperandController::pairs;
  struct Pair {
    std::array<Vector, 2> data{};
    unsigned              id{}, mask{};
  };
  struct Local {
    std::array<MatrixLines, 2> a;
    std::array<Pair, pairs>    b;
    unsigned                   rows{};
  };
  std::array<Local, 4>           local;
  std::array<MemoryResponse, 16> stage;
  const TcWork&                  work;
  const unsigned                 m, height, n;
  const std::size_t              base;
  unsigned                       held{}, words{};
  WideFeed(const TcWork& w, std::size_t addr)
      : work(w), m(w.m), height(m / 4), n(w.n), base(addr) {}
  unsigned stride() const { return (m + n) * 8; }
  std::size_t address(unsigned tag) const {
    if (!work.sw32)
      return base + 4 * tag;
    const auto     d   = work.bases(tag / stride());
    const unsigned row = (tag % stride()) / 8;
    return fp16_sw32_address(make_sw32(row < m ? d.a : d.b), row < m ? row : row - m,
                             2 * (tag % 8));
  }
  void send(detail::MemoryLinks& bus, const TcFetchPlan& plan) {
    if (plan.recycle_a) {
      for (auto& l : local) {
        check(l.rows == height, "A 被提前复写");
        for (auto& half : l.a)
          half.mask.fill(0);
        l.rows = 0;
      }
    }
    if (plan.open_b)
      for (auto& l : local)
        l.b[*plan.open_b % pairs] = Pair{.id = *plan.open_b};
    for (unsigned i = 0; i < plan.count; ++i) {
      const auto [k, row] = plan.lines[i];
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned tag = k * stride() + row * 8 + j;
        check(bus.reads.send({tag, address(tag)}), "SMEM 请求信用错误");
      }
    }
  }
  bool ready(unsigned p, unsigned pair, unsigned a_step) const {
    const auto& l = local[p];
    const auto& b = l.b[pair % pairs];
    return (pair % work.per || (a_step == pair / work.per && l.rows == height)) && b.id == pair &&
           b.mask == 0xffff;
  }
  // 发射只看沿前内容。广播先落槽，再从返回端接收下一拍的数据。
  void receive(detail::MemoryLinks& bus, unsigned a_step) {
    for (unsigned i = 0; i < held; ++i) {
      const auto& r    = stage[i];
      unsigned    pair = static_cast<unsigned>((r.tag % stride() - m * 8) / 16), w = r.tag % 16;
      pair += static_cast<unsigned>(r.tag / stride()) * (n / 2);
      for (auto& l : local) {
        auto& b = l.b[pair % pairs];
        check(b.id == pair && !(b.mask & (1u << w)), "B 返回覆盖");
        b.mask |= 1u << w;
        b.data[w / 8][2 * (w % 8)]     = static_cast<Fp16Bits>(r.value);
        b.data[w / 8][2 * (w % 8) + 1] = static_cast<Fp16Bits>(r.value >> 16);
      }
    }
    held = 0;
    std::array<unsigned, 4> targets{32, 32, 32, 32};
    for (unsigned i = 0; i < 32 && bus.read_results.available(); ++i) {
      const auto&    peek = bus.read_results.peek();
      const unsigned row = static_cast<unsigned>(peek.tag % stride() / 8), p = row / height,
                     x = row % height;
      check((row < m ? peek.tag / stride() == a_step : peek.tag / stride() < work.steps) &&
                peek.address == address(static_cast<unsigned>(peek.tag)),
            "SMEM 返回地址或代次错误");
      if (row < m) {
        if (targets[p] != 32 && targets[p] != x)
          break;
        targets[p] = x;
      } else if (held && peek.tag / 16 != stage[0].tag / 16)
        break;
      MemoryResponse r;
      check(bus.read_results.receive(r), "SMEM 返回丢失");
      ++words;
      if (row < m) {
        auto& l = local[p];
        auto& a = l.a[x / 16];
        a.write(x % 16, r.tag % 8, r.value);
        if (a.ready(x % 16, 1))
          ++l.rows;
      } else {
        check(held < stage.size(), "B 广播级溢出");
        stage[held++] = r;
      }
    }
  }
  void retire() const {
    check(!held && words == work.steps * stride(), "A/B 数据未排空");
    for (auto& l : local)
      check(l.rows == height, "A 行缺失");
  }
};
}
