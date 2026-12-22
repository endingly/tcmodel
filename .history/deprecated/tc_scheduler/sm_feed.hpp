#pragma once
#include "operand_window.hpp"

namespace tcmodel::resident {
// K16 链的有界操作数前端。A 行固定到分区和本地流水，B 列对经一级广播。
struct WideFeed {
  static constexpr unsigned pairs = 12;
  struct Pair {
    std::array<Vector, 2> data{};
    unsigned              id{}, mask{};
  };
  struct Local {
    std::array<MatrixLines, 2> a;
    std::array<Pair, pairs>    b;
    unsigned                   rows{}, consumed{};
  };
  std::array<Local, 4>           local;
  std::array<MemoryResponse, 16> stage;
  const unsigned                 m, height, n, steps;
  const std::size_t              base;
  unsigned                       step{}, a_step{}, sent_b{}, held{}, words{}, blocked{}, high{};
  unsigned                       sent_a[2]{};
  bool                           guarded{};
  WideFeed(Shape shape, std::size_t addr)
      : m(static_cast<unsigned>(shape.m)),
        height(m / 4),
        n(static_cast<unsigned>(shape.n)),
        steps(static_cast<unsigned>(shape.k / 16)),
        base(addr) {}
  unsigned stride() const { return (m + n) * 8; }
  unsigned a_lines() const { return 2 * (sent_a[0] + sent_a[1]); }
  void recycle(unsigned k) {
    check(k == a_step + 1 && a_lines() == m, "A 代次跳变");
    for (auto& l : local) {
      check(l.rows == height && l.consumed, "A 被提前复写");
      for (auto& half : l.a)
        half.mask.fill(0);
      l.rows = 0;
    }
    sent_a[0] = sent_a[1] = 0;
    a_step                = k;
  }
  void line(detail::MemoryLinks& bus, unsigned k, unsigned row) {
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned tag = k * stride() + row * 8 + j;
      check(bus.reads.send({tag, base + 4 * tag}), "SMEM 请求信用错误");
    }
  }
  // 两组各 16 个 bank。序号相同的两组一起发送恰好每区一行。
  void half_a(detail::MemoryLinks& bus, unsigned half) {
    const unsigned i = sent_a[half]++;
    check(i < height, "A 请求越界");
    for (unsigned p = 0; p < 4; ++p) {
      const unsigned x = (i + p) % height;
      if (x % 4 / 2 == half)
        line(bus, a_step, height * p + x);
    }
  }
  void send_a(detail::MemoryLinks& bus) {
    if (sent_a[0] == sent_a[1]) {
      // 整拍按原有分区顺序发请求，避免半拍分组改变 SMEM 多客户端接入顺序。
      const auto i = sent_a[0];
      check(i < height, "A 整拍越界");
      for (unsigned p = 0; p < 4; ++p)
        line(bus, a_step, height * p + (i + p) % height);
      ++sent_a[0];
      ++sent_a[1];
    } else
      half_a(bus, sent_a[0] > sent_a[1]);
  }
  void send(detail::MemoryLinks& bus) {
    const auto free = bus.reads.free();
    // 沿前入口还压着超过一个完整请求拍时，本作业改为仅在本步 B 全发出后预取。
    // 仅利用本客户端通道占用，不读取压力源状态。
    guarded |= bus.reads.capacity() - free > 32;
    unsigned oldest = sent_b;
    for (auto& l : local)
      oldest = std::min(oldest, l.consumed);
    const unsigned count = n / 2;
    if (oldest == count * steps)
      return;
    if (oldest >= (step + 1) * count) {
      ++step;
      if (a_step < step)
        recycle(step);
    }
    if (a_step == step && a_lines() < m) {
      if (free >= 32)
        send_a(bus);
      return;
    }
    const unsigned target = sent_b / count;
    const bool     b_wait = target == step;
    const bool next_b = target == step + 1 && target < steps && a_step == target && a_lines() == m;
    const bool b      = (b_wait || next_b) && sent_b - oldest < pairs;
    if (free < 16)
      return;
    if ((b_wait || next_b) && !b)
      ++blocked;
    // 只有上个沿四区都已采样首对 B，才能复用 A 行。
    const bool early =
        oldest > step * count && step + 1 < steps && free >= 32 && (!guarded || !b_wait);
    if (early && a_step == step)
      recycle(step + 1);
    if (!b) {
      if (early && a_lines() < m)
        send_a(bus);
      return;
    }
    for (auto& l : local)
      l.b[sent_b % pairs] = Pair{.id = sent_b};
    const auto pos = sent_b % count;
    line(bus, target, m + 2 * pos);
    line(bus, target, m + 1 + 2 * pos);
    const unsigned other = 1 - pos % 2;
    if (early && sent_a[other] < height) {
      half_a(bus, other);
    }
    ++sent_b;
    high = std::max(high, sent_b - oldest);
  }
  bool ready(unsigned p, unsigned pair) const {
    const auto&    l          = local[p];
    const auto&    b          = l.b[pair % pairs];
    const bool     head       = pair % (n / 2) == 0;
    const unsigned generation = pair / (n / 2);
    return pair < sent_b && (!head || (a_step == generation && l.rows == height)) && b.id == pair &&
           b.mask == 0xffff;
  }
  void consume(unsigned p, unsigned pair) {
    auto& l = local[p];
    check(ready(p, pair) && l.consumed == pair, "B 释放乱序");
    ++l.consumed;
  }
  // 发射只看沿前内容。广播先落槽，再从返回端接收下一拍的数据。
  void receive(detail::MemoryLinks& bus) {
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
      check((row < m ? peek.tag / stride() == a_step : peek.tag / stride() < steps) &&
                peek.address == base + 4 * peek.tag,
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
    check(!held && sent_b == steps * (n / 2) && high <= pairs && a_step + 1 == steps &&
              words == steps * stride(),
          "跨步 A/B 排空错误");
    for (auto& l : local)
      check(l.consumed == sent_b && l.rows == height, "跨步 A/B 消费错误");
  }
};
}
