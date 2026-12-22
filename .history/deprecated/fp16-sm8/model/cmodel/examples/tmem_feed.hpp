#pragma once
#include "../src/partition_feed.hpp"
#include "../src/resident_pack.hpp"

namespace tcmodel::resident {
enum class APrefetch { off, gap, packed, guarded };
// K16 链的有界操作数前端。A 行固定到分区和本地流水，B 列对经一级广播。
// pairs=0 是原始理想供数，直接读宿主矩阵。其余配置只消费 BankedMemory 返回值。
struct WideFeed {
  // 连续链把 B 序号扩展到全部 K16。step 跟随最慢消费者，retired 跟随四区 D 确认。
  bool     chain{}, prefetch_b{};
  unsigned retired{}, second_request{}, second_ready{};
  struct Pair {
    std::array<Vector, 2> data{};
    unsigned              id{}, mask{};
  };
  struct Local {
    std::array<MatrixLines, 2> a;
    std::vector<Pair>          b;
    unsigned                   rows{}, consumed{};
  };
  std::array<Local, 4>           local;
  std::array<MemoryResponse, 16> stage;
  const unsigned                 n, pairs, steps;
  const std::size_t              base;
  const APrefetch                policy;
  unsigned step{}, a_step{}, sent_b{}, held{}, words{}, blocked{}, beats{}, high{}, a_ready{},
      b_ready{};
  unsigned early_lines{}, early_words{}, packed_beats{}, first_early{}, first_release{};
  unsigned sent_a[2]{}, guard_at{};

  WideFeed(unsigned columns, unsigned count, unsigned slots, std::size_t addr, APrefetch look)
      : n(columns), pairs(slots), steps(count), base(addr), policy(look) {
    for (auto& l : local)
      l.b.resize(pairs);
  }
  unsigned stride() const { return (128 + n) * 8; }
  unsigned a_lines() const { return 2 * (sent_a[0] + sent_a[1]); }
  void recycle(unsigned k) {
    check(k == a_step + 1 && a_lines() == 128, "A 代次跳变");
    for (auto& l : local) {
      check(l.rows == 32 && l.consumed, "A 被提前复写");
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
    check(i < 32, "A 请求越界");
    for (unsigned p = 0; p < 4; ++p) {
      const unsigned x = (i + p) % 32;
      if (x % 4 / 2 == half)
        line(bus, a_step, 32 * p + x);
    }
    if (a_step > step)
      early_lines += 2;
  }
  void send_a(detail::MemoryLinks& bus) {
    if (sent_a[0] == sent_a[1]) {
      // 整拍按原有分区顺序发请求，避免半拍分组改变 SMEM 多客户端接入顺序。
      const auto i = sent_a[0];
      check(i < 32, "A 整拍越界");
      for (unsigned p = 0; p < 4; ++p)
        line(bus, a_step, 32 * p + (i + p) % 32);
      ++sent_a[0];
      ++sent_a[1];
      if (a_step > step)
        early_lines += 4;
    } else
      half_a(bus, sent_a[0] > sent_a[1]);
    ++beats;
  }
  void send(detail::MemoryLinks& bus, unsigned now) {
    if (!pairs)
      return;
    const auto free = bus.reads.free();
    // 沿前入口还压着超过一个完整请求拍时，本作业改为仅在本步 B 全发出后预取。
    // 仅利用本客户端通道占用，不读取压力源状态。
    if (policy == APrefetch::guarded && !guard_at && bus.reads.capacity() - free > 32)
      guard_at = now;
    unsigned oldest = sent_b;
    for (auto& l : local)
      oldest = std::min(oldest, l.consumed);
    const unsigned count = n / 2;
    if (chain && oldest == count * steps)
      return;
    if (chain && oldest >= (step + 1) * count && (prefetch_b || retired > step)) {
      ++step;
      if (a_step < step)
        recycle(step);
    }
    if (a_step == step && a_lines() < 128) {
      if (free >= 32)
        send_a(bus);
      return;
    }
    const unsigned target = chain ? sent_b / count : step;
    const bool     b_wait = chain ? target == step : sent_b < count;
    const bool     next_b =
        chain && target == step + 1 && target < steps && a_step == target && a_lines() == 128;
    const bool allow_b = !chain || prefetch_b || target <= retired;
    const bool b       = (b_wait || next_b) && allow_b && sent_b - oldest < pairs;
    // 只有上个沿四区都采样完第一对 B（含半宽的后四路）才可回收 A。
    if (oldest && !step && !first_release)
      first_release = now;
    if (free < 16)
      return;
    if ((b_wait || next_b) && allow_b && !b)
      ++blocked;
    const bool early = oldest > (chain ? step * count : 0) && step + 1 < steps && free >= 32 &&
                       policy != APrefetch::off &&
                       (policy == APrefetch::guarded ? (!guard_at || !b_wait)
                                                     : (!b || policy == APrefetch::packed));
    if (early && a_step == step) {
      recycle(step + 1);
      if (!first_early)
        first_early = now;
    }
    if (!b) {
      if (early && a_lines() < 128)
        send_a(bus);
      return;
    }
    for (auto& l : local)
      l.b[sent_b % pairs] = Pair{.id = sent_b};
    if (chain && sent_b == count)
      second_request = now;
    const auto pos = sent_b % count;
    line(bus, target, 128 + 2 * pos);
    line(bus, target, 129 + 2 * pos);
    const unsigned other = 1 - pos % 2;
    if (early && sent_a[other] < 32) {
      half_a(bus, other);
      ++packed_beats;
    }
    ++sent_b;
    high = std::max(high, sent_b - oldest);
    ++beats;
  }
  bool ready(unsigned p, unsigned pair) const {
    if (!pairs)
      return true;
    const auto&    l          = local[p];
    const auto&    b          = l.b[pair % pairs];
    const bool     head       = chain ? pair % (n / 2) == 0 : !l.consumed;
    const unsigned generation = chain ? pair / (n / 2) : step;
    return pair < sent_b && (!head || (a_step == generation && l.rows == 32)) && b.id == pair &&
           b.mask == 0xffff;
  }
  void consume(unsigned p, unsigned pair) {
    if (!pairs)
      return;
    auto& l = local[p];
    check(ready(p, pair) && l.consumed == pair, "B 释放乱序");
    ++l.consumed;
  }
  // 发射只看沿前内容。广播先落槽，再从返回端接收下一拍的数据。
  void receive(detail::MemoryLinks& bus, unsigned now) {
    if (!pairs)
      return;
    for (unsigned i = 0; i < held; ++i) {
      const auto& r    = stage[i];
      unsigned    pair = (r.tag % stride() - 1024) / 16, w = r.tag % 16;
      if (chain)
        pair += r.tag / stride() * (n / 2);
      else
        check(r.tag / stride() == step, "B 广播跨步");
      for (auto& l : local) {
        auto& b = l.b[pair % pairs];
        check(b.id == pair && !(b.mask & (1u << w)), "B 返回覆盖");
        b.mask |= 1u << w;
        b.data[w / 8][2 * (w % 8)]     = static_cast<Fp16Bits>(r.value);
        b.data[w / 8][2 * (w % 8) + 1] = static_cast<Fp16Bits>(r.value >> 16);
        if (chain && pair == n / 2 && b.mask == 0xffff)
          second_ready = now;
        if (!step && !pair && b.mask == 0xffff)
          b_ready = now;
      }
    }
    held = 0;
    std::array<unsigned, 4> targets{32, 32, 32, 32};
    for (unsigned i = 0; i < 32 && bus.read_results.available(); ++i) {
      const auto&    peek = bus.read_results.peek();
      const unsigned row = peek.tag % stride() / 8, p = row / 32, x = row % 32;
      check((row < 128 ? peek.tag / stride() == a_step
                       : (chain ? peek.tag / stride() < steps : peek.tag / stride() == step)) &&
                peek.address == base + 4 * peek.tag,
            "SMEM 返回地址或代次错误");
      if (row < 128) {
        if (targets[p] != 32 && targets[p] != x)
          break;
        targets[p] = x;
      } else if (held && peek.tag / 16 != stage[0].tag / 16)
        break;
      MemoryResponse r;
      check(bus.read_results.receive(r), "SMEM 返回丢失");
      ++words;
      if (row < 128) {
        auto& l = local[p];
        auto& a = l.a[x / 16];
        a.write(x % 16, r.tag % 8, r.value);
        if (a_step > step)
          ++early_words;
        if (a.ready(x % 16, 1)) {
          ++l.rows;
          if (!a_step && l.rows == 32)
            a_ready = now;
        }
      } else {
        check(held < stage.size(), "B 广播级溢出");
        stage[held++] = r;
      }
    }
  }
  // 步间只换归属，保留原地预取的行、部分掩码和在途事务。
  void retire() {
    if (chain) {
      check(!held && sent_b == steps * (n / 2) && high <= pairs && a_step + 1 == steps &&
                words == steps * stride() && retired == steps,
            "跨步 A/B 排空错误");
      for (auto& l : local)
        check(l.consumed == sent_b && l.rows == 32, "跨步 A/B 消费错误");
      return;
    }
    if (!pairs) {
      ++step;
      return;
    }
    check(!held && sent_b == n / 2 && high <= pairs, "B 返回未排空");
    for (auto& l : local)
      check(l.consumed == n / 2, "B 未消费");
    if (step + 1 == steps) {
      check(a_step == step && words == steps * stride(), "SMEM 未收齐");
      for (auto& l : local)
        check(l.rows == 32, "A 未收齐");
    } else if (a_step == step)
      recycle(step + 1);
    for (auto& l : local)
      l.consumed = 0;
    sent_b = 0;
    ++step;
  }
};
}
