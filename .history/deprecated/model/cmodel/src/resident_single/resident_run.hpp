#pragma once

#include <algorithm>
#include <bitset>
#include <deque>
#include <tcmodel/cmodel/tensor_memory.hpp>
#include "pipeline_links.hpp"
#include "resident_fp16.hpp"

namespace tcmodel::resident {
// A、B 和末步结果按整个矩阵分配，跨驻留块复用地址，不重新初始化。
struct Image {
  Tile           matrix;
  std::size_t    base;
  TmemAllocation allocation;
  unsigned       steps;
  bool           overwrite;
  TmemLayout layout() const { return {0, 0, matrix.m, matrix.n}; }
};

struct Run {
  static constexpr unsigned depth = 16, fetch_words = 8;
  struct Slot {
    Panel                     panel;
    std::vector<std::uint8_t> valid;
    unsigned                  count{};
    explicit Slot(Tile tile) : panel(tile), valid(tile.m + tile.n) {}
    bool ready(unsigned batch) const {
      const auto& tile = panel.tile;
      // 每行按 8 个字组装。拍初已提交的六个向量足够本批锁步发射。
      for (unsigned i = 0; i < 4; ++i)
        if (valid[tile.row(batch) + i] != 0xff)
          return false;
      for (unsigned i = 0; i < 2; ++i)
        if (valid[tile.m + tile.column(batch) + i] != 0xff)
          return false;
      return true;
    }
  };
  Image                           image;
  Tile                            tile;
  unsigned                        origin_m, origin_n, batches, words;
  Array                           compute;
  Accumulator                     acc;
  std::array<Slot, 2>             slots;
  std::deque<Result>              writes;
  std::vector<std::bitset<lanes>> ack;
  unsigned                        total;
  bool                            overwrite;
  unsigned      now{}, issued{}, completed{}, ab_sent{}, next_c{}, received_c{}, reserved{};
  unsigned      ab_wait{}, c_wait{}, credit_wait{}, acks{}, a_lines{}, b_lines{};
  std::uint64_t committed{};
  // 只用于逐拍断言和数值观测，调度不读取。
  std::array<std::optional<unsigned>, 10> flight{};
  std::optional<Result>                   observed;

  Run(Image storage, Tile t, unsigned row, unsigned col, Fp16Finalization mode)
      : image(storage),
        tile(t),
        origin_m(row),
        origin_n(col),
        batches(t.batches()),
        words(t.words()),
        compute(mode),
        acc(batches),
        slots{Slot(t), Slot(t)},
        ack(batches),
        total(image.steps * batches),
        overwrite(image.overwrite) {
    check(row + t.m <= image.matrix.m && col + t.n <= image.matrix.n, "非法驻留区域");
    next_c = overwrite ? batches : 0;
  }
  unsigned coordinate(unsigned id, unsigned i) const {
    const auto offset = tile.index(id, i);
    return (origin_m + offset / tile.n) * image.matrix.n + origin_n + offset % tile.n;
  }
  std::size_t source(std::size_t tag) const {
    const auto w = tag % words;
    const auto offset =
        w < tile.m * 8 ? origin_m * 8 + w : (image.matrix.m + origin_n - tile.m) * 8 + w;
    return image.base + 4 * (tag / words * image.matrix.words() + offset);
  }
  bool final(unsigned id) const { return id >= total - batches; }
  auto address(unsigned id, unsigned i) const {
    return image.layout().address(image.allocation, coordinate(id, i)).encode();
  }

  void fetch(detail::MemoryLinks& bus) {
    // 按 K 步循环用槽。末批捕获输入后可发下次读，响应不会同拍穿透。
    const auto count = std::min(fetch_words, words - ab_sent % words);
    if (ab_sent < image.steps * words && ab_sent / words < issued / batches + slots.size() &&
        bus.reads.free() >= count) {
      for (unsigned n = 0; n < count; ++n, ++ab_sent) {
        // 只改变读请求的先后顺序。tag 始终指向原面板中的物理向量。
        const auto tag = ab_sent / words * words + (ab_sent % words + tile.m * 8) % words;
        bus.reads.send({tag, source(tag)});
      }
    }
    receive_ab(bus);
  }

  void receive_ab(detail::MemoryLinks& bus) {
    // 按批就绪模式每槽分为四个 A bank 和两个 B bank，每 bank 1R1W。
    // 一拍可以给同一 256 bit 向量写多个字，不允许写两个不同的向量。
    std::array<std::array<std::size_t, 6>, 2> writes_by_bank{};
    MemoryResponse                            r;
    while (bus.read_results.receive(r)) {
      auto&      s = slots[r.tag / words % slots.size()];
      const auto w = r.tag % words, line = w / 8;
      const auto bit     = static_cast<std::uint8_t>(1u << (w % 8));
      const auto ordinal = r.tag / words * words + (w + tile.n * 8) % words;
      check(ordinal < ab_sent && r.address == source(r.tag) && !(s.valid[line] & bit),
            "A/B 返回重复或地址错误");

      const auto bank   = line < tile.m ? line % 4 : 4 + line % 2;
      auto&      target = writes_by_bank[r.tag / words % slots.size()][bank];
      check(!target || target == line + 1, "输入槽 bank 双地址写");
      target             = line + 1;
      auto& v            = s.panel.data[line];
      v[2 * (w % 8)]     = static_cast<Fp16Bits>(r.value);
      v[2 * (w % 8) + 1] = static_cast<Fp16Bits>(r.value >> 16);
      s.valid[line] |= bit;
      ++s.count;
    }
  }

  bool ready(unsigned id) const {
    if (id < batches)
      return overwrite || received_c == batches;
    // 8×8 最早隔八拍重访。实际读取在发射之后，仍由本地行版本核验。
    return batches == 8 || acc.ready(id);
  }
  void service(TmemPort& port) {
    if (next_c < batches && port.reads.free() >= lanes) {
      for (unsigned i = 0; i < lanes; ++i)
        port.reads.send({next_c * lanes + i, address(next_c, i), 0, image.allocation});
      ++next_c;
    }
    if (!writes.empty() && port.writes.free() >= lanes) {
      const auto& x = writes.front();
      for (unsigned i = 0; i < lanes; ++i)
        port.writes.send({x.batch * lanes + i, address(x.batch, i), x.d[i], image.allocation});
      writes.pop_front();
      check(reserved > 0, "写回信用下溢");
      --reserved;
    }
    // 单客户端、对齐 4×2、XOR(2) 下每组命中八个不同 bank。按标签复原组内次序。
    if (port.read_results.available() >= lanes) {
      const auto         id = static_cast<unsigned>(port.read_results.peek().tag / lanes);
      Line               data{};
      std::bitset<lanes> received;
      for (unsigned n = 0; n < lanes; ++n) {
        MemoryResponse r;
        port.read_results.receive(r);
        const auto i = static_cast<unsigned>(r.tag % lanes);
        check(id < next_c && r.tag / lanes == id && !received[i] && r.address == address(id, i),
              "C 响应跨组或重复");
        received.set(i);
        data[i] = r.value;
      }
      acc.write(id, data);
      ++received_c;
    }
    MemoryResponse r;
    while (port.write_results.receive(r)) {
      const auto id = r.tag / lanes, row = id % batches, i = r.tag % lanes;
      check(id < total && id >= total - batches && !ack[row][i], "失效写确认");
      committed = std::max(committed, r.cycle);
      ++acks;
      ack[row].set(i);
    }
  }

  void tick(detail::MemoryLinks& bus, TmemPort& port) {
    acc.begin_cycle();
    const auto   id    = issued;
    const auto   step  = id / batches;
    auto&        slot  = slots[step % slots.size()];
    const Panel* input = nullptr;
    if (id < total) {
      if (!slot.ready(id))
        ++ab_wait;
      else if (!ready(id))
        ++c_wait;
      else if (final(id) && reserved == depth)
        ++credit_wait;
      else {
        input = &slot.panel;
        if (tile.column(id) == 0)
          a_lines += 4;
        b_lines += 2;
        if (final(id))
          ++reserved;
        ++issued;
      }
    }
    // 新接收的响应和刚归还的输出信用从下一拍可见。
    observed       = compute.tick(input, id, overwrite, acc);
    auto& expected = flight[now % compute.latency()];
    check(bool(observed) == bool(expected) && (!observed || observed->batch == *expected),
          "发射至结果延迟与流水深度不符");
    expected.reset();
    if (input)
      expected = id;
    service(port);
    if (observed) {
      const auto& x = *observed;
      check(x.batch == completed++, "结果乱序");
      if (final(x.batch)) {
        check(writes.size() < depth, "出口溢出");
        writes.push_back(x);
      } else
        acc.write(x.batch + batches, x.d);
    }
    if (input && issued % batches == 0) {
      check(slot.count == words, "面板过早释放");
      std::fill(slot.valid.begin(), slot.valid.end(), 0);
      slot.count = 0;
    }
    fetch(bus);
    ++now;
  }
  bool done() const { return acks == batches * lanes; }
};

}
