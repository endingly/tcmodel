#pragma once
#include <tcmodel/cmodel/fp16_partition.hpp>
#include "pipeline_links.hpp"
#include "resident_fp16.hpp"

namespace tcmodel::resident {
struct MatrixLines {
  std::array<Vector, 16>       data{};
  std::array<std::uint8_t, 16> mask{};
  void write(unsigned row, unsigned word, std::uint32_t value) {
    auto bit = static_cast<std::uint8_t>(1u << word);
    check(!(mask[row] & bit), "向量字重复返回");
    data[row][2 * word]     = static_cast<Fp16Bits>(value);
    data[row][2 * word + 1] = static_cast<Fp16Bits>(value >> 16);
    mask[row] |= bit;
  }
  bool ready(unsigned first, unsigned count) const {
    return std::all_of(mask.begin() + first, mask.begin() + first + count,
                       [](auto x) { return x == 0xff; });
  }
};

// 面板编号贯穿相邻的 16 行区域。A 和有效 B 同时取得空槽，最后一个消费者释放。
struct PartitionFeed {
  struct Slot {
    MatrixLines                  a;
    std::unique_ptr<MatrixLines> copy;
    std::array<MatrixLines, 2>   b;
    unsigned                     panel{}, consumers{};
  };
  std::array<Slot, 2> slots;
  unsigned            m, n, steps;
  std::size_t         base;
  unsigned            filling{}, beat{}, row_offset{}, column_offset{}, matrix_m{}, matrix_n{};
  PartitionFeed(Shape shape, std::size_t address, bool copy)
      : m(static_cast<unsigned>(shape.m)),
        n(static_cast<unsigned>(shape.n)),
        steps(static_cast<unsigned>(shape.k / 16)),
        base(address),
        matrix_m(m),
        matrix_n(n) {
    if (copy)
      for (auto& s : slots)
        s.copy = std::make_unique<MatrixLines>();
  }
  // 每步的存储顺序为 A 行、B 列。每个槽按 A[16]、B0[16]、B1[16] 编号。
  std::size_t address(unsigned panel, unsigned line, unsigned word) const {
    const auto offset =
        line < 16 ? row_offset + panel / steps * 16 + line : matrix_m + column_offset + line - 16;
    return base + 32 * ((panel % steps) * (matrix_m + matrix_n) + offset) + 4 * word;
  }
  void send(detail::MemoryLinks& bus, unsigned block, bool ahead, PartitionStats& stats) {
    if (filling == (m + 15) / 16 * steps || (!ahead && filling / steps != block))
      return;
    auto& s = slots[filling % 2];
    if (!beat && s.consumers)
      return;
    const auto b_count = std::min(n, 16u);
    const bool second  = n > 16 && beat < n - 16;
    if (bus.reads.free() < (second ? 16u : 8u))
      return;
    if (!beat) {
      s.panel     = filling;
      s.consumers = n > 16 ? 3u : 1u;
      s.a.mask.fill(0);
      if (s.copy)
        s.copy->mask.fill(0);
      for (auto& b : s.b)
        b.mask.fill(0);
    }
    auto fetch = [&](unsigned line) {
      for (unsigned i = 0; i < 8; ++i) {
        const auto tag = (filling * 48 + line) * 8 + i;
        check(bus.reads.send({tag, address(filling, line, i)}), "SMEM 入口信用失效");
      }
      stats.ab_words += 8;
      if (filling / steps > block)
        stats.prefetch_ab_words += 8;
    };
    if (beat < b_count) {
      fetch(16 + beat);
      // B1 在四条向量内轮转一位，避开 B0 的八个 bank。
      if (second)
        fetch(32 + (beat / 4) * 4 + (beat + 1) % 4);
    } else
      fetch(beat - b_count);
    if (++beat == b_count + std::min(m, 16u)) {
      ++filling;
      beat = 0;
    }
  }
  void receive(detail::MemoryLinks& bus) {
    std::array<std::array<unsigned, 8>, 2> written{};
    for (unsigned i = 0; i < 16 && bus.read_results.available(); ++i) {
      const auto r     = bus.read_results.peek();
      const auto panel = static_cast<unsigned>(r.tag / (48 * 8));
      const auto line  = static_cast<unsigned>(r.tag / 8 % 48),
                 word  = static_cast<unsigned>(r.tag % 8);
      auto& s          = slots[panel % 2];
      check(s.consumers && s.panel == panel && r.address == address(panel, line, word),
            "失效的输入响应");
      auto& bank = written[panel % 2][line < 16 ? line % 4 : 4 + 2 * (line / 16 - 1) + line % 2];
      if (bank && bank != line + 1)
        break;
      bank = line + 1;
      MemoryResponse consumed;
      bus.read_results.receive(consumed);
      if (line < 16) {
        s.a.write(line, word, r.value);
        if (s.copy)
          s.copy->write(line, word, r.value);
      } else
        s.b[line / 16 - 1].write(line % 16, word, r.value);
    }
  }
};
}
