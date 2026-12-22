#pragma once
#include <bitset>
#include <deque>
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

// 预约元数据和 C 数据分别循环。数据归属只在实际回收时改变。
struct CWindow {
  struct Ticket {
    std::uint64_t sent{}, due{};
  };
  struct Row {
    Line               data{};
    std::bitset<lanes> mask;
    unsigned           batch{};
    std::uint64_t      ready{};
  };
  unsigned            batches, sent{}, used{}, occupied{};
  std::vector<Ticket> tickets;
  std::vector<Row>    rows;
  std::uint64_t       now{};
  unsigned            peak_credits{}, peak_rows{}, min_slack{UINT32_MAX};
  CWindow(unsigned count, unsigned depth, unsigned data_rows)
      : batches(count), tickets(depth), rows(data_rows) {}
  Ticket& ticket(unsigned b) { return tickets[b % tickets.size()]; }
  Row& row(unsigned b) { return rows[b % rows.size()]; }
  bool ready(unsigned b) { return row(b).batch == b && row(b).mask.all(); }
  void book() {
    ticket(sent++) = {now, 0};
    peak_credits   = std::max(peak_credits, sent - used);
  }
  void put(unsigned b, unsigned j, Fp32Bits value, unsigned return_age = 5) {
    check(b >= used && b < sent, "C 失效标签");

    check(now == ticket(b).sent + return_age, "TMEM 预约失效");
    auto& r = row(b);
    if (r.mask.none()) {
      r.batch   = b;
      peak_rows = std::max(peak_rows, ++occupied);
    }
    check(r.batch == b && !r.mask[j], "C 数据行覆盖或重复返回");
    r.mask.set(j);
    r.data[j] = value;
    if (r.mask.all())
      r.ready = now + 1;
  }
  Line read(unsigned b) {
    auto& r = row(b);
    check(b == used && ready(b) && ticket(b).due == now && r.ready <= now, "C 在根值读点未就绪");
    min_slack = std::min(min_slack, static_cast<unsigned>(now - r.ready));
    ++used;
    --occupied;
    r.mask.reset();
    return r.data;
  }
};

}
