#pragma once

#include <algorithm>
#include <bitset>
#include <deque>
#include <tcmodel/cmodel/tensor_memory.hpp>
#include "pipeline_links.hpp"
#include "resident_fp16.hpp"

namespace tcmodel::resident {
constexpr unsigned capacity = 256 * 1024;

enum class Path { tmem, overlap, local };

// A、B 和末步结果按整个矩阵分配，跨驻留块复用地址，不重新初始化。
struct Image {
  Tile           matrix;
  std::size_t    base;
  TmemAllocation allocation;
  unsigned       steps;
  bool           overwrite;
  TmemLayout layout() const { return {0, 0, matrix.m, matrix.n}; }
};

enum class Feed { whole, batch, b_first };
// 保持存储时序一致，允许独立实验用 RTL 从 S3 接管最终化。
template <class Datapath>
struct ComputeRun {
  struct Slot {
    Panel                     panel;
    std::vector<std::uint8_t> valid;
    unsigned                  count{};
    explicit Slot(Tile tile, bool separate_a) : panel(tile, separate_a), valid(tile.m + tile.n) {}
    bool ready(unsigned batch, Feed feed) const {
      const auto& tile = panel.tile;
      if (feed == Feed::whole)
        return count == tile.words();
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
  Image             image;
  Tile              tile;
  unsigned          origin_m, origin_n, batches, words;
  Feed              feed;
  Datapath          compute;
  Accumulator       acc;
  std::vector<Slot> slots;
  // 实验路径在两个 B 槽之间共享 A 行。发读时占用，四行被 S0 捕获后下拍释放。
  std::vector<Vector> a_ring;
  unsigned            released_a{}, ring_wait{}, peak_a{};
  std::deque<Result>  writes;
  // 标签只供当前作业使用，同一行的下一版本必须等旧版本确认。
  std::vector<unsigned>           confirmed;
  std::vector<std::bitset<lanes>> ack;
  unsigned                        total, depth, fetch_words;
  Path                            path;
  bool                            overwrite, pressure;
  unsigned now{}, issued{}, completed{}, first{}, last{}, ab_sent{}, next_c{}, received_c{},
      reserved{}, peak{};
  unsigned      ab_wait{}, c_wait{}, credit_wait{}, acks{}, last_write{}, a_lines{}, b_lines{};
  std::uint64_t committed{};
  // 只用于逐拍断言和数值观测，调度不读取。
  std::array<std::optional<unsigned>, 10> flight{};
  std::optional<Result>                   observed;

  template <class Config = unsigned>
  ComputeRun(Image storage, Tile t, unsigned row, unsigned col, Path mode, unsigned fifo,
             bool pause, unsigned width, unsigned buffers, Feed policy, Config datapath = 8u,
             unsigned a_rows = 0)
      : image(storage),
        tile(t),
        origin_m(row),
        origin_n(col),
        batches(t.batches()),
        words(t.words()),
        feed(policy),
        compute(datapath),
        acc(batches),
        slots(buffers, Slot(t, a_rows != 0)),
        a_ring(a_rows),
        confirmed(batches),
        ack(batches),
        total(image.steps * batches),
        depth(fifo),
        fetch_words(width),
        path(mode),
        overwrite(image.overwrite),
        pressure(pause) {
    check(row + t.m <= image.matrix.m && col + t.n <= image.matrix.n, "非法驻留区域");
    check(!a_rows || (a_rows % 4 == 0 && a_rows <= 2 * t.m && policy == Feed::b_first &&
                      width == 8 && buffers == 2 && mode == Path::local),
          "A 行环要求双 B 槽及每拍一行");
    check(mode == Path::local || compute.latency() == 10, "变延迟实验只支持本地反馈");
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
  bool external(unsigned id) const { return path != Path::local || final(id); }
  auto address(unsigned id, unsigned i) const {
    return image.layout().address(image.allocation, coordinate(id, i)).encode();
  }

  void fetch(detail::MemoryLinks& bus) {
    // 按 K 步循环用槽。末批捕获输入后可发下次读，响应不会同拍穿透。
    const auto count = std::min(fetch_words, words - ab_sent % words);
    if (ab_sent < image.steps * words && ab_sent / words < issued / batches + slots.size() &&
        bus.reads.free() >= count) {
      if (!a_ring.empty() && ab_sent % words >= tile.n * 8) {
        const auto row = ab_sent / words * tile.m + ab_sent % words / 8 - tile.n;
        check(row >= released_a, "提前释放 A 行");
        if (row - released_a >= a_ring.size()) {
          ++ring_wait;
          receive_ab(bus);
          return;
        }
        peak_a = std::max(peak_a, row - released_a + 1);
      }
      for (unsigned n = 0; n < count; ++n, ++ab_sent) {
        // 只改变读请求的先后顺序。tag 始终指向原面板中的物理向量。
        unsigned tag = ab_sent;
        if (feed == Feed::b_first)
          tag = ab_sent / words * words + (ab_sent % words + tile.m * 8) % words;
        bus.reads.send({tag, source(tag)});
      }
    }
    receive_ab(bus);
  }

  void receive_ab(detail::MemoryLinks& bus) {
    // 按批就绪模式每槽分为四个 A bank 和两个 B bank，每 bank 1R1W。
    // 一拍可以给同一 256 bit 向量写多个字，不允许写两个不同的向量。
    std::array<std::array<std::size_t, 6>, 3> writes_by_bank{};
    MemoryResponse                            r;
    while (bus.read_results.receive(r)) {
      auto&      s = slots[r.tag / words % slots.size()];
      const auto w = r.tag % words, line = w / 8;
      const auto bit = static_cast<std::uint8_t>(1u << (w % 8));
      const auto ordinal =
          feed == Feed::b_first ? r.tag / words * words + (w + tile.n * 8) % words : r.tag;
      check(ordinal < ab_sent && r.address == source(r.tag) && !(s.valid[line] & bit),
            "A/B 返回重复或地址错误");
      if (feed != Feed::whole) {
        const auto bank   = line < tile.m ? line % 4 : 4 + line % 2;
        auto&      target = writes_by_bank[r.tag / words % slots.size()][bank];
        check(!target || target == line + 1, "输入槽 bank 双地址写");
        target = line + 1;
      }
      const auto row = r.tag / words * tile.m + line;
      if (!a_ring.empty() && line < tile.m)
        check(row >= released_a && row - released_a < a_ring.size(), "A 返回代次错误");
      auto& v            = a_ring.empty()  ? s.panel.data[line]
                           : line < tile.m ? a_ring[row % a_ring.size()]
                                           : s.panel.data[line - tile.m];
      v[2 * (w % 8)]     = static_cast<Fp16Bits>(r.value);
      v[2 * (w % 8) + 1] = static_cast<Fp16Bits>(r.value >> 16);
      s.valid[line] |= bit;
      ++s.count;
    }
  }

  bool can_request_c(TmemPort& port) const {
    return next_c < (path == Path::local ? batches : total) &&
           confirmed[next_c % batches] == next_c / batches && port.reads.free() >= lanes;
  }
  bool ready(unsigned id, TmemPort& port) const {
    if (id < batches)
      return overwrite || received_c >= batches;
    // 8×8 至少隔 8 拍重访，前驱提交可与下次发射同拍，早于实际读。
    // 严格顺序、无内部停顿，读时仍检查确切版本和端口。
    if (path == Path::local && batches == 8)
      return true;
    if (acc.ready(id))
      return true;
    // 仅限本实验无竞争的固定延迟端口。此拍保证发读时，响应必须赶上 t+7。
    // Accumulator::read 仍检查实际到达版本，超时直接报错，禁止读旧值。
    return path == Path::overlap && (id < next_c || (id == next_c && can_request_c(port)));
  }
  void service(TmemPort& port) {
    if (can_request_c(port)) {
      for (unsigned i = 0; i < lanes; ++i)
        port.reads.send({next_c * lanes + i, address(next_c, i), 0, image.allocation});
      ++next_c;
    }
    if (!writes.empty() && port.writes.free() >= lanes && (!pressure || now % 41 >= 24)) {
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
      check(id < total &&
                (path == Path::local ? id / batches == total / batches - 1 && confirmed[row] == 0
                                     : id / batches == confirmed[row]) &&
                !ack[row][i],
            "失效写确认");
      committed = std::max(committed, r.cycle);
      ++acks;
      ack[row].set(i);
      if (ack[row].all()) {
        ++confirmed[row];
        ack[row].reset();
      }
    }
  }

  void tick(detail::MemoryLinks& bus, TmemPort& port) {
    acc.begin_cycle();
    const auto   id    = issued;
    const auto   step  = id / batches;
    auto&        slot  = slots[step % slots.size()];
    const Panel* input = nullptr;
    if (id < total) {
      if (!slot.ready(id, feed))
        ++ab_wait;
      else if (!ready(id, port))
        ++c_wait;
      else if (external(id) && reserved == depth)
        ++credit_wait;
      else {
        input = &slot.panel;
        if (feed != Feed::b_first || tile.column(id) == 0)
          a_lines += 4;
        b_lines += 2;
        if (!issued)
          first = now;
        last = now;
        if (external(id))
          peak = std::max(peak, ++reserved);
        ++issued;
      }
    }
    // 新接收的响应和刚归还的输出信用从下一拍可见。
    const Vector* a = nullptr;
    if (input && (feed != Feed::b_first || tile.column(id) == 0)) {
      if (!a_ring.empty())
        check(released_a == step * tile.m + tile.row(id), "A 行顺序错误");
      a = a_ring.empty() ? input->data.data() + tile.row(id)
                         : a_ring.data() + released_a % a_ring.size();
    }
    observed       = compute.tick(input, id, overwrite, acc, feed == Feed::b_first, a);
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
      if (external(x.batch)) {
        check(writes.size() < depth, "出口溢出");
        writes.push_back(x);
      } else
        acc.write(x.batch + batches, x.d);
      last_write = now;
    }
    if (input && issued % batches == 0) {
      check(slot.count == words, "面板过早释放");
      std::fill(slot.valid.begin(), slot.valid.end(), 0);
      slot.count = 0;
    }
    fetch(bus);
    if (a && !a_ring.empty())
      released_a += 4;
    ++now;
  }
  bool done() const { return acks == (path == Path::local ? batches : total) * lanes; }
};
using Run = ComputeRun<Array>;
}
