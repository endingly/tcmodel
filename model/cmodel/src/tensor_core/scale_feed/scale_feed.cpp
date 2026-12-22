#include "scale_feed.hpp"
#include <algorithm>
#include <bit>
#include <stdexcept>

namespace tcmodel::resident {
namespace {
using Side = TcScaleLayout::Operand;
void require(bool ok, const char* why) {
  if (!ok)
    throw std::logic_error(why);
}
// 高位区分 SF 与原 C，包号/步号/授权代次在 7 格票据中核对。
std::uint64_t tag(std::uint64_t t, unsigned offset) {
  return (1ull << 63) | (t << 6) | offset;
}
}

ScaleBinding::ScaleBinding(const TensorMemory& tm, const TcInstruction& raw, unsigned s,
                           TmemAllocation left, TmemAllocation right, TmemAllocation dst)
    : layout(raw), a(left), b(right), step(s) {
  const auto& i = TcInstructionDescriptor::decode(raw.kind, raw.idesc);
  shape = {raw.kind, i.a_type, i.b_type, layout.type(), layout.groups(), layout.n(), raw.d, dst};
  load  = raw.enable_input_d;
  const auto ac = layout.address(0, Side::a, 0).column, bc = layout.address(0, Side::b, 0).column;
  if (ac < bc + layout.columns(Side::b) && bc < ac + layout.columns(Side::a))
    throw std::invalid_argument("A 与 B 尺度子区重叠");
  const auto column = TmemAddress::decode(raw.d).column;
  auto       covers = [&](TmemAllocation h, std::size_t base, unsigned count) {
    return tm.valid(h) && h.owner == dst.owner && h.lanes == TmemLanes::full && base >= h.base &&
           base + count <= h.base + h.columns;
  };
  if (!covers(dst, column, layout.n()))
    throw std::invalid_argument("D 授权错误");
  for (auto x : {Side::a, Side::b}) {
    const auto base = layout.address(0, x, 0).column;
    const auto n    = layout.columns(x);
    if (!covers(x == Side::a ? a : b, base, n) || (base < column + layout.n() && column < base + n))
      throw std::invalid_argument("尺度授权错误或与 D 重叠");
  }
}

void ScaleWindow::push(const ScaleBinding& b) {
  require(end - first < bindings.size() && end == b.step, "尺度窗口覆盖或步号不连续");
  if (shape) {
    // 四块的每步都取完整字。只放宽窗口比较，不能改写实际绑定的类型。
    auto expected = *shape;
    if (allow_mixed_four && expected.kind == TcKind::mxf4nvf4 && expected.groups == 4)
      expected.scale = b.shape.scale;
    require(expected == b.shape && b.load, "非同构指令不可加入尺度窗口");
  } else
    shape = b.shape;
  bindings[end % bindings.size()] = b;
  ++end;
}
void ScaleWindow::pop(const TensorMemory& tm) {
  const auto& b = at(first);
  require(tm.valid(b.a) && tm.valid(b.b) && tm.valid(b.shape.dst), "完成握手前释放了尺度");
  bindings[first % bindings.size()].reset();
  ++first;
}
const ScaleBinding& ScaleWindow::at(unsigned step) const {
  require(step >= first && step < end, "读取了未握手或已释放的尺度");
  return bindings[step % bindings.size()].value();
}

ScaleFeed::ScaleFeed(unsigned partition, unsigned n, ScalePolicy choice)
    : p(partition), per(n / 2), policy(choice) {
  require(p < 4 && n && n <= 256 && !(n % 8), "尺度分区或形状错误");
}

unsigned ScaleFeed::packets(const TcScaleLayout& l) const {
  const unsigned odd = l.address(p, Side::b, 0).column & 1;
  return 1 + (odd + l.columns(Side::b) + 1) / 2;
}

std::optional<ScaleFeed::Packet> ScaleFeed::candidate(unsigned batch, const ScaleWindow& w) const {
  const unsigned step  = batch / per;
  const bool     drain = policy == ScalePolicy::drain;
  if (drain && std::ranges::any_of(tickets, [](const auto& t) { return t && !t->scale; }))
    return {};
  for (unsigned s = step; s < w.accepted() && s <= step + unsigned(!drain); ++s) {
    const auto& slot = slots[s % 2];
    if (slot.command && !slot.holds(s))
      continue;  // 上代末 F 尚未锁存
    const auto&    l    = w.at(s).layout;
    const unsigned next = std::popcount(slot.sent);
    if (!next)
      return Packet{s, 0, p * 32, 32};
    if (next == packets(l))
      continue;
    // B 以绝对物理列对为界。奇基列单独取第一列。
    const unsigned odd   = l.address(p, Side::b, 0).column & 1;
    const unsigned start = next == 1 ? 0 : (next - 1) * 64 - odd * 32;
    const unsigned width = next == 1 && odd ? 32 : 64;
    return Packet{s, next, start, std::min(l.n() - start, width)};
  }
  return {};
}

void ScaleFeed::sample(TcIssueFeedback& f, TcProgress q, const ScaleWindow& w, bool pause) const {
  const unsigned step = q.booked / per;
  f.scale_ready       = slots[step % 2].ready(step);
  const auto next     = candidate(q.booked, w);
  f.scale_request     = !pause && next && next->count <= f.read_free;
  f.scale_priority    = f.scale_request && per - q.booked % per <= 6;
}

void ScaleFeed::send(const Packet& pkt, const ScaleWindow& w, TmemPort& port, std::uint64_t now) {
  auto& slot = slots[pkt.step % 2];
  if (!slot.command) {
    slot.command = w.at(pkt.step);
    slot.need    = (1u << packets(slot.command->layout)) - 1;
  }
  const auto& b = *slot.command;
  require(slot.holds(pkt.step) && b.layout.n() == per * 2 && !(slot.sent & (1u << pkt.number)) &&
              port.reads.free() >= pkt.count,
          "尺度发包目的或信用错误");
  slot.sent |= 1u << pkt.number;
  // 每个 bank 上同一 lane 的两个字必须连续，顺序不依赖返回顺序。
  const auto operand = pkt.operand();
  for (unsigned i = 0; i < pkt.count; ++i) {
    const auto address = b.layout.address(p, operand, pkt.start + i);
    require(port.reads.send({tag(now, i), address.encode(), 0, pkt.number ? b.b : b.a}),
            "尺度整包未发送");
  }
  ++stats.packets;
  stats.words += pkt.count;
  stats.grants += std::min(pkt.count, 32u);
  stats.partial += 2 * std::min(pkt.count, 32u) - pkt.count;
}

void ScaleFeed::receive(const Ticket& t, TmemPort& port) {
  const auto& pkt  = t.scale.value();
  auto&       slot = slots[pkt.step % 2];
  const auto  mask = 1u << pkt.number;
  require(slot.holds(pkt.step) && (slot.sent & mask) && !(slot.received & mask) &&
              port.read_results.available() == pkt.count,
          "尺度响应错代或未按时到齐");
  const auto&     layout = slot.command->layout;
  std::bitset<64> seen;
  MemoryResponse  r;
  while (port.read_results.receive(r)) {
    const unsigned i = r.tag & 63;
    require(i < pkt.count && !seen.test(i) && r.tag == tag(t.sent, i) &&
                r.address == layout.address(p, pkt.operand(), pkt.start + i).encode(),
            "尺度标签、地址或字位置错误");
    seen.set(i);
    if (pkt.number)
      slot.b.at(pkt.start + i) = r.value;
    else
      slot.a.at(i) = r.value;
  }
  require(seen.count() == pkt.count, "尺度缺字");
  slot.received |= mask;
}

void ScaleFeed::pipeline(const TcIssueAction& a) {
  for (unsigned age = 6; age > 0; --age) {
    const auto& prev = stages[age - 1];
    const auto  id =
        age == 1 ? (a.fire ? std::optional{a.before.issued} : std::nullopt) : a.stages[age - 2];
    require(bool(id) == bool(prev) && (!id || *id == prev->batch), "尺度与算术批次错位");
    stages[age] = prev;
  }
  stages[0].reset();
  if (a.book) {
    const unsigned batch = a.before.booked, step = batch / per, j = batch % per;
    auto&          slot = slots[step % 2];
    require(slot.ready(step), "尺度未就绪就预约");
    const auto& l      = slot.command->layout;
    auto        select = [&](Side side, std::uint32_t word) {
      std::uint32_t result = 0;
      for (unsigned g = 0; g < l.groups(); ++g)
        result |= std::uint32_t{l.extract(side, g, word)} << (8 * g);
      return result;
    };
    if (!j) {
      for (unsigned i = 0; i < 32; ++i)
        held_a[i] = select(Side::a, slot.a[i]);
      held_step = step;
    }
    require(held_step == step, "尺度 A 头批丢失");
    stages[0] = ScalePayload{
        step,     batch,  l.groups(),
        l.type(), held_a, {select(Side::b, slot.b[2 * j]), select(Side::b, slot.b[2 * j + 1])}};
  }
  if (a.fire && a.before.issued % per == per - 1) {
    const unsigned step = a.before.issued / per;
    auto&          slot = slots[step % 2];
    require(slot.ready(step), "尺度提前释放");
    slot = {};
  }
}

void ScaleFeed::apply(const TcIssueAction& a, const ScaleWindow& w, TmemPort& port,
                      std::uint64_t now) {
  const unsigned batch = a.before.booked, step = batch / per;
  const auto     next  = candidate(batch, w);
  const auto&    other = slots[(step + 1) % 2];
  if (step < w.accepted() && per - batch % per <= 6 && step + 1 == w.accepted())
    ++stats.tail_no_next;
  if (step + 1 < w.accepted() && other.command && !other.holds(step + 1))
    ++stats.no_slot;
  stats.wait += a.scale_wait;
  stats.conflict += a.scale_conflict;
  auto& put = tickets[now % tickets.size()];
  require(!put && !(a.scale_send && a.load), "MMA 读槽冲突");
  if (a.scale_send) {
    require(next.has_value(), "尺度选择无效");
    send(*next, w, port, now);
    put = Ticket{now, batch, next};
  } else if (a.load) {
    put = Ticket{now, batch, {}};
  }
  // 先取沿前就绪值，刚返回的因子下一沿才可参与预约。
  pipeline(a);
  auto& due = tickets[(now + 1) % tickets.size()];
  if (due) {
    require(due->sent + 6 == now, "读包年龄错误");
    if (due->scale) {
      require(!a.c_return, "尺度占用已承诺的 C 返回");
      receive(*due, port);
    } else {
      require(a.c_return == due->batch && port.read_results.available() == 64, "C 未按时到齐");
    }
    due.reset();
  } else
    require(!a.c_return && !port.read_results.available(), "非预期读返回");
  unsigned words = 0, flight = 0;
  for (const auto& t : tickets)
    if (t) {
      ++flight;
      words += t->scale ? t->scale->count : 64;
    }
  stats.peak_words  = std::max(stats.peak_words, words);
  stats.peak_flight = std::max(stats.peak_flight, flight);
}
bool ScaleFeed::drained() const {
  return std::ranges::none_of(tickets, [](const auto& t) { return bool(t); }) &&
         std::ranges::none_of(stages, [](const auto& v) { return bool(v); }) && !slots[0].command &&
         !slots[1].command;
}
}
