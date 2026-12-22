#include <tcmodel/cmodel/tc_frontend/operand_controller/tc_operand_controller.hpp>
#include <utility>
namespace tcmodel {
TcOperandController::TcOperandController(sc_core::sc_module_name name) : sc_module(name) {}
void TcOperandController::reset() {
  release_delay_ = {};
  step_ = a_step = sent_b = 0;
  sent_a                  = {};
  guarded                 = false;
}
TcFetchPlan TcOperandController::step(const TcWork& work, unsigned oldest, std::size_t free,
                                      std::size_t capacity) {
  // 每拍推进，包含停发与停供。只延后释放 A/B，不延后实际发射或 C/D。
  for (auto& delayed : release_delay_)
    std::swap(oldest, delayed);
  const unsigned m = work.m, n = work.n, steps = work.steps, height = m / 4;
  TcFetchPlan    plan;
  auto           finish = [&] {
    plan.a_step     = a_step;
    plan.b_occupied = sent_b - oldest;
    if (plan.b_occupied > pairs || plan.count * 8 > free)
      throw std::logic_error("SMEM 槽位或请求超额");
    return plan;
  };
  auto recycle = [&](unsigned k) {
    if (k != a_step + 1 || a_lines() != m)
      throw std::logic_error("A 代次跳变");
    plan.recycle_a = true;
    sent_a         = {};
    a_step         = k;
  };
  auto line = [&](unsigned k, unsigned row) {
    plan.lines.at(plan.count++) = {k, row};
  };
  // 两组各 16 个 bank。序号相同的两组一起发送恰好每区一行。
  auto half_a = [&](unsigned half) {
    const unsigned i = sent_a[half]++;
    if (i >= height)
      throw std::logic_error("A 请求越界");
    for (unsigned p = 0; p < 4; ++p) {
      const unsigned x = (i + p) % height;
      if (x % 4 / 2 == half)
        line(a_step, height * p + x);
    }
  };
  auto send_a = [&]() {
    if (sent_a[0] == sent_a[1]) {
      // 整拍按原有分区顺序发请求，避免半拍分组改变 SMEM 多客户端接入顺序。
      const auto i = sent_a[0];
      if (i >= height)
        throw std::logic_error("A 整拍越界");
      for (unsigned p = 0; p < 4; ++p)
        line(a_step, height * p + (i + p) % height);
      ++sent_a[0];
      ++sent_a[1];
    } else
      half_a(sent_a[0] > sent_a[1]);
  };
  // 沿前入口还压着超过一个完整请求拍时，本作业改为仅在本步 B 全发出后预取。
  // 仅利用本客户端通道占用，不读取压力源状态。
  guarded |= capacity - free > 32;

  const unsigned count = n / 2;
  if (oldest == count * steps)
    return finish();
  if (oldest >= (step_ + 1) * count) {
    ++step_;
    if (a_step < step_)
      recycle(step_);
  }
  if (a_step == step_ && a_lines() < m) {
    if (free >= 32)
      send_a();
    return finish();
  }
  const unsigned target = sent_b / count;
  const bool     b_wait = target == step_;
  const bool next_b = target == step_ + 1 && target < steps && a_step == target && a_lines() == m;
  const bool b      = (b_wait || next_b) && sent_b - oldest < pairs;
  if (free < 16)
    return finish();
  if ((b_wait || next_b) && !b)
    plan.blocked = true;
  // 只有上个沿四区都已采样首对 B，才能复用 A 行。
  const bool early =
      oldest > step_ * count && step_ + 1 < steps && free >= 32 && (!guarded || !b_wait);
  if (early && a_step == step_)
    recycle(step_ + 1);
  if (!b) {
    if (early && a_lines() < m)
      send_a();
    return finish();
  }
  plan.open_b    = sent_b;
  const auto pos = sent_b % count;
  line(target, m + 2 * pos);
  line(target, m + 1 + 2 * pos);
  const unsigned other = 1 - pos % 2;
  if (early && sent_a[other] < height) {
    half_a(other);
  }
  ++sent_b;

  return finish();
}
void TcOperandController::check_drained(const TcWork& work) const {
  if (sent_b != work.groups || a_step + 1 != work.steps || a_lines() != work.m)
    throw std::logic_error("跨步 A/B 预取未排空");
}
}
