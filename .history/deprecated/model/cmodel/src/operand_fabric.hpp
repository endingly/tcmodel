#pragma once
#include <algorithm>
#include <bitset>
#include <numeric>
#include <set>
#include <tcmodel/cmodel/cooperative_mma.hpp>
#include "local_a_ports.hpp"
#include "operand_study.hpp"

namespace tcmodel::detail {
struct StripeState {
  std::array<unsigned, 6>      cursor{};
  std::array<unsigned, 4>      producer{};
  std::array<std::size_t, 8>   offset{};
  unsigned                     first_lane{};
  std::array<std::uint64_t, 6> stalled{};  // Monitoring only.
  struct Replay {
    std::size_t                  row{};
    unsigned                     mask{};
    std::array<std::uint32_t, 8> data{};
  };
  std::array<Replay, 8>                     cache{};
  std::array<unsigned, 64>                  pending{};
  std::bitset<64>                           seen;
  std::array<std::size_t, 8>                logical{}, users{};
  std::array<std::shared_ptr<RetainedA>, 8> hold{};
};

// All keys below are checked against the live serial before using a slot.
// A cycle stores one receiver mask per aligned physical line.
struct DemandCycle {
  std::array<unsigned char, 2048> receivers{};
  std::vector<std::size_t>        ids;
  std::size_t                     words{};
  void mark(std::size_t id, std::size_t i) {
    auto& mask = receivers.at(id);
    if (!mask)
      ids.push_back(id);
    mask |= 1u << i;
    words += 8;
  }
  void commit(AbDemand& d) {
    d.words += words;
    d.unique_words += 8 * ids.size();
    d.lines += ids.size();
    d.peak_lines = std::max(d.peak_lines, ids.size());
    d.peak_words = std::max(d.peak_words, words);
    for (auto id : ids) {
      auto& mask = receivers[id];
      ++d.masks[mask];
      ++d.fanout[std::popcount(mask)];
      mask = 0;
    }
    words = 0;
    ids.clear();
  }
};

// Only the cooperative study uses this controller. Admission, release and
// service run on the parent clock, using the original registered worker links.
template <class Stages, class Workers>
class OperandFabric {
  using Tile = typename Stages::value_type::value_type;
  const OperandStudyConfig& c;
  CooperativeStatistics&    stats;
  OperandStudyStats&        m;
  Stages&                   stages;
  Workers&                  workers;
  struct Grant {
    std::size_t   id{};
    std::uint64_t serial{}, tag{};
  };
  using Grants = std::array<std::optional<Grant>, 16>;
  Grants                        delayed{};
  std::array<unsigned, 8>       live{}, allocations{};
  std::array<std::bitset<8>, 8> occupied{};
  // Exact arrival timestamps remain an oracle for wait statistics. Only
  // the saturating age fields drive the bounded tournament, including on stalls.
  std::array<std::deque<std::uint8_t>, 16>  ages;
  std::array<std::deque<std::uint64_t>, 16> times;
  std::array<DemandCycle, 2>                arrivals, served;
  std::bitset<2048>                         fetched;
  std::array<unsigned, 64>                  ports{};
  std::array<std::size_t, 2>                reads{};
  std::bitset<64>                           writes;
  static void check(bool ok, const char* message) {
    if (!ok)
      SC_REPORT_FATAL("tcmodel/OperandFabric", message);
  }
  std::size_t group(std::size_t i) const { return c.a == APlacement::partition ? i / 2 : i; }
  std::size_t bank(std::size_t id) const {
    auto slot    = id / 256;
    auto logical = stages.at(slot)->stripes.logical.at(id % 256 / 8);
    return (logical * 8 + (logical + id % 8) % 8 + slot * 4) % (c.banks ? c.banks : 64);
  }
  void validate(std::size_t id, std::uint64_t serial, bool b) const {
    const auto& t = stages.at(id / 256);
    check(t && (c.feed != BlockFeed::whole || t->loaded()) && t->remaining && t->serial == serial &&
              id % 256 < t->bases.size() * 8 && (t->stripes.logical.at(id % 256 / 8) >= 4) == b,
          "stale or misrouted operand line");
  }
  bool blocked(std::size_t n, unsigned count) {
    if (!c.banks)
      return false;
    if (c.shared_port && writes[n]) {
      ++m.fill_wait;
      return true;
    }
    if (count > c.read_ports) {
      ++m.bank_wait;
      return true;
    }
    return false;
  }
  void grant(std::size_t j) {
    auto& q   = times[j];
    auto  age = stats.cycles - q.front();
    q.pop_front();
    if (c.age_bits)
      ages[j].pop_front();
    m.max_wait = std::max(m.max_wait, age);
    m.wait_sum += age;
    ++m.wait_hist[age ? std::clamp<std::size_t>(std::bit_width(age) - 1, 1, 7) : 0];
    ++m.grants;
  }
  void account_read(std::size_t id, bool b) {
    ++ports[bank(id)];
    ++reads[b];
    fetched.set(id);
    if (b) {
      auto& seen = stages[id / 256]->stripes.seen;
      m.rereads += seen.test(id % 256);
      seen.set(id % 256);
    }
  }
  void arrive(std::size_t j) {
    auto  i                   = j / 2;
    bool  b                   = j % 2;
    auto& link                = b ? workers[i].b : workers[i].a;
    auto& q                   = link.reads;
    auto& time                = times[j];
    m.cost.peak_request_lines = std::max(m.cost.peak_request_lines, q.available() / 8);
    check(q.available() % 8 == 0 && time.size() * 8 <= q.available(), "partial 256-bit request");
    for (std::size_t offset = time.size() * 8; offset < q.available(); offset += 8) {
      const auto& r = q.peek_at(offset);
      check(!(r.address % 32), "misaligned row");
      const auto id = r.address / 32;
      validate(id, r.instruction, b);
      for (unsigned k = 1; k < 8; ++k) {
        const auto& next = q.peek_at(offset + k);
        check(next.address == r.address + 4 * k && next.instruction == r.instruction,
              "scattered row");
      }
      arrivals[b].mark(id, i);
      time.push_back(stats.cycles);
    }
  }
  void line(std::size_t j) {
    const auto i    = j / 2;
    const bool b    = j % 2;
    auto&      link = b ? workers[i].b : workers[i].a;
    auto&      q    = link.reads;
    auto&      out  = link.read_results;
    if (!q.available())
      return;
    if (out.free() < 8) {
      ++m.sink_wait;
      if (!i)
        ++m.slow_wait;
      return;
    }
    const auto id = q.peek().address / 32, offset = id % 256;
    auto&      t         = *stages[id / 256];
    auto&      cache     = t.stripes.cache[offset / 8];
    auto&      mask      = t.stripes.pending[offset];
    bool       broadcast = b && c.b != BDelivery::separate && fetched[id];
    bool hit = b && c.b == BDelivery::replay && cache.row == offset % 8 && (cache.mask & (1u << i));
    if (!broadcast && !hit) {
      if (blocked(bank(id), ports[bank(id)] + 1))
        return;
      account_read(id, b);
      if (b && c.b == BDelivery::replay) {
        cache.mask = mask;
        cache.row  = offset % 8;
        std::copy_n(t.data.begin() + offset * 8, 8, cache.data.begin());
        ++m.replay_writes;
      }
    }
    if (b) {
      check(mask & (1u << i), "duplicate B delivery");
      mask &= ~(1u << i);
      if (c.b == BDelivery::replay && cache.row == offset % 8)
        cache.mask = mask;
      m.replay_hits += hit && !broadcast;
    }
    for (unsigned k = 0; k < 8; ++k) {
      MemoryRequest r;
      check(q.receive(r) && out.send({r.tag, r.address,
                                      hit ? cache.data[k] : t.data[offset * 8 + k], stats.cycles}),
            "line credit mismatch");
    }
    served[b].mark(id, i);
    grant(j);
    m.peak_reserved = std::max(m.peak_reserved, out.capacity() - out.free());
    ++m.cost.response_rows;
    stats.delivered_words += 8;
    check(t.remaining >= 8, "extra service");
    t.remaining -= 8;
  }
  void bundle(std::size_t i) {
    auto& ep   = workers[i].ep;
    auto& time = times[i];
    auto  row  = [](const auto& r, unsigned k) {
      return k < 4 ? r.a / 32 + k : r.b / 32 + k - 4;
    };
    for (auto n = time.size(); n < ep.requests.available(); ++n) {
      const auto& r = ep.requests.peek_at(n);
      check(!(r.a % 32 || r.b % 32), "unaligned bundle");
      for (unsigned k = 0; k < 6; ++k) {
        validate(row(r, k), r.serial, k >= 4);
        arrivals[k >= 4].mark(row(r, k), i);
      }
      time.push_back(stats.cycles);
    }
    if (!ep.requests.available())
      return;
    if (!ep.answers.free()) {
      ++m.sink_wait;
      if (!i)
        ++m.slow_wait;
      return;
    }
    // Atomically reserve all 4 A + 2 B rows. Each operand occupies
    // distinct banks internally for any accepted bundle configuration.
    auto        tentative = ports;
    LineRequest r         = ep.requests.peek();
    for (unsigned k = 0; k < 6; ++k) {
      auto id = row(r, k), n = bank(id);
      if (!fetched[id] && blocked(n, ++tentative[n]))
        return;
    }
    LineResponse result{r.tag, r.serial, r.generation};
    for (unsigned k = 0; k < 6; ++k) {
      auto id = row(r, k);
      if (!fetched[id])
        account_read(id, k >= 4);
      served[k >= 4].mark(id, i);
      const auto& data = stages[id / 256]->data;
      for (unsigned lane = 0; lane < 16; ++lane) {
        auto pos = lane ^ ((id % 8 / 4) * 8);  // SW32 swaps the two 16 B halves on rows 4..7.
        result.data[k * 16 + lane] =
            static_cast<Fp16Bits>(data[id % 256 * 8 + pos / 2] >> (pos % 2 * 16));
      }
    }
    check(ep.requests.receive(r) && ep.answers.send(result), "bundle credit mismatch");
    grant(i);
    m.peak_reserved = std::max(m.peak_reserved, ep.answers.capacity() - ep.answers.free());
    stats.delivered_words += 48;
  }

 public:
  OperandFabric(const OperandStudyConfig& opt, CooperativeStatistics& s, Stages& t, Workers& w)
      : c(opt), stats(s), m(s.ab), stages(t), workers(w) {}
  void clear() {
    live     = {};
    occupied = {};
    delayed  = {};
    for (auto& q : ages)
      q.clear();
    for (auto& q : times)
      q.clear();
    for (auto& w : workers) {
      w.ep.binding.clear();
      if (w.ep.monitor)
        w.ep.monitor.emplace();
    }
  }
  void add(Tile& t, std::size_t i, std::size_t a, std::size_t b, std::size_t d, std::size_t col) {
    auto& s = t.stripes;
    if (c.phase == SupplyPhase::global || c.phase == SupplyPhase::partition) {
      if ((col == 4 || col == 6) && (!d || c.phase == SupplyPhase::partition))
        m.phase.expected += 8;
    } else if (c.phase != SupplyPhase::dynamic) {
      if (!d)
        m.phase.expected += 8;
      if (col == 4)
        m.phase.expected += 8;
    }
    s.offset[d]   = a;
    s.offset[col] = b;
    if (col == 4)
      s.first_lane = static_cast<unsigned>(i & 1);
    s.logical[a] = d;
    s.logical[b] = col;
    for (unsigned k = 0; k < 8; ++k)
      s.pending[b * 8 + k] |= 1u << i;
    if (c.merged)
      ++t.remaining;
    else
      t.remaining += 64 + (c.a == APlacement::panel || !s.users[group(i)]++ ? 64 : 0);
  }
  bool reserve_a(Tile& t, std::size_t i) {
    auto  g = group(i);
    auto& a = t.stripes.hold[g];
    if (c.a != APlacement::panel && !a) {
      // A younger dual-consumer tile must never take the last slot from
      // an older single-consumer tail, even when its second worker lags.
      if (live[g] >= c.a_slots || std::any_of(stages.begin(), stages.end(), [&](auto& x) {
            return x && x->serial < t.serial && x->stripes.users[g] && !x->stripes.hold[g];
          })) {
        ++m.a_wait;
        return false;
      }
      if (c.phase != SupplyPhase::dynamic)
        t.stripes.producer.at(g) = static_cast<unsigned>(i);
      ++live[g];
      if (c.trace_stripes)
        m.stripes.allocation_peak =
            std::max<std::uint64_t>(m.stripes.allocation_peak, ++allocations[g]);
      a = std::make_shared<RetainedA>();
      while (a->slot < c.a_slots && occupied[g][a->slot])
        ++a->slot;
      check(a->slot < c.a_slots, "no free physical A slot");
      occupied[g].set(a->slot);
      m.local.peak_slots = std::max<std::uint64_t>(m.local.peak_slots, live[g]);
      if (!c.local.registers)
        a->data = std::make_unique<std::array<Fp16Bits, 128>>();
      else {
        workers[i].ep.local->allocate(a->slot, t.serial);
        ++m.cost.slot_bindings;
      }
      a->users  = t.stripes.users[g];
      a->serial = t.serial;
    }
    return true;
  }
  bool bind(Tile& t, std::size_t i, std::uint64_t seq) {
    auto&      a        = t.stripes.hold[group(i)];
    const bool producer = c.a != APlacement::panel && !a && !c.bypass_a();
    if (!reserve_a(t, i))
      return false;
    check(workers[i].ep.binding.emplace(seq, AbBinding{a, t.serial, producer}).second,
          "duplicate binding");
    return true;
  }
  void fill_a(Tile& t, std::size_t stripe, std::size_t row,
              const std::array<std::uint32_t, 8>& line) {
    const auto g = t.stripes.logical.at(stripe);
    check(g < 4 && t.stripes.hold[g] && t.remaining >= 8, "unreserved direct A");
    auto& a     = *t.stripes.hold[g];
    auto& ports = *workers[2 * g].ep.local;
    check(ports.write(a, row), "direct A bank conflict");
    std::array<Fp16Bits, 16> values{};
    // Each 256-byte SW32 atom is aligned. Undo the physical half-row
    // permutation and publish the same K8-pair indices as the collector.
    const auto layout = Fp16SmemLayout{{SmemMajor::k, SmemSwizzle::sw32}};
    const auto d      = layout.descriptor(t.bases[stripe]);
    for (unsigned lane = 0; lane < 16; ++lane) {
      const auto byte = fp16_smem_address(d, SmemMajor::k, row, lane) - t.bases[stripe];
      check(byte / 32 == row, "direct A lane crossed row");
      values[lane] = static_cast<Fp16Bits>(line[byte % 32 / 4] >> (byte % 4 * 8));
      auto& ready  = a.ready[64 * (lane / 8) + 8 * row + lane % 8];
      check(!ready, "repeated direct A");
      ready = stats.cycles + 1;
    }
    ports.store(a, row, values);
    ++m.stripes.direct_rows;
    stats.delivered_words += 8;
    t.remaining -= 8;
  }
  bool can_fill(std::size_t slot, std::size_t word) const {
    return !writes[bank(slot * 256 + word / 8)];
  }
  void fill(std::size_t slot, std::size_t word) {
    check(word % 8 == m.fill % 8, "fragmented SMEM fill");
    ++m.fill;
    if (word % 8)
      return;
    ++m.fill_lines;
    auto n = bank(slot * 256 + word / 8);
    check(!writes[n], "second write to a single-port bank");
    writes.set(n);
  }
  void pending(OperandStudyStats& out) const {
    for (auto& t : stages)
      out.live_stages += t.has_value();
    for (unsigned i = 0; i < 8; ++i) {
      check(occupied[i].count() == live[i], "A slot leak");
      out.live_copies += live[i];
    }
    for (const auto& g : delayed)
      out.pending += g.has_value();
    for (auto& q : ages)
      out.pending += q.size();
    for (auto& q : times)
      out.pending += q.size();
    for (auto& w : workers) {
      auto& ep = w.ep;
      out.live_bindings += ep.binding.size();
      if (ep.direct) {
        out.pending += ep.direct->tags.committed();
        out.direct.register_live += ep.direct->transfer.has_value();
        if (c.b_return == BReturn::serial)
          out.pending += ep.direct->transfer.has_value();
      }
      out.pending += ep.requests.committed() + ep.answers.committed() + ep.released.committed() +
                     ep.taps.committed();
      for (auto link : {&w.a, &w.b})
        out.pending += link->reads.committed() + link->read_results.committed();
    }
  }
  void sample_capacity(std::size_t ready, std::size_t valid) {
    auto& u = m.capacity;
    u.blocks.sample(std::count_if(stages.begin(), stages.end(), [](auto& t) { return bool(t); }),
                    stages.size());
    for (unsigned g = 0; g < 4; ++g)
      u.a_slots.sample(live[g], c.a_slots);
    check(!(ready % 32 || valid % 32), "partial resident row");
    u.a_ready += ready / 32;
    u.b_ready += valid / 32;
    for (auto& w : workers) {
      auto& mon = *w.ep.monitor;
      check(mon.uses.size() == w.operands.active_panels(), "B panel accounting");
      u.b_panels.sample(mon.uses.size(), c.b_panels);
      for (const auto& entry : mon.uses) {
        auto spent = std::count(entry.second.begin(), entry.second.end(), 2u);
        u.b_spent += spent;
        // Keep the original logical ready count for comparison, although
        // the physical valid bits have been cleared at the final send.
        if (c.b_bank_rows)
          u.b_ready += spent;
      }
      for (unsigned i = 0; i < 2; ++i) {
        auto& link = i ? w.b : w.a;
        u.requests[i].sample(link.reads.committed() / 8, c.request_lines);
        if (i && w.ep.direct) {
          auto& tags = w.ep.direct->tags;
          u.responses[i].sample(tags.committed(), tags.capacity());
        } else
          u.responses[i].sample(link.read_results.committed() / 8,
                                link.read_results.capacity() / 8);
        // The committed inlet consists of the most recent successful sends.
        // Drop prior reads here, independent of this edge's process order.
        auto&      q = mon.inlet[i];
        const auto n = w.br[i].committed();
        check(n <= q.size() && q.size() - n <= 1, "B inlet ordering");
        while (q.size() > n)
          q.pop_front();
        u.b_inlet += n;
        for (auto [seq, column] : q)
          if (auto it = mon.uses.find(seq); it != mon.uses.end()) {
            ++u.b_overlap;
            u.b_reused += it->second.at(column) == 1;
          }
      }
    }
  }
  // Sample committed payloads before consuming release notifications. Count
  // a retained copy exactly once even after its original tile has retired.
  void begin() {
    allocations = {};
    writes.reset();
    fetched.reset();
    ports             = {};
    reads             = {};
    std::size_t stage = 0, loaded = 0, replay = 0, local = 0, valid = 0, a = 0, ready = 0, req = 0,
                resp = 0;
    for (auto& t : stages)
      if (t) {
        stage += 4 * t->data.size();
        t->visible = t->received / 64;
        loaded += 4 * std::min(t->received, t->data.size());
        if (t->parent->ts())
          for (unsigned g = 0; g < 4; ++g) {
            t->a_visible[g] = t->committed[g] == 8;
            if (!c.bypass_a())
              loaded += 32 * t->committed[g];
          }
        if (c.b == BDelivery::replay)
          for (auto& entry : t->stripes.cache)
            if (entry.mask)
              replay += 32;
      }
    std::size_t                hidden_b = 0, registers = 0;
    std::set<const RetainedA*> counted;
    auto                       count_copy = [&](const auto& ref) {
      if (ref && ref->users && counted.insert(ref.get()).second) {
        a += 256;
        for (auto at : ref->ready)
          ready += 2 * (at && at <= stats.cycles);
      }
    };
    for (auto& t : stages)
      if (t)
        for (auto& copy : t->stripes.hold)
          count_copy(copy);
    for (auto& w : workers) {
      auto& ep = w.ep;
      if (ep.direct) {
        if (ep.direct->pooled()) {
          std::array<std::size_t, 2> requests{}, panels{};
          if (ep.monitor) {
            for (const auto& e : ep.monitor->uses)
              for (unsigned k = 0; k < 8; ++k)
                panels[k % 2] += e.second[k] != 2;
            const auto& q = w.b.reads;
            for (std::size_t k = 0; k < q.committed(); k += 8)
              ++requests[(q.peek_at(k).tag >> 3) & 1];
          }
          for (unsigned k = 0; k < 2; ++k) {
            auto& bank = *ep.direct->banks[k];
            bank.begin(panels[k], requests[k]);
            if (ep.monitor)
              check(bank.size() + requests[k] <= panels[k], "B reservation lifetime");
          }
        }
        const auto tags = ep.direct->tags.committed();
        check(!w.b.read_results.committed(), "unexpected B payload");
        m.direct.tag_cycles += tags;
        m.direct.peak_tags = std::max<std::uint64_t>(m.direct.peak_tags, tags);
        const auto& old    = ep.direct->transfer;
        if (old) {
          check(c.b_registered() && old->cycle + 1 == stats.cycles, "B register latency");
          ++registers;
          resp += 32;
        }
        // A parallel tag may still refer to a line in the register.
        if (c.b_return == BReturn::parallel && old)
          check(tags && ep.direct->tags.peek_at(tags - 1) == old->route, "B tag alignment");
        hidden_b += (tags - (c.b_return == BReturn::parallel && old)) * 32;
      }
      local += c.b_bank_rows ? 64 * c.b_bank_rows
                             : w.operands.active_panels() * (c.merged      ? 0
                                                             : ep.retained ? 256
                                                                           : 512);
      valid += w.operands.valid_bytes();
      for (auto& [seq, ref] : ep.binding)
        count_copy(ref.a);
      if (c.merged) {
        req += ep.requests.committed();
        resp += 192 * ep.answers.committed();
        m.peak_channel = std::max(m.peak_channel, ep.answers.committed());
      } else
        for (auto link : {&w.a, &w.b}) {
          req += link->reads.committed();
          resp += 4 * link->read_results.committed();
          m.peak_channel = std::max(m.peak_channel, link->read_results.committed());
        }
    }
    m.direct.register_cycles += registers;
    m.direct.peak_registers = std::max<std::uint64_t>(m.direct.peak_registers, registers);
    if (c.trace_capacity)
      sample_capacity(ready, valid);
    check(a == 256 * std::accumulate(live.begin(), live.end(), 0u), "A storage accounting");
    m.peak_stage_bytes  = std::max(m.peak_stage_bytes, stage);
    m.peak_panel_bytes  = std::max(m.peak_panel_bytes, local);
    m.peak_valid_bytes  = std::max(m.peak_valid_bytes, valid);
    m.peak_replay_bytes = std::max(m.peak_replay_bytes, replay);
    m.peak_a_bytes      = std::max(m.peak_a_bytes, a);
    m.peak_request      = std::max(m.peak_request, req);
    m.peak_response     = std::max(m.peak_response, resp);
    m.peak_total        = std::max(m.peak_total, stage + local + a + replay + resp);
    m.peak_payload = std::max(m.peak_payload, loaded + valid + hidden_b + ready + replay + resp);
    for (unsigned g = 0; g < 4; ++g) {
      std::set<std::pair<std::uint64_t, std::size_t>> rows;
      for (unsigned i = 2 * g; i < 2 * g + 2; ++i) {
        auto& ep = workers[i].ep;
        ATap  tap;
        while (ep.taps.receive(tap)) {
          ++m.a_root_lines;
          rows.emplace(tap.serial, tap.row);
        }
        std::uint64_t seq;
        while (ep.released.receive(seq)) {
          auto& ref = ep.binding.at(seq);
          if (ref.a) {
            check(ref.a->users > 0, "duplicate A release");
            if (!--ref.a->users) {
              check(occupied[group(i)].test(ref.a->slot), "duplicate physical A release");
              occupied[group(i)].reset(ref.a->slot);
              --live[group(i)];
            }
          }
          if (c.merged) {
            auto it = std::find_if(stages.begin(), stages.end(),
                                   [&](auto& t) { return t && t->serial == ref.serial; });
            check(it != stages.end() && (*it)->remaining, "expired bundle lease");
            if (!--(*it)->remaining)
              it->reset();
          }
          ep.binding.erase(seq);
          ++m.releases;
        }
      }
      m.a_root_unique += rows.size();
      m.a_peak_per_partition = std::max(m.a_peak_per_partition, rows.size());
    }
  }
  // Registered grants hold an address and a return tag, not a row of data.
  // A granted row retains its source lease and reserves eight FIFO words.
  // The retiring stage consumes its reservation before the next selection.
  void deliver(const Grants& grants) {
    for (unsigned j = 0; j < 16; ++j)
      if (grants[j]) {
        auto [id, serial, tag] = *grants[j];
        const unsigned i       = j / 2;
        const bool     b       = j % 2;
        auto&          out     = (b ? workers[i].b : workers[i].a).read_results;
        validate(id, serial, b);
        auto& t = *stages[id / 256];
        check(t.readable(id % 256 / 8), "premature stripe read");
        if (t.grant == no_cycle)
          t.grant = stats.cycles;
        if (!fetched[id]) {
          check(!ports[bank(id)], "two sources on one block read port");
          account_read(id, b);
        } else
          check(b, "duplicated A grant");
        if (b) {
          auto& mask = t.stripes.pending[id % 256];
          check(mask & (1u << i), "duplicate broadcast target");
          mask &= ~(1u << i);
        }
        if (b && workers[i].ep.direct) {
          check((id % 256 + 1) * 8 <= t.data.size(), "short direct B row");
          auto&       d   = *workers[i].ep.direct;
          const auto* row = t.data.data() + id % 256 * 8;
          check(tag < 512 && tag % 8 == 0 && d.tags.free(), "invalid B capture");
          const auto route = static_cast<std::uint8_t>(tag >> 3);
          if (c.b_registered()) {
            check(!d.transfer, "B register overwritten");
            if (d.pooled())
              d.banks[route & 1]->reserve(route);
            auto& r = d.transfer.emplace();
            std::copy_n(row, 8, r.data.begin());
            r.route   = route;
            r.serial  = serial;
            r.address = id * 32;
            r.cycle   = stats.cycles;
            ++m.direct.captured;
            m.direct.overlap_writes += d.writing.has_value();
          } else
            workers[i].operands.deposit_b(tag, serial, id * 32, row);
          if (c.b_return != BReturn::serial)
            check(d.tags.send(route), "lost B tag credit");
        } else
          for (unsigned k = 0; k < 8; ++k)
            check(out.send({tag + k, id * 32 + k * 4, t.data.at(id % 256 * 8 + k), stats.cycles}),
                  "lost reserved credit");
        served[b].mark(id, i);
        ++m.cost.response_rows;
        stats.delivered_words += 8;
        check(t.remaining >= 8, "early block release");
        t.remaining -= 8;
      }
  }

  // Word-equivalent credit preserves the existing 8-word grant unit.
  std::size_t response_free(unsigned j) const {
    auto& w = workers[j / 2];
    if (j % 2 && w.ep.direct) {
      const auto& d        = *w.ep.direct;
      const bool  reserved = c.b_return == BReturn::serial && d.transfer;
      check(d.tags.free() >= reserved, "unreserved serial B row");
      return 8 * (d.tags.free() - reserved);
    }
    return (j % 2 ? w.b : w.a).read_results.free();
  }
  std::size_t response_used(unsigned j) const {
    auto& w = workers[j / 2];
    if (j % 2 && w.ep.direct)
      return 8 * w.ep.direct->tags.capacity() - response_free(j);
    return (j % 2 ? w.b : w.a).read_results.capacity() - response_free(j);
  }
  // A group advances only after all its expected rows have been granted.
  // Blocks are ordered per group, not per physical stage (slots can wrap).
  std::bitset<16> phase_select(std::bitset<16> eligible) {
    const bool     columns = c.phase == SupplyPhase::columns || c.phase == SupplyPhase::masked;
    const unsigned groups  = columns ? 6 : c.phase == SupplyPhase::partition ? 4 : 1;
    std::array<std::optional<std::size_t>, 8> claimed{};
    std::bitset<16>                           selected;
    auto&                                     metrics = m.phase;
    for (unsigned round = 0; round < groups; ++round) {
      const auto  g    = static_cast<unsigned>((stats.cycles + round) % groups);
      std::size_t slot = stages.size();
      for (std::size_t k = 0; k < stages.size(); ++k) {
        if (!stages[k])
          continue;
        const auto& t     = *stages[k];
        auto        count = t.bases.size() - 4;
        auto        phase = t.stripes.cursor[g];
        // The two physical B lanes alternate their first logical group
        // at row-stripe boundaries. A narrow tile can omit one lane.
        auto offset = (g & 1) ^ t.stripes.first_lane;
        auto limit  = !columns              ? (count > 2 ? 16u : 8u)
                      : g < 4               ? 8u
                      : count <= offset     ? 0u
                      : count <= offset + 2 ? 8u
                                            : 16u;
        if (phase < limit && (slot == stages.size() || t.serial < stages[slot]->serial))
          slot = k;
      }
      if (slot == stages.size() || !stages[slot]->loaded())
        continue;
      auto&                       t     = *stages[slot];
      auto&                       s     = t.stripes;
      auto&                       phase = s.cursor[g];
      const unsigned              row   = phase % 8;
      std::bitset<16>             ready;
      std::array<std::size_t, 16> source{};
      unsigned                    expected = 0;
      auto                        request  = [&](unsigned j, unsigned stripe) {
        ++expected;
        if (!eligible[j])
          return;
        auto&      q  = (j % 2 ? workers[j / 2].b : workers[j / 2].a).reads;
        const auto id = slot * 256 + s.offset[stripe] * 8 + row;
        if (q.peek().address / 32 != id)
          return;
        check(q.peek().instruction == t.serial && !ready[j], "stale phase route");
        ready.set(j);
        source[j] = id;
      };
      for (unsigned d = 0; d < 4; ++d) {
        if (c.phase == SupplyPhase::partition && g != d)
          continue;
        if (phase < 8 && (!columns || g == d)) {
          if (s.hold[d])
            request(2 * s.producer[d], d);
          else
            ++expected;
        }
        for (unsigned col = (phase / 8) * 2; col < (phase / 8) * 2 + 2 && col + 4 < t.bases.size();
             ++col) {
          const unsigned lane = s.first_lane ^ (col & 1);
          if (columns && g != 4 + lane)
            continue;
          const auto i = d * 2 + lane;
          if (c.phase == SupplyPhase::masked &&
              !(s.pending[s.offset[4 + col] * 8 + row] & (1u << i)))
            continue;
          request(2 * i + 1, 4 + col);
        }
      }
      check(expected, "empty active phase");
      const bool partial = ready.count() != expected;
      ++s.stalled[g];
      if (partial && (c.phase != SupplyPhase::masked || !ready.any())) {
        ++metrics.wait;
        metrics.held += ready.count();
        continue;
      }
      // A physical read can be shared across groups only for the same B row.
      bool conflict = false;
      for (unsigned j = 0; j < 16; ++j)
        if (ready[j]) {
          const auto& old = claimed[bank(source[j])];
          conflict |= old && *old != source[j];
        }
      if (conflict) {
        ++metrics.conflict;
        m.bank_wait += ready.count();
        continue;
      }
      check(!(selected & ready).any(), "two groups selected one worker port");
      for (unsigned j = 0; j < 16; ++j)
        if (ready[j]) {
          const auto n = bank(source[j]);
          m.cost.bank_choices += !claimed[n];
          claimed[n] = source[j];
        }
      selected |= ready;
      if (partial)
        ++metrics.partial;
      else {
        ++phase;
        ++metrics.steps;
        metrics.recoveries += s.stalled[g] > 1;
        metrics.longest = std::max(metrics.longest, s.stalled[g] - 1);
        s.stalled[g]    = 0;
      }
    }
    return selected;
  }
  // Per bank, four partition-local 4:1 tournaments feed one 4:1 final.
  // All eligible B heads compare against the winner, including local losers.
  void serve_tree() {
    // Drain the old register before arbitration. The previous capture
    // reserved a tag credit in serial mode. The panel port never stalls.
    if (c.b_registered())
      for (auto& w : workers) {
        auto& d = *w.ep.direct;
        if (!d.transfer)
          continue;
        const auto& r = *d.transfer;
        w.operands.deposit_b(8u * r.route, r.serial, r.address, r.data.data());
        if (c.b_return == BReturn::serial)
          check(d.tags.send(r.route), "lost serial B tag");
        d.transfer.reset();
      }
    if (c.grant_register) {
      deliver(delayed);
      delayed = {};
    }
    constexpr unsigned empty = 16;
    struct Head {
      std::size_t   id{};
      std::uint64_t age{};
      unsigned      rank{};
    };
    std::array<Head, 16>                    heads{};
    std::array<std::array<unsigned, 16>, 8> contenders;
    for (auto& inputs : contenders)
      inputs.fill(empty);
    std::bitset<16> eligible;
    for (unsigned j = 0; j < 16; ++j) {
      if (c.age_bits) {
        for (auto& age : ages[j])
          if (age < ((1u << c.age_bits) - 1u)) {
            ++age;
            ++m.cost.age_updates;
          }
      }
      arrive(j);
      if (c.age_bits)
        ages[j].resize(times[j].size(), 0);
      auto& link = j % 2 ? workers[j / 2].b : workers[j / 2].a;
      if (!link.reads.available())
        continue;
      if (c.feed != BlockFeed::whole) {
        const auto id = link.reads.peek().address / 32;
        if (!stages.at(id / 256)->readable(id % 256 / 8)) {
          ++m.stripes.source_wait;
          continue;
        }
      }
      const bool frozen =
          j % 2 && c.b_return == BReturn::gated && workers[j / 2].ep.paused(stats.cycles);
      if (frozen || response_free(j) < 8) {
        m.direct.gated_wait += frozen && response_free(j) >= 8;
        ++m.capacity.sink_wait[j % 2];
        ++m.sink_wait;
        if (j < 2)
          ++m.slow_wait;
        continue;
      }
      if (j % 2 && c.b_bank_rows) {
        auto& bank = *workers[j / 2].ep.direct->banks[(link.reads.peek().tag >> 3) & 1];
        if (bank.full()) {
          bank.blocked();
          ++m.capacity.sink_wait[1];
          ++m.sink_wait;
          if (j < 2)
            ++m.slow_wait;
          continue;
        }
      }
      auto& h = heads[j];
      h.id    = link.reads.peek().address / 32;
      eligible.set(j);
      if (c.phase != SupplyPhase::dynamic || c.group_b())
        continue;
      h.age = stats.cycles - times[j].front();
      if (c.age_bits) {
        auto cap = (1u << c.age_bits) - 1u;
        m.cost.age_clipped += h.age > cap;
        check(ages[j].front() == std::min<std::uint64_t>(h.age, cap), "wrong bounded priority");
        h.age = ages[j].front();
      }
      h.rank                    = (j + 16 - stats.cycles % 16) % 16;
      contenders[bank(h.id)][j] = j;
    }
    auto select = [&](unsigned x, unsigned y) {
      if (x == empty)
        return y;
      if (y == empty)
        return x;
      ++m.cost.comparisons;
      return heads[x].age != heads[y].age ? (heads[x].age > heads[y].age ? x : y)
                                          : (heads[x].rank < heads[y].rank ? x : y);
    };
    auto reduce = [&](const unsigned* group) {
      return select(select(group[0], group[1]), select(group[2], group[3]));
    };
    std::array<unsigned, 8> winner{};
    if (c.group_b()) {
      // A bypasses this path. Each worker parity consumes identical, ordered
      // B rows across four partitions. A grant transfers all four or none.
      winner.fill(empty);
      for (unsigned k = 0; k < 2; ++k) {
        const unsigned first = 1 + 2 * static_cast<unsigned>((stats.cycles + k) % 2);
        const auto     group = std::bitset<16>(0x1111u << first);
        const auto     ready = (eligible & group).count();
        if (ready != 4) {
          m.stripes.cast_held += ready;
          eligible &= ~group;
          continue;
        }
        const auto id = heads[first].id;
        for (unsigned j = first + 4; j < 16; j += 4)
          check(heads[j].id == id, "divergent B multicast heads");
        auto& owner = winner[bank(id)];
        if (owner == empty) {
          owner = first;
          ++m.cost.bank_choices;
        }
      }
    } else if (c.phase != SupplyPhase::dynamic)
      eligible = phase_select(eligible);
    else
      for (unsigned n = 0; n < 8; ++n) {
        std::array<unsigned, 4> part;
        for (unsigned g = 0; g < 4; ++g)
          part[g] = reduce(&contenders[n][4 * g]);
        winner[n] = reduce(part.data());
        m.cost.bank_choices += winner[n] != empty;
      }
    Grants   next;
    unsigned reserved = 0;
    for (unsigned j = 0; j < 16; ++j)
      if (eligible[j]) {
        auto id   = heads[j].id;
        auto best = winner[bank(id)];
        check(c.phase != SupplyPhase::dynamic || best != empty, "missing block winner");
        if (c.phase == SupplyPhase::dynamic && best != j && (!(j % 2) || id != heads[best].id)) {
          ++m.bank_wait;
          continue;
        }
        auto&      link  = j % 2 ? workers[j / 2].b : workers[j / 2].a;
        auto&      q     = link.reads;
        const auto first = q.peek();
        check(!(first.tag % 8), "unaligned return tag");
        for (unsigned k = 0; k < 8; ++k) {
          MemoryRequest r;
          check(q.receive(r) && r.tag == first.tag + k, "nonconsecutive packed line");
        }
        next[j] = Grant{id, first.instruction, first.tag};
        grant(j);
        ++reserved;
        check(response_free(j) >= 8, "unreserved FIFO grant");
        m.peak_reserved = std::max(m.peak_reserved, response_used(j) + 8);
      }
    if (c.grant_register) {
      delayed = next;
      m.cost.delayed_rows += reserved;
      m.cost.peak_delayed = std::max<std::uint64_t>(m.cost.peak_delayed, reserved);
    } else
      deliver(next);
    std::uint64_t total = 0;
    for (unsigned j = 0; j < 16; ++j) {
      auto  used = response_used(j) / 8 + delayed[j].has_value();
      auto& peak = m.capacity.credit_peak[j % 2];
      peak       = std::max<std::uint64_t>(peak, used);
      total += used;
    }
    m.cost.peak_reserved_lines = std::max(m.cost.peak_reserved_lines, total);
  }
  // Scores are computed solely from committed FIFO heads. A 16-cycle
  // age override prevents younger broadcasts from starving older lines.
  void serve_lines() {
    std::array<unsigned, 16> order;
    for (unsigned k = 0; k < 16; ++k) {
      arrive(k);
      order[k] = (stats.cycles + k) % 16;
    }
    if (c.arbitration != BlockArbitration::rotate) {
      using Key = std::pair<unsigned, std::uint64_t>;
      std::array<Key, 16> priority{};
      for (unsigned j = 0; j < 16; ++j) {
        if (times[j].empty())
          continue;
        const auto age = stats.cycles - times[j].front();
        priority[j]    = {age >= 16 ? 9u : 1u, age};
        if (c.arbitration == BlockArbitration::multicast && j % 2 && age < 16) {
          auto& link = workers[j / 2].b;
          if (link.read_results.free() < 8)
            continue;
          for (unsigned k = 1; k < 16; k += 2) {
            auto& other = workers[k / 2].b;
            if (k != j && !times[k].empty() && other.read_results.free() >= 8 &&
                link.reads.peek().address == other.reads.peek().address)
              ++priority[j].first;
          }
        }
      }
      std::stable_sort(order.begin(), order.end(),
                       [&](auto a, auto b) { return priority[a] > priority[b]; });
    }
    for (auto j : order)
      line(j);
  }
  void serve() {
    check(m.fill % 8 == 0, "partial fill burst");
    if (c.merged) {
      for (unsigned k = 0; k < 8; ++k)
        bundle((stats.cycles + k) % 8);
    } else if (c.arbitration == BlockArbitration::bank_tree)
      serve_tree();
    else
      serve_lines();
    m.peak_source     = std::max(m.peak_source, reads[0] + reads[1]);
    m.peak_fill       = std::max(m.peak_fill, writes.count());
    m.peak_copy_lines = std::max(m.peak_copy_lines, (served[0].words + served[1].words) / 8);
    for (unsigned b = 0; b < 2; ++b) {
      arrivals[b].commit(m.arrivals[b]);
      served[b].commit(m.served[b]);
      m.reads[b] += reads[b];
      m.peak_reads[b] = std::max(m.peak_reads[b], reads[b]);
    }
    if (!c.merged)
      for (auto& t : stages)
        if (t && !t->remaining) {
          for (auto mask : t->stripes.pending)
            check(!mask, "missing B receiver");
          if (c.trace_stripes) {
            auto&      x        = m.stripes;
            const auto duration = stats.cycles - t->start;
            check(t->loaded() && t->dispatched <= t->grant && t->ready <= t->grant &&
                      t->grant <= stats.cycles,
                  "incomplete source lease");
            ++x.blocks;
            x.lease += duration;
            x.minimum = std::min(x.minimum, duration);
            x.maximum = std::max(x.maximum, duration);
            x.over32 += duration > 32;
            x.dispatch += t->dispatched - t->start;
            x.first_ready += t->ready - t->start;
            x.loaded += t->filled - t->start;
            x.grant += t->grant - t->start;
            x.early_dispatch += t->dispatched <= t->filled;
            x.early_grant += t->grant <= t->filled;
          }
          t.reset();
        }
  }
};
}
