#pragma once
#include <bitset>
#include <tcmodel/cmodel/cooperative_mma.hpp>
#include "operand_study.hpp"

namespace tcmodel::detail {
// Per-partition arbitration for the existing physical copies. Each 32 B
// grant authorizes either one complete root or an entire FIFO response row.
class LocalAPorts {
  struct Bank {
    unsigned reads{}, writes{};
  };
  std::array<Bank, 64> banks{};
  std::bitset<64>      read_lines, written_lines;
  std::bitset<8>       written_rows;
  // Three slots, each containing eight 256-bit rows. These are the only
  // A data in register mode. The serial is a simulation assertion only.
  using Row = std::array<Fp16Bits, 16>;
  struct RegisterFile {
    std::array<Row, 24>           data{};
    std::array<std::uint64_t, 3>  serial{};
    std::array<std::bitset<8>, 3> valid{}, writing{};
  };
  std::unique_ptr<RegisterFile> file;
  FabricCostStats*              cost{};
  std::size_t index(std::size_t slot, std::size_t row) const {
    // Group by broadcast root, then select the lower/upper half of a slot.
    if (cfg.map == LocalAMap::row4)
      return (row % 4) * 6 + 2 * slot + row / 4;
    return row * 3 + slot;
  }
  LocalAConfig  cfg;
  LocalAStats*  stats{};
  std::uint64_t cycle{};
  bool          alias{};
  std::size_t bank(std::size_t line) const {
    auto row = line % 8, slot = line / 8;
    switch (cfg.map) {
      case LocalAMap::row4:
        return row % 4;
      case LocalAMap::row8:
        return row;
      case LocalAMap::skew8:
        return (row + 3 * slot) % 8;
      case LocalAMap::slot4:
        return 4 * slot + row % 4;
      case LocalAMap::slot8:
        return line;
      case LocalAMap::ideal:
        return row;
      default:
        throw std::logic_error("local A ports disabled");
    }
  }

 public:
  void reset() { file.reset(); }
  void allocate(std::size_t slot, std::uint64_t serial) {
    if (!file)
      file = std::make_unique<RegisterFile>();
    if (file->writing.at(slot).any())
      throw std::logic_error("recycled active local A writer");
    file->serial[slot] = serial;
    file->valid[slot].reset();
  }
  bool valid(const RetainedA& a, std::size_t row) const {
    if (!file || file->serial.at(a.slot) != a.serial)
      throw std::logic_error("stale A slot");
    return file->valid[a.slot].test(row);
  }
  const Row& select(const RetainedA& a, std::size_t root, std::size_t row) {
    if (root != row % 4 || !valid(a, row) || !read_lines.test(a.slot * 8 + row))
      throw std::logic_error("invalid local A register read");
    ++cost->reg_reads;
    return file->data.at(index(a.slot, row));
  }
  void store(const RetainedA& a, std::size_t row, const Row& values) {
    if (valid(a, row) || file->writing[a.slot].test(row) || !written_lines.test(a.slot * 8 + row))
      throw std::logic_error("invalid local A register write");
    auto& reg = file->data.at(index(a.slot, row));
    for (unsigned k = 0; k < 16; ++k)
      cost->bit_flips += std::popcount(static_cast<unsigned>(reg[k] ^ values[k]));
    reg = values;
    file->writing[a.slot].set(row);
    ++cost->reg_writes;
  }
  void begin(LocalAConfig config, LocalAStats& m, FabricCostStats& activity, std::uint64_t now) {
    cost  = &activity;
    cfg   = config;
    stats = &m;
    cycle = now;
    banks = {};
    read_lines.reset();
    written_lines.reset();
    written_rows.reset();
    alias = false;
  }
  bool read(const RetainedA& a, std::size_t row) {
    auto line = 8 * a.slot + row;
    if (read_lines.test(line)) {
      ++stats->broadcasts;
      return true;
    }
    auto& b = banks.at(bank(line));
    if (cfg.map != LocalAMap::ideal &&
        (b.reads >= cfg.read_ports || (cfg.shared_port && b.writes))) {
      ++stats->read_wait;
      stats->rw_wait += cfg.shared_port && b.writes;
      return false;
    }
    read_lines.set(line);
    ++stats->reads;
    stats->peak_bank_reads = std::max<std::uint64_t>(stats->peak_bank_reads, ++b.reads);
    return true;
  }
  bool can_write(const RetainedA& a, std::size_t row) const {
    const auto& b = banks.at(bank(8 * a.slot + row));
    return !b.writes && !(cfg.shared_port && b.reads);
  }
  bool write(const RetainedA& a, std::size_t row) {
    auto  line = 8 * a.slot + row;
    auto& b    = banks.at(bank(line));
    if (cfg.map != LocalAMap::ideal && (b.writes || (cfg.shared_port && b.reads))) {
      ++stats->write_wait;
      stats->rw_wait += cfg.shared_port && b.reads;
      return false;
    }
    if (written_lines.test(line) || read_lines.test(line))
      throw std::logic_error("premature local A reuse");
    written_lines.set(line);
    alias |= written_rows.test(row);
    written_rows.set(row);
    ++stats->writes;
    stats->peak_bank_writes = std::max<std::uint64_t>(stats->peak_bank_writes, ++b.writes);
    return true;
  }
  void finish() const {
    if (file)
      for (unsigned slot = 0; slot < 3; ++slot) {
        file->valid[slot] |= file->writing[slot];
        file->writing[slot].reset();
      }
    if (alias) {
      ++stats->same_row_writes;
      stats->first_alias = std::min(stats->first_alias, cycle);
    }
    stats->peak_reads  = std::max(stats->peak_reads, read_lines.count());
    stats->peak_writes = std::max(stats->peak_writes, written_lines.count());
  }
};
}
