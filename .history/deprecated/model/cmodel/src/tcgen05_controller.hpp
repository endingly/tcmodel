#pragma once
#include <bitset>
#include <deque>
#include <map>
#include <optional>
#include <tcmodel/cmodel/mma_request_manager.hpp>

namespace tcmodel::detail {
// Whole instructions own the resident operands. Only active 16x8 blocks occupy scheduler slots.
class Tcgen05Controller {
  struct Instruction {
    MmaTiming                         timing;
    TmemAllocation                    allocation;
    TmemLayout                        layout;
    std::size_t                       base{}, dispatched{}, completed{};
    std::uint64_t                     chain{};
    bool                              overwrite{}, intermediate{}, handed{};
    Instruction*                      predecessor{};
    std::array<unsigned, 8>           completed_by_segment{};
    std::map<std::uint64_t, unsigned> issues;  // Optional trace, never read by scheduling logic.
    std::size_t blocks() const { return timing.shape.m * timing.shape.n / 128; }
    bool done() const { return completed == blocks(); }
  };
  struct Chain {
    TmemAllocation allocation;
    Shape          shape;
    std::size_t    next{}, steps{};
    bool           ready{};
  };
  struct Slot {
    Instruction*     parent;
    std::uint64_t    sequence;
    std::bitset<128> written{};
    std::size_t      segment{};
  };
  MmaPipelineConfig config;
  // End insertion and front retirement preserve references to other instructions.
  std::deque<Instruction>          queue;
  std::map<std::uint64_t, Chain>   chains;
  std::vector<std::optional<Slot>> slots;
  std::size_t                      payload{}, shared{};
  bool                             lacks_columns{}, only_columns{};
  struct Lookahead {
    std::size_t   base;
    std::uint64_t cycle;
  };
  std::optional<Lookahead>   lookahead;
  std::optional<Instruction> staged;
  bool can_follow(const MmaRequest&) const;
  void stage(MmaRequestManager&, const MmaRequest&, std::uint64_t);
  void launch(MmaRequestManager&, Instruction&, std::uint64_t);
  std::size_t load_ab(MmaRequestManager&, const MmaRequest&);
  bool legal(const MmaRequest&) const;
  void accept(MmaRequestManager&, const MmaRequest&, std::uint64_t);
  void dispatch(MmaRequestManager&, std::uint64_t);
  void collect(MmaRequestManager&);
  void retire(MmaRequestManager&, std::uint64_t);

 public:
  explicit Tcgen05Controller(MmaPipelineConfig c) : config(c), slots(c.contexts) {}
  MmaStatistics stats;
  void drive(MmaRequestManager&);
  void tick(MmaRequestManager&);
  std::size_t occupied() const;
  std::size_t finished() const;
};
}
