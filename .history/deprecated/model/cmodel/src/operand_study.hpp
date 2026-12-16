#pragma once
#include <deque>
#include <memory>
#include <optional>
#include <tcmodel/cmodel/mma_types.hpp>
#include <tcmodel/cmodel/pipeline_channel.hpp>
#include <unordered_map>
#include "b_row_bank.hpp"

namespace tcmodel {
struct BDirectStats;
}
namespace tcmodel::detail {
// One 256-byte copy, shared by all panels using this A stripe. Ready
// timestamps enforce registered visibility even between different collectors.
struct RetainedA {
  std::size_t                                slot{};
  std::unique_ptr<std::array<Fp16Bits, 128>> data;  // legacy backing only
  std::array<std::uint64_t, 128>             ready{};
  std::size_t                                users{};
  std::uint64_t                              serial{};
};
struct AbBinding {
  std::shared_ptr<RetainedA> a;
  std::uint64_t              serial{};
  bool                       producer{};
};
struct LineRequest {
  std::uint64_t tag{}, serial{}, generation{};
  std::size_t   a{}, b{};
};
struct LineResponse {
  std::uint64_t            tag{}, serial{}, generation{};
  std::array<Fp16Bits, 96> data{};
};
struct ATap {
  std::uint64_t serial;
  std::size_t   row;
};
class LocalAPorts;
// Diagnostic identities only. Never read by ready/valid or scheduling logic.
struct PanelMonitor {
  std::unordered_map<std::uint64_t, std::array<unsigned, 8>>       uses;
  std::array<std::deque<std::pair<std::uint64_t, std::size_t>>, 2> inlet;
};
// The registered modes capture the actual 32 B before releasing the source.
// Only data, six route bits and valid (optional) belong to the physical budget.
struct BTransfer {
  std::array<std::uint32_t, 8> data;
  std::uint8_t                 route;
  std::uint64_t                serial, cycle;  // Simulation checks only.
  std::size_t                  address;
};
// "writing" is a same-edge port probe, independent of the next transfer.
struct DirectB {
  std::array<std::optional<BRowBank>, 2> banks;
  bool pooled() const { return banks[0].has_value(); }
  std::optional<BTransfer>      transfer;
  PipelineChannel<std::uint8_t> tags;
  BDirectStats&                 stats;
  std::optional<std::uint8_t>   writing;
  DirectB(std::size_t depth, BDirectStats& s) : tags("b_ready_tags", depth), stats(s) {}
};
struct OperandEndpoint {
  std::unique_ptr<DirectB>                     direct;
  std::optional<PanelMonitor>                  monitor;
  bool                                         packed{};
  LocalAPorts*                                 local{};
  PipelineChannel<ATap>                        taps{"a_root_reads", 8};
  bool                                         retained{}, merged{}, slow{};
  std::unordered_map<std::uint64_t, AbBinding> binding;
  PipelineChannel<LineRequest>                 requests{"bundle_requests", 12};
  PipelineChannel<LineResponse>                answers{"bundle_answers", 2};
  PipelineChannel<std::uint64_t>               released{"ab_released", 12};
  // Synthetic independent sink stall, after normal ready/valid registration.
  bool paused(std::uint64_t cycle) const { return slow && cycle % 53 < 11; }
};
}
