#pragma once
#include <tcmodel/cmodel/banked_memory.hpp>

namespace tcmodel::detail {
/** @brief 一块存储的显式读写请求和响应通道，容量独立且有限。 */
struct MemoryLinks {
  PipelineChannel<MemoryRequest>  reads, writes;
  PipelineChannel<MemoryResponse> read_results, write_results;
  MemoryLinks(const std::string& n, std::size_t depth, std::size_t response_depth = 0,
              std::size_t request_depth = 0)
      : reads((n + "_reads").c_str(), request_depth ? request_depth : depth),
        writes((n + "_writes").c_str(), depth),
        read_results((n + "_read_results").c_str(), response_depth ? response_depth : depth),
        write_results((n + "_write_results").c_str(), depth) {}
  void bind(BankedMemory& m, std::size_t client = 0) {
    m.reads[client](reads);
    m.writes[client](writes);
    m.read_results[client](read_results);
    m.write_results[client](write_results);
  }
};

/** @brief 两种后端共用的帧和预留控制通道。 */
struct FrameLinks {
  PipelineChannel<LocalFrame>    frames, frame_results;
  PipelineChannel<LocalCapacity> capacity;
  PipelineChannel<MmaWork>       reservations, reserved;
  explicit FrameLinks(const std::string& n)
      : frames((n + "_frames").c_str()),
        frame_results((n + "_frame_results").c_str()),
        capacity((n + "_capacity").c_str()),
        reservations((n + "_reservations").c_str()),
        reserved((n + "_reserved").c_str()) {}
};
}
