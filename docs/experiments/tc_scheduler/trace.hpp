#pragma once
// 仅注入隔离构建。按通道分栏，避免不同 SystemC 进程的可交换执行顺序影响结果。
#include <fstream>
#include <tcmodel/cmodel/fp16_sm.hpp>

struct EdgeRecorder {
  using Request  = tcmodel::MemoryRequest;
  using Response = tcmodel::MemoryResponse;

  template <typename T>
  struct Probe {
    tcmodel::PipelineChannel<T>* channel{};
    std::vector<T>               words;
    void arm(sc_core::sc_interface* port) {
      channel = &dynamic_cast<tcmodel::PipelineChannel<T>&>(*port);
      if constexpr (std::is_same_v<T, Request>)
        channel->record_send = &words;
      else
        channel->record_receive = &words;
    }
    void drain(std::vector<std::uint32_t>& data) {
      // 测试台故障注入在两个时钟沿之间操作 FIFO，不能算作 MMA 的握手。
      channel->record_send = channel->record_receive = nullptr;
      data.push_back(static_cast<std::uint32_t>(words.size()));
      for (auto& w : words) {
        if (w.tag > UINT32_MAX || w.address > UINT32_MAX)
          throw std::overflow_error("probe transaction");
        data.push_back(static_cast<std::uint32_t>(w.tag));
        data.push_back(static_cast<std::uint32_t>(w.address));
        data.push_back(w.value);
      }
      words.clear();
    }
  };
  Probe<Request>             ab, c[4], d[4];
  Probe<Response>            ab_data, c_data[4], ack[4];
  unsigned                   job{}, cycle{};
  std::ofstream              log;
  std::vector<std::uint32_t> data;

  void begin() {
    ++job;
    cycle = 0;
    log   = std::ofstream(std::to_string(job) + ".bin", std::ios::binary);
    log.exceptions(std::ios::failbit | std::ios::badbit);
  }

  void before(tcmodel::BankedMemory& sm, tcmodel::TensorMemory& tm, bool reset, bool iv, bool ir,
              bool ov, bool ready, unsigned pause, std::uint64_t input, std::uint64_t output) {
    if (!job)
      return;
    data = {0,
            cycle++,
            reset,
            iv,
            ir,
            ov,
            ready,
            pause,
            std::uint32_t(input),
            std::uint32_t(input >> 32),
            std::uint32_t(output),
            std::uint32_t(output >> 32)};
    ab.arm(sm.reads[0].get_interface());
    ab_data.arm(sm.read_results[0].get_interface());
    for (unsigned p = 0; p < 4; ++p) {
      auto& port = tm.partitions[p].ports[0];
      c[p].arm(&port.reads);
      d[p].arm(&port.writes);
      c_data[p].arm(&port.read_results);
      ack[p].arm(&port.write_results);
    }
  }

  void after(const tcmodel::Fp16Sm& sm, bool ir, bool ov) {
    if (!job)
      return;
    const auto s = sm.statistics();
    data.insert(data.end(), {ir, ov, s.smem_words, s.peak_b_pairs, s.slot_wait, s.response_stalls});
    for (auto& p : s.parts)
      data.insert(data.end(), {p.booked, p.issued, p.sent, p.retired, p.c_words, p.d_words,
                               p.ab_wait, p.dependency_wait, p.credit_wait, p.write_wait,
                               p.peak_c_credits, p.peak_c_rows, p.peak_d_credits, p.peak_d_rows});
    ab.drain(data);
    ab_data.drain(data);
    for (unsigned p = 0; p < 4; ++p) {
      c[p].drain(data);
      c_data[p].drain(data);
      d[p].drain(data);
      ack[p].drain(data);
    }
    data[0] = static_cast<std::uint32_t>(data.size());
    log.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(data[0]));
  }
};
