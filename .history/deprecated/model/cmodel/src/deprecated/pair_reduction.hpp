#pragma once
#include "../hierarchical_reduction_impl.hpp"

namespace tcmodel {
// 旧三级配对树。与延迟 CPA 共用帧和加法器接口，树的 FIFO、配对槽、
// 轮询游标、写回表和观测信号都只属于这条路径。
struct HierarchicalReduction::Impl::PairTree {
  std::size_t output_capacity(std::size_t lane) const {
    return core.c.engine_queue + (lane < base[1] ? core.c.hierarchy.l0_output_extra : 0);
  }
  void record_borrow(std::size_t level, std::size_t groups);
  void record_output(std::size_t lane, bool blocked);
  std::size_t write_count() const;
  std::size_t level_of(std::size_t lane) const {
    return lane < base[1] ? 0 : lane < base[2] ? 1 : lane < base[3] ? 2 : 3;
  }
  explicit PairTree(Impl& shared);
  void clear();
  void step(HierarchicalReduction& h, const std::array<bool, 32>& drained);
  std::size_t final_lane(std::size_t cluster, std::size_t port) const;
  std::size_t borrow_limit(std::size_t groups) const;
  void select_unbanked(std::size_t cluster);
  void write_table(HierarchicalReduction& h, std::array<bool, 32>& drained);
  void observe(HierarchicalReduction& h);
  void trace(sc_core::sc_trace_file* f, const std::string& prefix) const;

 private:
  struct Buffers {
    struct PairStore {
      std::vector<std::optional<MmaArithmetic::Partial>> data;
      std::size_t                                        used{};
      // 一个所有者每级只有一个队首。端口约束在实际访问点检查。
      unsigned ports{};
      void access(unsigned bit, BankPortMode mode) {
        require(!(ports & bit) && (!ports || mode == BankPortMode::separate), "配对 RAM 端口冲突");
        ports |= bit;
      }
    };
    std::array<PairStore, 3> stores;
    struct Tail {
      MmaWork                work;
      MmaArithmetic::Partial payload;  // 独立模式为原始部分和，复用时只保留 L0 槽号。
    };
    std::deque<Tail>                         tails;
    std::deque<bool>                         l0_order;  // 仅记录前往 L1 的结果，true 选独立末项。
    std::array<std::deque<ComputeResult>, 2> fifo;      // L0 使用外部 DP 结果通道
  };

  struct Arbitration {
    std::optional<MmaAddTask> read_stage;  ///< 两拍模式额外的寄存边界，旁路同样保序。
    std::size_t               cursor{}, burst{};
  };
  Impl&                             core;
  std::array<Buffers, 16>           buffers;
  std::vector<Arbitration>          arbiters;
  std::vector<std::optional<Write>> writes;
  std::size_t                       next_cluster{}, next_d{};
  // 仅用于观察第 0 对 DP 的拍初队首和本拍配对采样。
  sc_core::sc_vector<sc_core::sc_signal<std::uint64_t>> head_k{"head_k", 2},
      head_depth{"head_depth", 2}, head_left{"head_left", 2};
  sc_core::sc_signal<std::uint64_t> contenders{"contenders"}, grant{"grant"};
  sc_core::sc_signal<std::uint64_t> entry_busy{"entry_busy"}, output_depth{"output_depth"};

  const std::array<std::size_t, 4> base;
  void forward_tails(std::array<bool, 16>& written);
  unsigned heads(HierarchicalReduction& h, std::size_t lane, std::size_t& start, bool blocked);
  void pair(HierarchicalReduction& h, std::size_t level, std::size_t lane,
            std::array<bool, 16>& direct);
  void route(HierarchicalReduction& h, const std::array<bool, 32>& drained,
             const std::array<bool, 16>& direct, const std::array<bool, 16>& tail_written);
};
}
