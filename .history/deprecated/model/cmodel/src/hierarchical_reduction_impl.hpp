#pragma once
#include <array>
#include <deque>
#include <memory>
#include <optional>
#include <tcmodel/cmodel/fp32_add_pipeline.hpp>
#include <tcmodel/cmodel/hierarchical_reduction.hpp>
#include <vector>
#include "deferred_cpa.hpp"

namespace tcmodel {
// 帧、根表和 C/D 接口由两条数据通路共用。旧树的私有状态仅在选择配对模式时创建。
struct HierarchicalReduction::Impl {
  struct PairTree;
  static void require(bool condition, const char* message) {
    if (!condition)
      SC_REPORT_FATAL("tcmodel/HierarchicalReduction", message);
  }
  struct Frame {
    LocalFrame                 id;
    bool                       active{};
    std::size_t                granted{};
    std::array<std::size_t, 3> next{};
    // 延迟 CPA 使用第 0 项记录绑定槽，旧树逐级记录未配对的左值。
    std::array<std::optional<std::size_t>, 3> left;
  };
  // 短 K 仅分配控制标签，数值一直留在现有弹性通道。
  struct ShortEntry {
    std::uint64_t sequence{}, generation{};
    std::size_t   slot{}, output{};
    bool          active{};
  };
  struct Owner {
    std::vector<ShortEntry> tags;
    std::size_t             live{};
    std::vector<Frame>      frames;
  };
  // work.final 同时用于根和 D。额外一位跟随实际加法器的输入、在途标记及出口。
  struct Flight {
    MmaWork work;
    bool    to_d;
  };
  struct Result {
    ComputeResult data;
    bool          to_d;
  };
  struct Lane {
    bool                      to_d{};
    std::optional<MmaAddTask> input;
    std::deque<Flight>        flight;
    std::deque<Result>        output;
    std::uint64_t             tag{};
  };
  struct Root {
    MmaAddTask    task;
    std::uint64_t tag{};
    bool          sent{}, ready{};
  };
  struct Write {
    ComputeResult result;
    std::uint64_t tag{}, due{};
    bool          sent{};
  };
  MmaPipelineConfig                 c;
  std::vector<Owner>                owners;
  sc_core::sc_signal<std::uint64_t> state_stalls{"state_stalls"};
  std::vector<detail::FeedbackBank> feedback;
  std::vector<detail::Finalizer>    finalize;
  std::array<std::size_t, 4>        next_pack{};
  sc_core::sc_signal<std::uint64_t> csa_merges{"csa_merges"}, csa_updates{"csa_updates"},
      csa_forwarded{"csa_forwarded"}, feedback_stalls{"feedback_stalls"}, cpa_stalls{"cpa_stalls"},
      cpa_issued{"cpa_issued"};
  std::vector<Lane>                lanes;
  std::vector<std::optional<Root>> roots;
  // 每个 DP 对应一个 1R1W bank，每个 4×2 子块占该 bank 的一项。
  struct ForwardWord {
    std::size_t base;
    Fp32Bits    value;
  };
  std::vector<std::optional<ForwardWord>> forwarded;
  // 共享模式按到达顺序紧排，分 bank 模式每两个相邻槽属于同一 bank。
  std::array<MemoryResponse, 16> c_stage{};
  std::array<std::size_t, 8>     c_count{};
  std::array<std::size_t, 16>    c_written{};  ///< 每 bank 本拍已使用的 C 写口数。
  void record_c_write(std::size_t bank) {
    const auto count = ++c_written[bank];
    require(count <= (c.hierarchy.banked_roots() ? c.root_c_writes : bank_width()), "C 写口超额");
    if (count == 2 && c.hierarchy.banked_roots())
      ++stats.bounded.root_c_second_writes;
  }
  static std::size_t forward_index(const MmaWork& w) {
    const auto n = w.context.shape.n;
    return w.owner * 16 + MmaContext::tile_index(w.index / n, w.index % n);
  }
  struct PendingWrite {
    MmaWork       work;
    std::uint64_t tag, sent_cycle;
  };
  std::vector<std::optional<PendingWrite>> pending;
  std::array<std::deque<Write>, 16>        d_fifo;
  std::array<std::size_t, 4>               next_root{}, next_final{};
  std::array<std::size_t, 4>               first_ready{};
  std::array<std::size_t, 16>              ready_cursor{}, read_cursor{};

  std::size_t                                           next_read{}, next_write{};
  std::uint64_t                                         cycle{}, epoch{};
  MmaStatistics                                         stats;
  sc_core::sc_event                                     changed;
  sc_core::sc_vector<Fp32AddPipeline>                   engines{"add"};
  sc_core::sc_vector<sc_core::sc_signal<bool>>          iv, ir, ov, ready;
  sc_core::sc_vector<sc_core::sc_signal<AddToken>>      input, output;
  sc_core::sc_vector<sc_core::sc_signal<std::uint64_t>> queued{"queued", 4}, paired{"paired", 4},
      issued{"issued", 4}, blocked{"blocked", 4};
  sc_core::sc_signal<std::uint64_t> waiting_c{"waiting_c"}, pending_d{"pending_d"};
  sc_core::sc_signal<std::uint64_t> borrowed{"borrowed"}, accepted{"roots_accepted"},
      finals{"final_issues"};
  sc_core::sc_signal<std::uint64_t> frame_releases{"frame_releases"}, short_live{"short_live"},
      short_grants{"short_grants"}, short_releases{"short_releases"}, short_full{"short_full"},
      root_table_full{"root_table_full"}, root_credit_blocked{"root_credit_blocked"};
  sc_core::sc_signal<std::uint64_t> live_tags{"live_tags"}, ack_conflicts{"ack_conflicts"},
      tag_wait{"tag_wait"}, bank_full{"bank_full"}, bank_return_wait{"bank_return_wait"},
      g3_borrowed{"g3_borrowed"}, write_fifo_full{"write_fifo_full"};

  std::unique_ptr<PairTree> tree;
  explicit Impl(MmaPipelineConfig config);
  ~Impl();
  void clear();
  Frame& frame(const MmaWork& w, std::size_t owner);
  void admit(HierarchicalReduction& h, std::size_t i);
  std::size_t final_lane(std::size_t cluster, std::size_t port) const;
  // bank 由输出所属 DP 固定决定，根值和 C 分别占一个数据阵列。
  std::size_t root_bank(std::size_t owner) const {
    if (c.hierarchy.root_layout == RootLayout::k16_banked)
      return owner;
    return c.dp.fixed_k16() ? 4 * (owner / 2) + owner % 2 : owner / (16 / c.hierarchy.root_banks());
  }
  std::size_t depth() const { return roots.size() / c.hierarchy.root_banks(); }
  std::size_t bank_width() const {
    return c.hierarchy.root_layout == RootLayout::global    ? c.cd_reads()
           : c.hierarchy.root_layout == RootLayout::cluster ? 4
                                                            : 1;
  }

  decltype(roots)::iterator free_root(std::size_t owner);
  void insert_root(decltype(roots)::iterator it, const MmaWork& w, PartialBits value);

  void pack_roots(std::size_t cluster);
  void select_cpa(HierarchicalReduction& h, std::size_t cluster, std::array<bool, 16>& direct);
  void k16_step(HierarchicalReduction& h);
  void deferred_step(HierarchicalReduction& h);

  bool assign(std::size_t cluster, std::size_t id);
  void select_final(std::size_t cluster);
  void collect_c(HierarchicalReduction& h);
  void write_tagged(HierarchicalReduction& h, std::array<bool, 32>& drained);
  void observe(HierarchicalReduction& h);
};
}
