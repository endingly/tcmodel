#include <algorithm>
#include <array>
#include <deque>
#include <iostream>
#include <set>
#include <stdexcept>
#include <tcmodel/cmodel/operand_collector.hpp>
using namespace tcmodel;
namespace {
/** @brief Release 构建也执行的协议断言。 */
void check(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}
/** @brief 检查不同字数及尾块的布局置换、半字位置和 bank 分散性。 */
void layout() {
  for (auto width : {4U, 8U, 16U})
    for (std::size_t words = 1; words <= 512; ++words) {
      std::set<std::size_t> physical;
      for (std::size_t j = 0; j < words; ++j) {
        const auto p = operand_word_index(j, words, width, OperandLayout::xor32);
        check(p < words && physical.insert(p).second, "布局越界或发生别名");
        if (j / 32 == (words / 32) && words % 32)
          check(p == j, "尾块被越界置换");
        check(operand_word_index(j, words, width, OperandLayout::row_major) == j, "行优先布局改变");
        check(operand_element_address(4, 2 * j, 2 * words, width, OperandLayout::xor32) ==
                      4 + 4 * p &&
                  operand_element_address(4, 2 * j + 1, 2 * words, width, OperandLayout::xor32) ==
                      6 + 4 * p,
              "半字位置改变");
      }
    }
  // 逐片生成期望物理顺序，覆盖奇数行长、单元素尾片和非零基址。
  for (auto width : {4U, 8U, 16U})
    for (std::size_t m = 1; m <= 16; ++m)
      for (std::size_t k = 1; k <= 64; ++k) {
        std::size_t next = 12;
        for (std::size_t begin = 0; begin < k; begin += width)
          for (std::size_t row = 0; row < m; ++row)
            for (std::size_t t = begin; t < std::min(k, begin + width); ++t) {
              const auto i = row * k + t;
              check(operand_element_address(12, i, m * k, width, OperandLayout::k_slice, k) == next,
                    "K 分片 A 地址错误");
              check(operand_element_address(12, i, m * k, width, OperandLayout::k_slice) ==
                        12 + 2 * i,
                    "K 分片改变 B 行主序");
              next += 2;
            }
        check(next == 12 + 2 * m * k, "K 分片额外填充");
      }
  std::set<std::size_t> banks;
  for (std::size_t row = 0; row < 8; ++row)
    for (std::size_t k = 0; k < 4; ++k)
      banks.insert(operand_word_index(row * 32 + k, 512, 8, OperandLayout::xor32) % 32);
  check(banks.size() == 32, "跨行访问没有分散至 32 bank");
  bool caught = false;
  try {
    (void)operand_word_index(1, 1, 8, OperandLayout::xor32);
  } catch (const std::invalid_argument&) {
    caught = true;
  }
  check(caught, "非法字索引没有被拒绝");
}
/** @brief 假内存只从已写物理字返回数据，主动加入响应延迟与有限通道。 */
struct Fixture {
  sc_core::sc_signal<bool>                         clk{"clk"}, reset{"reset"};
  PipelineChannel<MmaBatch>                        batches{"batches", 2};
  PipelineChannel<OperandPanelRelease>             releases{"releases", 2};
  PipelineChannel<MemoryRequest>                   ar{"ar", 2}, br{"br", 2};
  PipelineChannel<MemoryResponse>                  av{"av", 2}, bv{"bv", 2};
  sc_core::sc_vector<PipelineChannel<OperandFlit>> af{"af", 2}, bf{"bf", 2};
  MmaPipelineConfig                                config;
  OperandCollector                                 collector;
  std::vector<std::uint32_t>                       memory;
  struct Reply {
    MemoryResponse value;
    std::size_t    due;
    bool           a;
  };
  std::deque<Reply> pending;
  std::size_t       cycle{}, reads{}, flits{};
  bool              drain{true};
  explicit Fixture() : config(make_config()), collector("collector", config), memory(64) {
    collector.clk(clk);
    collector.reset(reset);
    collector.batches(batches);
    collector.panel_releases(releases);
    collector.a_reads(ar);
    collector.b_reads(br);
    collector.a_results(av);
    collector.b_results(bv);
    for (std::size_t i = 0; i < 2; ++i) {
      collector.a_roots[i](af[i]);
      collector.b_roots[i](bf[i]);
    }
    clear();
    initialize(1);
  }
  static MmaPipelineConfig make_config() {
    auto c = MmaPipelineConfig::profile(8);
    c.rows = c.columns = 2;
    return c;
  }
  void edge() {
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(true);
    sc_core::sc_start(1, sc_core::SC_NS);
    clk.write(false);
    sc_core::sc_start(1, sc_core::SC_NS);
  }
  void clear() {
    reset.write(true);
    edge();
    reset.write(false);
    pending.clear();
    cycle = reads = flits = 0;
  }
  void initialize(std::uint64_t seq) {
    std::fill(memory.begin(), memory.end(), 0);
    for (std::size_t i = 0; i < 32; ++i) {
      const auto word = operand_word_index(i / 2, 16, 8, config.operand_layout);
      memory[word] |= static_cast<std::uint32_t>(seq * 256 + i) << ((i % 2) * 16);
      memory[16 + word] |= static_cast<std::uint32_t>(seq * 256 + 128 + i) << ((i % 2) * 16);
    }
  }
  MmaBatch batch(std::size_t ordinal, std::uint64_t generation = 1, std::uint64_t sequence = 1) {
    MmaBatch b;
    b.context.shape    = {4, 4, 8};
    b.context.b        = 64;
    b.context.c        = 128;
    b.context.d        = 192;
    b.context.sequence = sequence;
    b.context.groups = b.context.leaves = b.context.tree_size = 1;
    b.row                                                     = (ordinal / 2) * 2;
    b.column                                                  = (ordinal % 2) * 2;
    b.rows = b.columns = 2;
    b.lanes            = 8;
    b.sequence         = 10 * sequence + ordinal;
    b.panel            = {0, generation};
    b.panel_rows = b.panel_columns = 4;
    b.panel_count                  = 4;
    b.panel_ordinal                = ordinal;
    return b;
  }
  void step() {
    edge();
    ++cycle;
    MemoryRequest request;
    for (bool a : {true, false}) {
      auto& port = a ? ar : br;
      while (port.receive(request)) {
        check(request.address % 4 == 0 && request.address / 4 < memory.size(), "物理读地址无效");
        pending.push_back(
            {{request.tag, request.address, memory[request.address / 4], cycle}, cycle + 3, a});
        ++reads;
      }
    }
    for (auto it = pending.begin(); it != pending.end();) {
      auto& port = it->a ? av : bv;
      if (it->due <= cycle && port.send(it->value))
        it = pending.erase(it);
      else
        ++it;
    }
    if (drain)
      for (bool a : {true, false})
        for (std::size_t root = 0; root < 2; ++root) {
          auto&       port = a ? af[root] : bf[root];
          OperandFlit f;
          if (port.receive(f)) {
            check(f.count == 8 && f.offset == 0, "满宽广播被拆分");
            for (std::size_t k = 0; k < 8; ++k) {
              const auto index = a ? (f.batch.row + root) * 8 + k : k * 4 + f.batch.column + root;
              check(f.values[k] == f.batch.context.sequence * 256 + (a ? 0 : 128) + index,
                    "复用缓存数据串扰或来自错误的读取");
            }
            ++flits;
          }
        }
    const auto s = collector.statistics();
    check(s.peak_operand_data_bytes <= config.operand_data_bytes() &&
              s.peak_operand_panels <= config.operand_panel_count(),
          "缓存物理预算超限");
  }
  void send_group(std::uint64_t generation = 1, std::uint64_t sequence = 1) {
    for (std::size_t i = 0; i < 4; ++i) {
      for (int wait = 0; !batches.free() && wait < 50; ++wait)
        step();
      check(batches.send(batch(i, generation, sequence)), "批次通道超时");
      step();
    }
  }
  void finish(std::uint64_t generation) {
    for (int wait = 0; !releases.available() && wait < 300; ++wait)
      step();
    OperandPanelRelease r;
    check(releases.receive(r) && r.handle == OperandPanelHandle{0, generation},
          "缓存没有恰好释放一次");
    for (int i = 0; i < 8; ++i)
      step();
    check(!releases.available(), "缓存被重复释放");
  }
};
/** @brief 同组四个输出子块只读一份 A/B，阻塞与缓存代次复用不引入重复加载。 */
void panels(const std::string& mode) {
  Fixture f;
  f.drain = mode != "pressure";
  f.send_group();
  if (mode == "pressure") {
    for (int i = 0; i < 60; ++i)
      f.step();
    check(!f.releases.available(), "下游阻塞时提前释放缓存");
    f.drain = true;
  }
  f.finish(1);
  check(f.reads == 32 && f.flits == 16, "四个子块未共享一次内存加载");
  const auto s = f.collector.statistics();
  check(
      s.a_requested_words == 32 && s.b_requested_words == 32 && s.a_reads == 32 && s.b_reads == 32,
      "复用前请求与实际元素加载统计错误");
  if (mode == "stale") {
    sc_core::sc_report_handler::set_actions(sc_core::SC_FATAL, sc_core::SC_THROW);
    f.batches.send(f.batch(0));
    try {
      for (int i = 0; i < 4; ++i)
        f.step();
    } catch (const sc_core::sc_report& e) {
      check(std::string(e.get_msg()).find("代次") != std::string::npos, "旧缓存诊断错误");
      return;
    }
    throw std::runtime_error("旧缓存代次没有被拒绝");
  }
  f.initialize(2);
  f.send_group(2, 2);
  f.finish(2);
  check(f.reads == 64 && f.flits == 32, "缓存代次复用丢失数据");
  if (mode == "reset") {
    f.send_group(3, 2);
    f.clear();
    f.initialize(3);
    f.send_group(1, 3);
    f.finish(1);
    check(f.reads == 32 && f.flits == 16, "复位没有清除缓存和在途关联");
  }
}
}
int sc_main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "layout";
    if (mode == "layout")
      layout();
    else
      panels(mode);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
