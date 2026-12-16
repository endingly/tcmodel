#include <iostream>
#include <stdexcept>
#include <tcmodel/cmodel/tensor_memory.hpp>
using namespace tcmodel;
/** @brief 合成多个生产者对单分区的访问压力，独立的读写区域不构造计算依赖。 */
int sc_main(int argc, char** argv) {
  try {
    if (argc != 6)
      throw std::invalid_argument("tmem_study 流水线数 K bank数 1rw|1r1w lane|linear|xor");
    const auto         pipes = std::stoul(argv[1]), k = std::stoul(argv[2]);
    TensorMemoryConfig c;
    c.banks                 = std::stoul(argv[3]);
    const std::string ports = argv[4], mapping = argv[5];
    if (!pipes || pipes > 12 || k < 1 || k > 64 || (ports != "1rw" && ports != "1r1w") ||
        (mapping != "lane" && mapping != "linear" && mapping != "xor"))
      throw std::invalid_argument("合成流量配置错误");
    c.mode    = ports == "1rw" ? BankPortMode::shared : BankPortMode::separate;
    c.mapping = mapping == "lane"     ? TmemMapping::lane
                : mapping == "linear" ? TmemMapping::linear
                                      : TmemMapping::xor_lane;
    c.validate();
    sc_core::sc_signal<bool> clk, reset;
    TensorMemory             mem("tmem", c, pipes);
    mem.clk(clk);
    mem.reset(reset);
    auto edge = [&] {
      clk = false;
      sc_core::sc_start(1, sc_core::SC_NS);
      clk = true;
      sc_core::sc_start(1, sc_core::SC_NS);
    };
    reset = true;
    edge();
    reset                           = false;
    auto                     h      = mem.allocate(128, 1);
    auto&                    part   = mem.partitions[0];
    constexpr std::size_t    period = 64 * 128;
    std::vector<std::size_t> issued(pipes);
    std::size_t              cycles = 0, reads = 0, writes = 0, blocked = 0;
    while (reads < pipes * period || writes < pipes * period) {
      if (cycles > 500000)
        throw std::runtime_error("TMEM 未排空");
      for (std::size_t i = 0; i < pipes; ++i) {
        auto&          p = part.ports[i];
        MemoryResponse r;
        while (p.read_results.receive(r)) {
          if (r.value)
            throw std::runtime_error("读取被污染");
          ++reads;
        }
        while (p.write_results.receive(r)) {
          if (r.value != r.tag)
            throw std::runtime_error("写确认错误");
          ++writes;
        }
        // 每 K 拍提供一块 16×8。按列遍历，双向同步注入，队列满时源端停顿。
        const auto width = (cycles + 1) * 128 / k - cycles * 128 / k;
        for (std::size_t j = 0; j < width && issued[i] < period; ++j) {
          if (!p.reads.free() || !p.writes.free()) {
            ++blocked;
            break;
          }
          const auto  tag = issued[i]++;
          TmemAddress addr{(i % 2) * 16 + tag % 16, (i / 2) * 8 + (tag / 16) % 8};
          p.reads.send({tag, addr.encode(), 0, h});
          addr.column += 64;
          p.writes.send({tag, addr.encode(), static_cast<std::uint32_t>(tag), h});
        }
      }
      edge();
      ++cycles;
    }
    const auto s = part.statistics();
    if (s.reads != pipes * period || s.writes != s.reads || !part.idle())
      throw std::runtime_error("事务数错误");
    mem.release(h);
    std::cout << "pipelines,k,banks,ports,mapping,cycles,reads,writes,words_per_direction_per_"
                 "cycle,offered_per_direction,conflict_word_cycles,blocked_source_cycles\n"
              << pipes << ',' << k << ',' << c.banks << ',' << ports << ',' << mapping << ','
              << cycles << ',' << s.reads << ',' << s.writes << ','
              << static_cast<double>(s.reads) / cycles << ',' << 128.0 * pipes / k << ','
              << s.bank_conflicts << ',' << blocked << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
