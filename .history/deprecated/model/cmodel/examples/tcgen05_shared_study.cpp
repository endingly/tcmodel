#include <iomanip>
#include <iostream>
#include "tcgen05_stream.hpp"
using namespace tcmodel;
using namespace tcmodel::study;
int sc_main(int argc, char** argv) {
  try {
    check(argc >= 9 && argc <= 11,
          "tcgen05_shared_study private|private1|capped|dynamic 1r1w|1rw M N count shift chains "
          "block [base|half|prefetch|prefetch2|prefetch3|both] [tail]");
    std::string mode = argv[1], ports = argv[2];
    check(mode == "private" || mode == "private1" || mode == "capped" || mode == "dynamic",
          "invalid sharing");
    check(ports == "1r1w" || ports == "1rw", "invalid ports");
    auto  sharing = (mode == "private" || mode == "private1") ? TmemSharing::private_pools
                    : mode == "capped"                        ? TmemSharing::capped
                                                              : TmemSharing::dynamic;
    Shape shape{std::stoul(argv[3]), std::stoul(argv[4]), 16};
    auto  measure = std::stoul(argv[5]), shift = std::stoul(argv[6]), chains = std::stoul(argv[7]),
         block = std::stoul(argv[8]);
    check(is_tcgen05_fp16(shape) && measure && measure <= 4096 && shift <= 8192 && block < 128 &&
              (chains == 0 || chains == 1 || chains == 2 || chains == 4),
          "unsupported workload");
    auto config = dual_config(ports == "1rw" ? BankPortMode::shared : BankPortMode::separate);
    if (mode == "private1")
      config.instruction_slots = 1;
    std::string experiment = argc >= 10 ? argv[9] : "base";
    check(experiment == "base" || experiment == "half" || experiment == "prefetch" ||
              experiment == "prefetch2" || experiment == "prefetch3" || experiment == "both",
          "invalid experiment");
    config.pack_m64   = experiment == "half" || experiment == "both";
    const auto charge = tcgen05_columns(shape) / (shape.m == 64 && config.pack_m64 ? 2 : 1);
    check(chains * charge <= 256, "active chains exceed per-client quota");
    config.prefetch_ab = experiment == "prefetch3"                            ? 3
                         : experiment == "prefetch2"                          ? 2
                         : (experiment == "prefetch" || experiment == "both") ? 1
                                                                              : 0;
    if (argc == 11) {
      check(std::string(argv[10]) == "tail", "unknown prefetch trigger");
      config.prefetch_tail = true;
    }
    DualBench             bench(config, sharing);
    std::array<Stream, 2> streams;
    for (unsigned i = 0; i < 2; ++i)
      streams[i].prepare(shape, i, chains);
    run(bench, streams, shape, measure, shift, block);
    auto& a = streams[0];
    auto& b = streams[1];
    check(a.end.cycles == b.end.cycles && a.start.cycles == b.start.cycles, "window mismatch");
    const auto cycles = a.end.cycles - a.start.cycles;
    auto       peak   = bench.dut.tensor_memory(0).peak_bytes();
    if (sharing == TmemSharing::private_pools)
      peak += bench.dut.tensor_memory(1).peak_bytes();
    std::cout << "mode,ports,m,n,measure,shift,chains,block,start,end,cycles,pool_peak_B";
    for (int i = 0; i < 2; ++i)
      for (auto field :
           {"first", "peak_B", "retired", "issue", "retire", "p99", "capacity", "arbitration",
            "chain_wait", "response_wait", "lost", "bank_wait", "max_gap", "reads", "writes",
            "root_wait", "root_stalls", "max_retire_gap"})
        std::cout << ',' << field << i;
    if (argc >= 10)
      for (int i = 0; i < 2; ++i)
        for (auto key : {"low", "high", "issued_prefetch", "hits", "wait", "lead", "early_words",
                         "words_a", "words_b", "ab_peak_B", "collector_B", "first_dp",
                         "first_retire", "instructions", "bank_conflicts", "missing"})
          std::cout << ',' << key << i;
    std::cout << ",combined,min_issue\n"
              << mode << ',' << ports << ',' << shape.m << ',' << shape.n << ',' << measure << ','
              << shift << ',' << chains << ',' << block << ',' << a.start.cycles << ','
              << a.end.cycles << ',' << cycles << ',' << peak;
    double total = 0, lowest = 384;
    for (auto& s : streams) {
      const auto& u     = s.start;
      const auto& v     = s.end;
      auto        issue = 3.0 * (v.useful_products - u.useful_products) / cycles;
      check(issue <= 384, "overissued");
      auto retire = 48.0 * shape.m * shape.n * (v.retired - u.retired) / cycles;
      total += issue;
      lowest            = std::min(lowest, issue);
      std::uint64_t gap = 0;
      for (auto i = u.retired; i < v.retired; ++i)
        gap = std::max(gap, v.timings[i].retired - v.timings[i - 1].retired);
      std::cout << std::fixed << std::setprecision(5) << ',' << s.all.timings.front().accepted
                << ',' << s.all.peak_tmem_bytes << ',' << v.retired - u.retired << ',' << issue
                << ',' << retire << ',' << s.p99() << ','
                << v.column_capacity_wait - u.column_capacity_wait << ','
                << v.column_arb_wait - u.column_arb_wait << ','
                << v.tmem_chain_wait - u.tmem_chain_wait << ','
                << v.response_stalls - u.response_stalls << ',' << v.tmem_mma_lost - u.tmem_mma_lost
                << ',' << v.tmem_mma_wait - u.tmem_mma_wait << ',' << s.all.tmem_max_gap << ','
                << v.tmem_reads - u.tmem_reads << ',' << v.tmem_writes - u.tmem_writes << ','
                << v.root_wait_c - u.root_wait_c << ',' << v.root_stalls - u.root_stalls << ','
                << gap;
    }
    if (argc >= 10)
      for (auto& stream : streams) {
        auto& t = stream.all;
        check(t.prefetch_started * config.prefetch_ab == t.prefetch_hits &&
                  t.prefetch_words == 128 * t.prefetch_hits,
              "prefetch conservation");
        check(t.a_read_words == t.b_read_words && t.a_read_words == stream.sent * shape.m * shape.n,
              "A/B word count");
        auto& timing = t.timings.at(stream.start.retired);
        std::cout << ',' << t.low_allocations << ',' << t.high_allocations << ','
                  << t.prefetch_started << ',' << t.prefetch_hits << ',' << t.prefetch_wait << ','
                  << t.prefetch_lead << ',' << t.prefetch_words << ',' << t.a_read_words << ','
                  << t.b_read_words << ',' << t.peak_storage.shared << ',' << t.operand_data_bytes
                  << ',' << timing.first_issue - timing.accepted << ','
                  << t.timings[0].retired - t.timings[0].accepted << ',' << t.accepted << ','
                  << t.bank_conflicts << ',' << t.operand_root_missing;
      }
    std::cout << ',' << total << ',' << lowest << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
