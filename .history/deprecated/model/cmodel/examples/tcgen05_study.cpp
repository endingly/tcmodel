#include <iomanip>
#include <iostream>
#include "tcgen05_bench.hpp"
using namespace tcmodel;
using namespace tcmodel::study;
int sc_main(int argc, char** argv) {
  try {
    check(argc >= 5 && argc <= 7,
          "tcgen05_study M N contexts measured_instructions [ab_words [instruction_slots]]");
    Shape shape{std::stoul(argv[1]), std::stoul(argv[2]), 16};
    auto  config       = MmaPipelineConfig::tcgen05_fp16();
    config.contexts    = std::stoul(argv[3]);
    const auto measure = std::stoul(argv[4]);
    check(is_tcgen05_fp16(shape) && measure > 0 && measure <= 4096 && config.contexts <= 64,
          "invalid study parameters");
    if (argc >= 6)
      config.shared.read_bandwidth = std::stoul(argv[5]);
    if (argc >= 7)
      config.instruction_slots = std::stoul(argv[6]);
    check(config.instruction_slots <= 64, "too many instruction slots");
    config.validate();
    const auto [m, n, k]   = shape;
    const std::size_t warm = 8, total = warm + measure + config.instruction_slots;
    Bench             bench(config);
    std::array        requests{request(shape, 1), request(shape, 2)};
    std::array        expected{reference(requests[0]), reference(requests[1])};
    MmaStatistics     start, end;
    std::size_t       accepted = 0, retired = 0;
    bench.input.write(requests[0]);
    for (std::size_t cycle = 0; retired < total; ++cycle) {
      check(cycle < total * (m * n + 1000), "timeout");
      auto event = bench.cycle(accepted < total, true, &expected[retired % 2]);
      if (event.accepted && ++accepted < total)
        bench.input.write(requests[accepted % 2]);
      if (event.retired) {
        ++retired;
        if (retired == warm)
          start = bench.dut.statistics();
        if (retired == warm + measure)
          end = bench.dut.statistics();
      }
    }
    auto st = bench.dut.statistics();
    conservation(st, total, total * m * n, total * m * n);
    const auto  cycles = end.cycles - start.cycles;
    const auto& first  = st.timings.front();
    std::cout << "m,n,k,contexts,ab_words,instruction_slots,measured,warm,tiles,first_issue,first_"
                 "retire,window_cycles,retire_gflops,issue_gflops,peak_instructions,peak_blocks,"
                 "shared_B,tmem_B,payload_B,ab_unique_B,read_a_B,read_b_B,c_words,d_words,"
                 "partition_words_each_dir,tmem_conflicts,alloc_wait_cycles,total_cycles\n"
              << m << ',' << n << ',' << k << ',' << config.contexts << ','
              << config.shared.read_bandwidth << ',' << config.instruction_slots << ',' << measure
              << ',' << warm << ',' << st.instruction_tiles / total << ','
              << first.first_issue - first.accepted << ',' << first.retired - first.accepted << ','
              << cycles << ',' << std::fixed << std::setprecision(4)
              << 3.0 * m * n * k * measure / cycles << ','
              << 3.0 * (end.useful_products - start.useful_products) / cycles << ','
              << st.peak_instructions << ',' << st.peak_contexts << ',' << st.peak_storage.shared
              << ',' << st.peak_tmem_bytes << ',' << st.peak_tmem_payload << ','
              << config.resident_bytes(shape) << ',' << 4 * st.a_read_words / total << ','
              << 4 * st.b_read_words / total << ',' << st.tmem_reads / total << ','
              << st.tmem_writes / total << ',' << st.partition_reads[0] / total << ','
              << st.tmem_conflicts << ',' << st.instruction_tmem_wait << ',' << st.cycles << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
