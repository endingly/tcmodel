#include <iostream>
#include "tcgen05_stream.hpp"
using namespace tcmodel;
using namespace tcmodel::study;
namespace {
std::int64_t stamp(std::uint64_t n) {
  return n == no_cycle ? -1 : static_cast<std::int64_t>(n);
}
}
int sc_main(int argc, char** argv) {
  try {
    check(argc == 7,
          "tcgen05_switch_study base|ahead|segment|both|late 1r1w|1rw steps count shift block");
    const std::string mode = argv[1], ports = argv[2];
    const auto        steps = std::stoul(argv[3]), count = std::stoul(argv[4]),
               shift = std::stoul(argv[5]), block = std::stoul(argv[6]);
    check((mode == "base" || mode == "ahead" || mode == "segment" || mode == "both" ||
           mode == "late") &&
              (ports == "1r1w" || ports == "1rw") && steps >= 1 && steps <= 32 && count > 0 &&
              count <= 512 && shift <= 8192 && block < 128,
          "invalid arguments");
    auto c           = dual_config(ports == "1rw" ? BankPortMode::shared : BankPortMode::separate);
    c.trace_switches = true;
    c.late_handoff   = mode == "late";
    c.early_schedule = mode == "ahead" || mode == "both" || c.late_handoff;
    c.segment_chain  = mode == "segment" || mode == "both" || c.late_handoff;
    DualBench             bench(c, TmemSharing::capped);
    constexpr Shape       shape{128, 256, 16};
    std::array<Stream, 2> streams;
    for (unsigned i = 0; i < 2; ++i)
      streams[i].prepare(shape, i, steps > 1, steps);
    run(bench, streams, shape, count, shift, block);
    std::cout
        << "mode,ports,steps,measure,shift,block,client,sequence,step,measured,begin,end,products,"
           "retired_count,accepted,first_issue,full_run,last_issue,last_write,visible,backend_ack,"
           "all_acks,retire,first_segment,handoff,staged_at,staged_blocks,prefix_missing,span_"
           "missing,peak_tmem_B,peak_ab_B,capacity_wait,arb_wait,chain_wait,bank_wait,response_"
           "wait,dispatch,first_hole,last_hole,empty_beats,partial_beats,partition_bytes\n";
    for (unsigned i = 0; i < 2; ++i) {
      const auto& s = streams[i];
      const auto& a = s.start;
      const auto& b = s.end;
      check(s.all.tmem_initialized_words * steps == s.all.tmem_writes &&
                s.all.a_read_words == s.all.tmem_reads && s.all.b_read_words == s.all.a_read_words,
            "resident word counts");
      for (const auto& t : s.all.timings) {
        auto measured = t.sequence >= a.retired && t.sequence < b.retired;
        check(t.dp_count == 32768 && t.first_issue <= t.full_run &&
                  t.full_run + 15 <= t.last_issue && t.last_issue < t.last_write &&
                  t.last_write < t.compute_done && t.compute_done < t.backend_ack &&
                  t.backend_ack < t.all_acks && t.all_acks < t.retired,
              "instruction event order");
        auto missing = (t.last_issue - t.first_issue + 1) * 8 - t.dp_count;
        check(t.prefix_missing <= missing && (!t.staged_blocks || t.staged_at < t.accepted),
              "switch accounting");
        if (t.handoff) {
          const auto& prev = s.all.timings.at(t.sequence - 1);
          check(t.sequence % steps && prev.first_segment < t.accepted && t.accepted < prev.retired,
                "segment dependency");
        }
        std::cout << mode << ',' << ports << ',' << steps << ',' << count << ',' << shift << ','
                  << block << ',' << i << ',' << t.sequence << ',' << t.sequence % steps << ','
                  << measured << ',' << a.cycles << ',' << b.cycles << ','
                  << b.useful_products - a.useful_products << ',' << b.retired - a.retired << ','
                  << t.accepted << ',' << t.first_issue << ',' << t.full_run << ',' << t.last_issue
                  << ',' << t.last_write << ',' << t.compute_done << ',' << t.backend_ack << ','
                  << t.all_acks << ',' << t.retired << ',' << stamp(t.first_segment) << ','
                  << t.handoff << ',' << stamp(t.staged_at) << ',' << t.staged_blocks << ','
                  << t.prefix_missing << ',' << missing << ',' << s.all.peak_tmem_bytes << ','
                  << s.all.peak_storage.shared << ','
                  << b.column_capacity_wait - a.column_capacity_wait << ','
                  << b.column_arb_wait - a.column_arb_wait << ','
                  << b.tmem_chain_wait - a.tmem_chain_wait << ','
                  << b.tmem_mma_wait - a.tmem_mma_wait << ','
                  << b.response_stalls - a.response_stalls << ',' << t.first_dispatch << ','
                  << stamp(t.first_hole) << ',' << stamp(t.last_hole) << ',' << t.empty_beats << ','
                  << t.partial_beats << ',' << bench.dut.smem_bytes_per_client() << '\n';
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
