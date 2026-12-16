#include <iostream>
#include "tcgen05_stream.hpp"
using namespace tcmodel;
using namespace tcmodel::study;

int sc_main(int argc, char** argv) {
  try {
    check(argc == 11 || argc == 12,
          "tcgen05_pressure_study 1r1w|1rw N0 N1 steps count ab_words none|empty|peer words lanes "
          "partition [contexts]");
    const std::string                ports = argv[1], mode = argv[7];
    const std::array<std::size_t, 2> n{std::stoul(argv[2]), std::stoul(argv[3])};
    auto steps = std::stoul(argv[4]), count = std::stoul(argv[5]), ab = std::stoul(argv[6]);
    auto words = std::stoul(argv[8]), lanes = std::stoul(argv[9]), part = std::stoul(argv[10]);
    check((ports == "1rw" || ports == "1r1w") && n[0] >= n[1] && (n[0] == 128 || n[0] == 256) &&
              (n[1] == 128 || n[1] == 256) && steps && steps <= 32 && count && count <= 128 &&
              count % steps == 0 && ab >= 4 && ab <= 32 &&
              (mode == "none" || mode == "empty" || mode == "peer") && (!words || mode == "peer") &&
              words <= 32 && lanes && lanes <= 32 && part < 4,
          "invalid pressure settings");
    const auto contexts = argc == 12 ? std::stoul(argv[11]) : 6;
    check(contexts >= 6 && contexts <= 8, "invalid block contexts");
    auto c           = dual_config(ports == "1rw" ? BankPortMode::shared : BankPortMode::separate);
    c.trace_switches = c.early_schedule = c.segment_chain = c.late_handoff = true;
    c.contexts                                                             = contexts;
    c.shared.read_bandwidth                                                = ab;
    DualBench                  bench(c, TmemSharing::capped, mode != "none");
    std::optional<TmemPeer>    peer;
    std::optional<PeerTraffic> traffic;
    if (mode == "peer") {
      peer.emplace(bench.dut.peer_memory(), part, words, lanes, 0, 8, 0, 2);
      traffic.emplace(PeerTraffic{*peer, {}, {}});
    }
    std::array<Stream, 2> streams;
    for (unsigned i = 0; i < 2; ++i)
      streams[i].prepare({128, n[i], 16}, i, steps > 1, steps);
    run(bench, streams, {128, n[0], 16}, count, 0, 0, traffic ? &*traffic : nullptr, contexts);
    const auto& mem      = bench.dut.tensor_memory(0);
    auto        pool     = mem.peak_bytes();
    auto        physical = mem.partitions[part].statistics();
    check(pool <= 262144 && physical.client_reads.size() == (mode == "none" ? 2 : 3),
          "TMEM budget");
    for (unsigned i = 0; i < 2; ++i)
      check(physical.client_reads[i] == streams[i].all.partition_reads[part] &&
                physical.client_writes[i] == streams[i].all.partition_writes[part],
            "partition counts");
    std::cout
        << "ports,n0,n1,steps,measure,ab,mode,words,lanes,part,contexts,client,begin,end,products,"
           "retired_"
           "count,"
           "ab_reads,operand_wait,bank_wait,lost,max_gap,capacity_wait,chain_wait,root_full,root_"
           "wait_c,"
           "peak_tmem_B,peak_pool_B,p99,peer_reads,peer_writes,peer_wait,peer_lost,peer_max_gap,"
           "sequence,accepted,retire,last_issue,issue,dp_result,cpa,root,c_read,c_due,c_commit,add,"
           "sum,fifo,last_write,visible,all_acks\n";
    for (unsigned i = 0; i < 2; ++i) {
      const auto& s = streams[i];
      const auto& a = s.start;
      const auto& b = s.end;
      check(s.all.a_read_words == s.all.tmem_reads && s.all.b_read_words == s.all.tmem_reads,
            "A/B conservation");
      for (const auto& t : s.all.timings) {
        const auto& q = t.last_output;
        check(q.issue >= t.first_issue && q.issue <= t.last_issue && q.issue < q.dp_result &&
                  q.dp_result < q.cpa && q.cpa < q.root && q.root < q.c_read &&
                  q.c_read < q.c_due && q.c_due <= q.c_commit && q.c_commit < q.add &&
                  q.add < q.sum && q.sum < q.fifo && q.fifo < t.last_write &&
                  t.last_write < t.compute_done && t.compute_done < t.all_acks &&
                  t.all_acks < t.retired,
              "D path order");
        if (t.retired < a.cycles || t.retired >= b.cycles)
          continue;
        std::cout << ports << ',' << n[0] << ',' << n[1] << ',' << steps << ',' << count << ','
                  << ab << ',' << mode << ',' << words << ',' << lanes << ',' << part << ','
                  << contexts << ',' << i << ',' << a.cycles << ',' << b.cycles << ','
                  << b.useful_products - a.useful_products << ',' << b.retired - a.retired << ','
                  << (b.a_read_words - a.a_read_words) + (b.b_read_words - a.b_read_words) << ','
                  << b.operand_wait_stalls - a.operand_wait_stalls << ','
                  << b.tmem_mma_wait - a.tmem_mma_wait << ',' << b.tmem_mma_lost - a.tmem_mma_lost
                  << ',' << s.all.tmem_max_gap << ','
                  << b.column_capacity_wait - a.column_capacity_wait << ','
                  << b.tmem_chain_wait - a.tmem_chain_wait << ','
                  << b.root_table_full - a.root_table_full << ',' << b.root_wait_c - a.root_wait_c
                  << ',' << s.all.peak_tmem_bytes << ',' << pool << ',' << s.p99() << ',';
        if (traffic) {
          const auto& x = traffic->start;
          const auto& y = traffic->end;
          std::cout << y.client_reads[2] - x.client_reads[2] << ','
                    << y.client_writes[2] - x.client_writes[2] << ','
                    << y.client_wait[2] - x.client_wait[2] << ','
                    << y.client_lost[2] - x.client_lost[2] << ',' << physical.client_max_gap[2]
                    << ',';
        } else
          std::cout << "0,0,0,0,0,";
        std::cout << t.sequence << ',' << t.accepted << ',' << t.retired << ',' << t.last_issue
                  << ',' << q.issue << ',' << q.dp_result << ',' << q.cpa << ',' << q.root << ','
                  << q.c_read << ',' << q.c_due << ',' << q.c_commit << ',' << q.add << ',' << q.sum
                  << ',' << q.fifo << ',' << t.last_write << ',' << t.compute_done << ','
                  << t.all_acks << '\n';
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
