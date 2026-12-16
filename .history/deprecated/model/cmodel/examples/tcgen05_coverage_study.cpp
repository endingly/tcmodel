#include <iostream>
#include "tcgen05_stream.hpp"
using namespace tcmodel;
using namespace tcmodel::study;

int sc_main(int argc, char** argv) {
  try {
    check(argc == 14,
          "tcgen05_coverage_study wide|sw32|k0|sw32wide smem_KiB 1r1w|1rw "
          "M0 N0 M1 N1 steps count shift none|empty|peer words partition");
    const std::string profile = argv[1], ports = argv[3], mode = argv[11];
    auto              arg = [&](int i) {
      return std::stoul(argv[i]);
    };
    const std::array<Shape, 2> shape{{{arg(4), arg(5), 16}, {arg(6), arg(7), 16}}};
    const auto steps = arg(8), count = arg(9), shift = arg(10), words = arg(12), part = arg(13);
    check((profile == "wide" || profile == "sw32" || profile == "k0" || profile == "sw32wide") &&
              (arg(2) == 228 || arg(2) == 256) && (ports == "1r1w" || ports == "1rw") &&
              is_tcgen05_fp16(shape[0]) && is_tcgen05_fp16(shape[1]) && steps && steps <= 32 &&
              count && count <= 128 && count % steps == 0 && shift <= 8192 &&
              (mode == "none" || mode == "empty" || mode == "peer") &&
              (mode == "peer" || words == 0) && words <= 32 && part < 4,
          "invalid coverage settings");
    auto c     = dual_config(ports == "1rw" ? BankPortMode::shared : BankPortMode::separate);
    c.pack_m64 = c.early_schedule = c.segment_chain = c.late_handoff = true;
    c.shared.capacity                                                = arg(2) * 1024;
    if (profile != "wide") {
      const Fp16SmemLayout layout{
          {SmemMajor::k, profile == "k0" ? SmemSwizzle::none : SmemSwizzle::sw32}};
      c.smem_operands         = MmaPipelineConfig::SmemOperands{layout, layout};
      c.hierarchy.frames      = 35;
      c.shared.read_bandwidth = profile == "sw32wide" ? 32 : 16;
    }
    DualBench                  bench(c, TmemSharing::capped, mode != "none");
    std::optional<TmemPeer>    peer;
    std::optional<PeerTraffic> traffic;
    if (mode == "peer") {
      peer.emplace(bench.dut.peer_memory(), part, words, 32, 0, 8, 0, 2);
      traffic.emplace(PeerTraffic{*peer, {}, {}});
    }
    std::array<Stream, 2> streams;
    for (unsigned i = 0; i < 2; ++i)
      streams[i].prepare(shape[i], i, steps > 1, steps);
    const auto larger = shape[0].m * shape[0].n >= shape[1].m * shape[1].n ? 0 : 1;
    run(bench, streams, shape[larger], count, shift, 0, traffic ? &*traffic : nullptr);
    const auto& mem      = bench.dut.tensor_memory(0);
    const auto  physical = mem.partitions[part].statistics();
    check(mem.peak_bytes() <= TmemGeometry::bytes &&
              physical.client_reads.size() == (mode == "none" ? 2 : 3),
          "TMEM budget");
    std::cout
        << "profile,smem_kib,ports,m0,n0,m1,n1,steps,count,shift,mode,words,part,"
           "frames,ab,peak_pool,peer_reads,peer_writes,peer_wait,client,first_accept,begin,end,"
           "products,retired,reads,conflicts,missing,operand_wait,bank_wait,capacity_wait,"
           "arb_wait,chain_wait,root_full,wait_c,staged,handed,p99,peak_ab,peak_tmem\n";
    for (unsigned i = 0; i < 2; ++i) {
      const auto& s = streams[i];
      const auto& a = s.start;
      const auto& b = s.end;
      check(physical.client_reads[i] == s.all.partition_reads[part] &&
                physical.client_writes[i] == s.all.partition_writes[part] &&
                s.all.a_read_words == s.all.tmem_reads && s.all.b_read_words == s.all.tmem_reads &&
                s.all.peak_storage.shared <= bench.dut.smem_bytes_per_client() &&
                s.all.peak_tmem_bytes <= TmemGeometry::bytes / 2,
            "client resource accounting");
      unsigned staged = 0, handed = 0;
      for (auto j = a.retired; j < b.retired; ++j) {
        const auto& t = s.all.timings.at(j);
        check(t.retired >= a.cycles && t.retired < b.cycles &&
                  t.dp_count == shape[i].m * shape[i].n && t.last_write < t.all_acks &&
                  t.all_acks < t.retired,
              "bad retirement");
        staged += t.staged_blocks != 0;
        handed += t.handoff;
      }
      for (int j = 1; j < argc; ++j)
        std::cout << argv[j] << ',';
      std::cout << c.hierarchy.frames << ',' << c.shared.read_bandwidth << ',' << mem.peak_bytes()
                << ',';
      if (traffic) {
        const auto& x = traffic->start;
        const auto& y = traffic->end;
        std::cout << y.client_reads[2] - x.client_reads[2] << ','
                  << y.client_writes[2] - x.client_writes[2] << ','
                  << y.client_wait[2] - x.client_wait[2] << ',';
      } else
        std::cout << "0,0,0,";
      std::cout << i << ',' << s.all.timings.front().accepted << ',' << a.cycles << ',' << b.cycles
                << ',' << b.useful_products - a.useful_products << ',' << b.retired - a.retired
                << ',' << b.shared_read_words - a.shared_read_words << ','
                << b.bank_conflicts - a.bank_conflicts << ','
                << b.operand_root_missing - a.operand_root_missing << ','
                << b.operand_wait_stalls - a.operand_wait_stalls << ','
                << b.tmem_mma_wait - a.tmem_mma_wait << ','
                << b.column_capacity_wait - a.column_capacity_wait << ','
                << b.column_arb_wait - a.column_arb_wait << ','
                << b.tmem_chain_wait - a.tmem_chain_wait << ','
                << b.root_table_full - a.root_table_full << ',' << b.root_wait_c - a.root_wait_c
                << ',' << staged << ',' << handed << ',' << s.p99() << ','
                << s.all.peak_storage.shared << ',' << s.all.peak_tmem_bytes << '\n';
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
