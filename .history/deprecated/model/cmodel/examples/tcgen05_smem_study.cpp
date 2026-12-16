#include <iostream>
#include "tcgen05_stream.hpp"
using namespace tcmodel;
using namespace tcmodel::study;
namespace {
Fp16SmemLayout parse(const std::string& name) {
  for (auto major : {SmemMajor::k, SmemMajor::mn}) {
    const std::string prefix = major == SmemMajor::k ? "k" : "mn";
    for (auto [suffix, mode] : {std::pair{"0", SmemSwizzle::none},
                                {"32", SmemSwizzle::sw32},
                                {"64", SmemSwizzle::sw64},
                                {"128", SmemSwizzle::sw128}})
      if (name == prefix + suffix)
        return {{major, mode}};
  }
  throw std::invalid_argument("invalid FP16 SMEM layout");
}
}
int sc_main(int argc, char** argv) {
  try {
    check(argc == 9 || argc == 10,
          "tcgen05_smem_study A B sorted|perm frames 1r1w|1rw ab steps count [smem_bytes_per_sm]");
    const std::string a = argv[1], b = argv[2], order = argv[3], ports = argv[5];
    const auto frames = std::stoul(argv[4]), ab = std::stoul(argv[6]), steps = std::stoul(argv[7]),
               count = std::stoul(argv[8]);
    check((order == "sorted" || order == "perm") && (ports == "1rw" || ports == "1r1w") &&
              (frames == 34 || frames == 35) && ab >= 8 && ab <= 32 && steps >= 1 && steps <= 32 &&
              count && count <= 128 && count % steps == 0,
          "invalid settings");
    auto c           = dual_config(ports == "1rw" ? BankPortMode::shared : BankPortMode::separate);
    c.early_schedule = c.segment_chain = c.late_handoff = true;
    if (a != "legacy" || b != "legacy")
      c.smem_operands = MmaPipelineConfig::SmemOperands{parse(a), parse(b)};
    c.reorder_b             = order == "perm";
    c.hierarchy.frames      = frames;
    c.shared.read_bandwidth = ab;
    if (argc == 10) {
      const std::string budget = argv[9];
      check(budget.find_first_not_of("0123456789") == std::string::npos, "invalid SMEM bytes");
      c.shared.capacity = std::stoul(budget);
    }
    constexpr Shape shape{128, 256, 16};
    const auto      bytes = c.resident_bytes(shape);
    check(c.shared.capacity / 2 >= bytes, "SMEM partition smaller than one A/B pair");
    DualBench  bench(c, TmemSharing::capped);
    const auto partition = bench.dut.smem_bytes_per_client();
    check(partition * 2 == c.shared.capacity, "SMEM budget mismatch");
    std::array<Stream, 2> streams;
    for (unsigned i = 0; i < 2; ++i)
      streams[i].prepare(shape, i, steps > 1, steps);
    run(bench, streams, shape, count, 0, 0);
    check(bench.dut.tensor_memory(0).peak_bytes() == 262144, "TMEM footprint");
    std::cout << "a,b,order,frames,ports,ab,steps,count,a_bytes,b_bytes,client,begin,end,products,"
                 "retired,reads,conflicts,missing,credit_wait,staged,handed,p99,peak_ab,peak_tmem,"
                 "smem_bytes,partition_bytes\n";
    for (unsigned i = 0; i < 2; ++i) {
      const auto& s = streams[i];
      const auto& x = s.start;
      const auto& y = s.end;
      check(s.all.a_read_words == s.all.tmem_reads && s.all.b_read_words == s.all.tmem_reads &&
                s.all.peak_storage.shared <= partition && s.all.peak_tmem_bytes == 131072,
            "resource accounting");
      unsigned staged = 0, handed = 0;
      for (auto j = x.retired; j < y.retired; ++j) {
        const auto& t = s.all.timings.at(j);
        staged += t.staged_blocks != 0;
        handed += t.handoff;
      }
      const bool fits = bytes * 2 <= partition;
      check(fits || (!staged && !handed), "overlap without capacity");
      check(s.all.peak_storage.shared == bytes * (fits ? 2 : 1), "unexpected A/B residency");
      std::cout << a << ',' << b << ',' << order << ',' << frames << ',' << ports << ',' << ab
                << ',' << steps << ',' << count << ',' << c.resident_a_bytes(shape) << ','
                << bytes - c.resident_a_bytes(shape) << ',' << i << ',' << x.cycles << ','
                << y.cycles << ',' << y.useful_products - x.useful_products << ','
                << y.retired - x.retired << ',' << y.shared_read_words - x.shared_read_words << ','
                << y.bank_conflicts - x.bank_conflicts << ','
                << y.operand_root_missing - x.operand_root_missing << ','
                << y.frame_credit_wait - x.frame_credit_wait << ',' << staged << ',' << handed
                << ',' << s.p99() << ',' << s.all.peak_storage.shared << ','
                << s.all.peak_tmem_bytes << ',' << c.shared.capacity << ',' << partition << '\n';
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
