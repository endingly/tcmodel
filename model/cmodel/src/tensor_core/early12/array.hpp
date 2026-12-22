#pragma once
#include <tcmodel/cmodel/tc_frontend/decoder/tc_decoder.hpp>
#include <tcmodel/cmodel/tensor_core/issue_controller/tc_issue_controller.hpp>
#include "../../resident_fp16.hpp"

namespace tcmodel::resident {
struct ScalePayload;
// 一条 M4N2 流水。仅保存各沿实际使用的中间量；容器宽度不代表寄存器预算。
class Early12Array {
 public:
  static constexpr unsigned latency = 12;
  void reserve(unsigned batch, TcArithmetic mode, bool load, const Vector* a, const Vector* b);
  void advance(const TcIssueAction&, const Line* check_c, Line* d, const ScalePayload* factors,
               unsigned pipe);
  void accept_c(unsigned batch, unsigned lane, Fp32Bits);

 private:
  using U                 = __uint128_t;
  static constexpr U mask = (U{1} << 85) - 1;
  struct Control {
    unsigned     batch;
    TcArithmetic mode;
    bool         load;
  };
  std::optional<Control>                      booked;
  std::array<std::optional<Control>, latency> tokens;
  std::array<Vector, 4>                       raw_a;
  std::array<Vector, 2>                       raw_b;
  bool                                        head{};
#ifdef TCMODEL_TC_MX64
  static constexpr unsigned max_k = 64;
#else
  static constexpr unsigned max_k = 32;
#endif
  using Elements = std::array<DecodedFloat, max_k>;
  std::array<Elements, 4> a;
  std::array<Elements, 2> b;
  struct Flags {
    bool nan{}, pos{}, neg{}, negative_zero{true};
  };
  struct Term {
    unsigned u, v, e;
    bool     negative;
  };
  struct Product {
    std::array<Term, max_k> terms;
    Flags                   flags;
    unsigned                scale_a{127}, scale_b{127};
  };
  struct Fine {
    std::array<U, 32>        aligned;
    std::array<unsigned, 32> bins;
    std::array<bool, 32>     negative;
    unsigned                 top;
    int                      base;
    Flags                    flags;
    unsigned                 scale_sum;
#ifdef TCMODEL_TC_MX64
    std::array<unsigned, 4> block_sums{};  // 每块的两侧尺度编码和
    std::array<unsigned, 4> neg_counts{};
#endif
  };
#ifdef TCMODEL_TC_MX64
  struct Order {
    int      high{}, low{};
    unsigned gap{};
    bool     swap{};
  };
  struct Dual {
    U        high, low;
    unsigned saved, compare_low;
    int      low_base, compare_shift;
    bool     high_sign, low_sign, far;
  };
  std::array<Order, lanes> order3, order4, order5;
  std::array<Dual, lanes>  dual6;
#endif
  template <unsigned N>
  struct Rows {
    std::array<U, N> words;
    int              base;
    Flags            flags;
    int              correction{};
  };
  struct Tail {
    U            root{}, c{};
    bool         sign{}, c_sign{};
    Flags        flags{};
    int          exponent{}, ec{};
    unsigned     root_shift{}, c_shift{};
    std::int64_t integer{};
  };
#ifdef TCMODEL_TC_R78
  // 每个输出点分别保存 S3..S10 的 R78 位权及控制信息。C 与压缩数据复用 Tail。
  struct Rank78 {
    struct Order {
      std::array<unsigned, 4> index;
      std::array<int, 4>      exponent;
    } s3;
    struct Prefix {
      Order              order;
      std::array<int, 4> values;
    } s4, s5;
    struct Insert {
      Prefix             prefix;
      std::array<int, 4> blocks;
      unsigned           rank;
      int                c_base;
    } s6;
    struct Align {
      std::array<int, 6>      base;
      std::array<int, 4>      fine;
      std::array<unsigned, 4> coarse;
    } s7;
    struct Layout {
      std::array<int, 6>      top;
      std::array<unsigned, 6> gap;
    } s9, s10;
    struct Compressed : Layout {
      U carry;
    } s8;
#ifdef TCMODEL_TC_UE4
    // D.2-A：尺度乘法与 85 位主树并行；四块在 S7 后与 D12n 共用状态。
    struct Ue4 {
      struct Predicates {
        bool negative_zero, all_negative;
      };
      struct Decoded : Predicates {
        unsigned ma, mb, ea, eb;
      };
      struct Partial : Predicates {
        unsigned sum, carry, shift;
      };
      struct Factor : Predicates {
        unsigned value, shift;
      };
      std::array<Decoded, 4> s2;
      std::array<Partial, 4> s3;
      std::array<Factor, 4>  s4, s5;
      struct ProductRows {
        unsigned sum, carry, shift;
      };
      struct {
        std::array<ProductRows, 4> rows;
        int                        ab, ac;
        bool                       c_first;
      } s6;
      void prepare(unsigned stage, const Product&);
      void decode(const Product&);
      void multiply_scales();
      void resolve_scales();
      void insert(const Rows<1>&, Tail&);
      void align(Align&, Tail&) const;
    } ue4;
#endif
    void order(const Fine&);
    void candidates();
    void prefix();
    void insert(const Rows<1>&, Tail&);
    void advance(unsigned stage, Tail&);
    void restore(Tail&) const;
  };
  std::array<Rank78, lanes> rank;
#endif
  std::array<Product, lanes>             s1;
  std::array<Fine, lanes>                s2;
  std::array<Rows<16>, lanes>            s3;
  std::array<Rows<2>, lanes>             s4;
  std::array<Rows<1>, lanes>             s5;
  Line                                   returned{}, witness{};
  unsigned                               received{};
  std::array<std::array<Tail, lanes>, 6> tail;  // S6..S11
#ifdef TCMODEL_TC_MX64
  static Dual prepare_pair(const Rows<1>&, Order, Tail&);
  static void merge_pair(const Dual&, Tail&);
#endif
  static Product multiply(const Elements&, const Elements&, TcArithmetic);
  static Fine fine_shift(const Product&, TcArithmetic);
  static Rows<16> align(const Fine&, TcArithmetic);
  static Tail unpack(const Rows<1>&, const Control&, Fp32Bits);
  static void accumulate(Tail&, unsigned stage, TcArithmetic);
  static Fp32Bits finish(const Tail&, TcArithmetic);
};
}
