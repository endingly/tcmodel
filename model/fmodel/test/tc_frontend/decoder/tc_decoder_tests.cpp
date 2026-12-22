#include <tcmodel/fmodel/tc_frontend/decoder/tc_decoder.hpp>

#include <source_location>
#include <stdexcept>
#include <string>

namespace {
using namespace tcmodel;
using enum TcDecodeStatus;
using enum TcKind;

void require(bool valid, std::source_location at = std::source_location::current()) {
  if (!valid)
    throw std::runtime_error("tc_decoder line " + std::to_string(at.line()));
}

TcDecodedInstruction verify(const TcInstruction& r, TcDecodeStatus expected,
                            std::source_location at = std::source_location::current()) {
  auto d = decode_tc_instruction(r);
  require(d.status == expected && d.raw == r, at);
  require((d.error != TcDecodeError::none) == (expected == illegal), at);
  if (expected != illegal) {
    require(d.idesc.encode() == r.idesc && d.d.encode() == r.d && d.b.encode() == r.b, at);
    require(r.source == TcSource::ss ? d.a.encode() == r.a : d.tmem_a->encode() == r.a, at);
  }
  return d;
}

// 直接按表 51–53 写入 M128N128 的位编码，独立于编码函数。
struct Vector {
  TcKind        kind;
  std::uint32_t word;
  std::size_t   k;
  TcScale       scale{TcScale::implicit};
};
constexpr Vector vectors[] = {
    {f16, 0x08200010, 16},
    {tf32, 0x08200910, 8},
    {f8f6f4, 0x08201190, 32},                 // e2m3 * e3m2
    {i8, 0x08200428, 32},                     // u8 * s8 + s32, saturate
    {mxf8f6f4, 0x68a014a0, 32, TcScale::x1},  // e5m2 * e2m1, SFA_ID=3 SFB_ID=2
    {mxf4, 0x48a004a0, 64, TcScale::x2},
    {mxf4nvf4, 0x08200480, 64, TcScale::x4},
};

TcInstruction input(Vector v) {
  TcInstruction r{};
  r.a     = make_sw32(0).encode();
  r.b     = make_sw32(4096).encode();
  r.idesc = v.word;
  r.kind  = v.kind;
  r.scale = v.scale;
  if (v.scale != TcScale::implicit) {
    r.disable_count = 0;
    r.scale_a       = 400;
    r.scale_b       = 401;
  }
  return r;
}

void variants() {
  for (auto v : vectors) {
    const bool scaled = v.scale != TcScale::implicit;
    for (bool ws : {false, true}) {
      if (ws && scaled)
        continue;
      for (bool sp : {false, true}) {
        for (auto src : {TcSource::ss, TcSource::ts}) {
          for (auto group : {1U, 2U}) {
            if (ws && group == 2)
              continue;
            auto r   = input(v);
            r.form   = ws ? (sp ? TcMma::ws_sp : TcMma::ws) : (sp ? TcMma::sp : TcMma::mma);
            r.source = src;
            if (src == TcSource::ts)
              r.a = 256;
            r.cta_group = group;
            if (group == 2)
              r.idesc += 1U << 27;  // M256
            if (sp) {
              r.idesc |= 4;
              r.sp_meta = 300;
            }
            r.disable_count = ws || scaled ? 0 : 4 * group;
            if (ws) {
              r.collector       = TcCollector::use;
              r.collector_index = 3;
              r.zero_mask       = 0x0203028301020100ULL;
              r.idesc |= 2U << 30;
            }
            const auto runs = !sp && !ws && v.kind == f16 && src == TcSource::ss && group == 1;
            auto       d    = verify(r, runs ? executable : unsupported);
            require(d.m == 128 * group && d.n == 128 && d.k == v.k * (sp ? 2U : 1U));
            require(d.sp_meta.has_value() == sp && d.zero_mask.has_value() == ws);
            if (scaled)
              require(d.scale_a->column == 400 && d.scale_b->column == 401);
            if (ws)
              require(d.idesc.max_shift == 16 && d.zero_mask->encode() == r.zero_mask);
          }
        }
      }
    }
  }
}

void masks_and_scale() {
  auto r                   = input(vectors[0]);
  r.disable_output_lane[2] = 1;
  verify(r, unsupported);
  r.disable_output_lane[5] = 1;
  verify(r, illegal);
  r               = input(vectors[0]);
  r.scale_input_d = 15;
  verify(r, unsupported);
  r.scale_input_d = 16;
  verify(r, illegal);
  r               = input(vectors[1]);
  r.scale_input_d = 0;
  verify(r, unsupported);
  r               = input(vectors[2]);
  r.scale_input_d = 0;
  verify(r, illegal);
  r           = input(vectors[0]);
  r.zero_mask = 0;
  verify(r, illegal);
  r.form          = TcMma::ws;
  r.disable_count = 0;
  r.idesc         = 0x02100010;
  r.zero_mask     = 16ULL << 56;
  verify(r, unsupported);
  r.zero_mask = 17ULL << 56;
  verify(r, illegal);
  r.zero_mask.reset();
  r.collector_index = 4;
  verify(r, illegal);
  r.collector_index = 1;
  r.form            = TcMma::ws_sp;
  r.sp_meta         = 0;
  r.idesc           = 0x02400014;  // sparse WS N256
  verify(r, illegal);

  r      = input(vectors[4]);
  auto d = verify(r, unsupported);
  require(d.idesc.scale_a_id == 3 && d.idesc.scale_b_id == 2 && d.scale_vectors == 1);
  r.scale = TcScale::x2;
  verify(r, illegal);
  r.scale = TcScale::block32;
  verify(r, unsupported);
  r.scale_b.reset();
  verify(r, illegal);
  r       = input(vectors[5]);
  r.scale = TcScale::implicit;
  require(verify(r, unsupported).scale_vectors == 2);
  r.scale = TcScale::block16;
  verify(r, illegal);
  r       = input(vectors[6]);
  r.scale = TcScale::implicit;
  verify(r, illegal);
  r.scale = TcScale::x2;
  verify(r, illegal);  // UE4M3 block32 仅支持新架构
  r.idesc |= 1U << 23;
  verify(r, unsupported);
  r.scale = TcScale::block16;
  require(verify(r, unsupported).scale_vectors == 4);
  r.idesc |= 2U << 4;
  verify(r, illegal);
}

void shapes_and_addresses() {
  for (auto m : {64U, 128U}) {
    for (auto n = 8U; n <= 256; n += 8) {
      for (bool read : {false, true}) {
        auto r = make_fp16_ss(m, n, 0, 4096, {0, 512 - n}, read);
        auto d = verify(r, executable);
        require(d.m == m && d.n == n && d.k == 16 && d.raw.enable_input_d == read);
        ++r.d;
        verify(r, illegal);
      }
    }
  }
  auto r = input(vectors[0]);
  r.a    = make_sw32(0x3ff00).encode();
  verify(r, illegal);
  r = input(vectors[0]);
  r.a ^= 1ULL << 46;
  verify(r, illegal);
  r = input(vectors[0]);
  r.b &= ~(7ULL << 61);
  verify(r, unsupported);
  r   = input(vectors[0]);
  r.d = 1;
  verify(r, unsupported);
  r.d = 16U << 16;
  verify(r, illegal);
  r.idesc = 0x04200010;
  verify(r, unsupported);
  r.ashift = true;
  verify(r, illegal);
  r.source = TcSource::ts;
  r.a      = r.d;
  verify(r, illegal);
  r.ashift = false;
  verify(r, unsupported);
  r.a = 0;
  verify(r, illegal);
  r.d      = 0;
  r.idesc  = 0x08200010;
  r.ashift = true;
  verify(r, unsupported);
  r.collector = TcCollector::fill;
  verify(r, illegal);
  r.collector = TcCollector::lastuse;
  verify(r, unsupported);
  r.a = 504;
  verify(r, unsupported);
  r.a = 505;
  verify(r, illegal);
  r.a = 1ULL << 32;
  verify(r, illegal);
  r         = input(vectors[0]);
  r.sp_meta = 8;
  verify(r, illegal);
  r.idesc |= 5;
  verify(r, illegal);
  r.form = TcMma::sp;
  verify(r, unsupported);
  r.idesc |= 2;
  require(TcInstructionDescriptor::decode(f16, r.idesc).selector == 3);
  verify(r, illegal);
  r.idesc ^= 2;
  r.sp_meta = 512;
  verify(r, illegal);
  r       = input(vectors[3]);
  r.idesc = 0x080a0020;  // i8 N40
  verify(r, illegal);
  r.idesc = 0x08060020;  // i8 N24
  verify(r, unsupported);
  r.idesc |= 1U << 16;
  verify(r, illegal);
  r = input(vectors[1]);
  r.idesc |= 1U << 15;
  verify(r, illegal);
  r.a = TcSmemDescriptor{0, 128, 1024, 0, 1}.encode();
  verify(r, unsupported);
  r           = input(vectors[4]);
  r.cta_group = 2;
  verify(r, unsupported);
  r.form    = TcMma::sp;
  r.sp_meta = 4;
  r.idesc |= 4;
  verify(r, illegal);
}

void reserved_fields() {
  for (auto pos : {0, 1, 2, 3, 5, 6, 9, 12, 23, 29, 30, 31}) {
    auto r = input(vectors[0]);
    r.idesc ^= 1U << pos;
    verify(r, illegal);
  }
  for (auto pos : {0, 1, 3, 6, 23, 24, 25, 26, 31}) {
    auto r = input(vectors[4]);
    r.idesc ^= 1U << pos;
    verify(r, illegal);
  }
  for (auto pos : {0, 1, 3, 4, 6, 12, 15, 16, 23, 24, 25, 26, 29, 31}) {
    auto r = input(vectors[5]);
    r.idesc ^= 1U << pos;
    verify(r, illegal);
  }
  auto r = input(vectors[0]);
  r.idesc |= 0x80;
  verify(r, unsupported);
  r.idesc |= 0x480;
  verify(r, unsupported);  // BF16
  r.idesc ^= 16;
  verify(r, illegal);  // BF16 不能用 FP16 D
  r.idesc = 0x08200000;
  verify(r, unsupported);
  r.idesc |= 1U << 14;
  require(verify(r, unsupported).idesc.negate_b);
  r.idesc = 0x08200010;
  r.idesc |= 1U << 15;
  verify(r, unsupported);
}
}  // namespace

int main() {
  variants();
  masks_and_scale();
  shapes_and_addresses();
  reserved_fields();
}
