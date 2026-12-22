#include <tcmodel/fmodel/fmodel.hpp>
#include <tcmodel/fmodel/tc_frontend/descriptor/tc_smem.hpp>

#include <stdexcept>

namespace tcmodel {
namespace {
constexpr std::uint64_t version = 1ULL << 46;

std::uint64_t units(std::size_t bytes) {
  // 表 49 的 matrix-descriptor-encode 只使用字节地址的位 4..17，禁止截断。
  if (bytes >= fp16_smem_bytes || bytes % 16 != 0) {
    throw std::invalid_argument("SMEM descriptor requires 16-byte units in 256 KiB");
  }
  return bytes / 16;
}
}  // namespace

std::uint64_t TcSmemDescriptor::encode() const {
  if (offset > 7 ||
      (swizzle != 0 && swizzle != 1 && swizzle != 2 && swizzle != 4 && swizzle != 6)) {
    throw std::invalid_argument("invalid SMEM pattern offset or swizzle");
  }
  return units(base) | (units(leading) << 16) | (units(stride) << 32) | version |
         (std::uint64_t{offset} << 49) | (std::uint64_t{swizzle} << 61);
}

TcSmemDescriptor TcSmemDescriptor::decode(std::uint64_t raw) {
  const auto bytes = [raw](unsigned pos) {
    return static_cast<std::size_t>(((raw >> pos) & 0x3fff) * 16);
  };
  TcSmemDescriptor desc{bytes(0), bytes(16), bytes(32), static_cast<std::size_t>((raw >> 49) & 7),
                        static_cast<std::size_t>(raw >> 61)};
  // 检查固定值、保留位及 sm_100a 不支持的绝对地址与 lut::b 位。
  if (desc.encode() != raw) {
    throw std::invalid_argument("invalid sm_100a SMEM descriptor bits");
  }
  return desc;
}

TcSmemDescriptor make_sw32(std::size_t base) {
  if (base >= fp16_smem_bytes || base % 256 != 0) {
    throw std::invalid_argument("packed SW32 requires 256-byte aligned SMEM base");
  }
  return {base, 16, 256, 0, 6};
}

std::size_t fp16_sw32_address(const TcSmemDescriptor& desc, std::size_t row, std::size_t k) {
  if (desc != make_sw32(desc.base)) {
    throw std::invalid_argument("expected packed K-major SW32 descriptor");
  }
  if (k >= 16 || row >= (fp16_smem_bytes - desc.base) / 32) {
    throw std::out_of_range("FP16 SW32 coordinate outside SMEM or K16");
  }
  // CuTe Swizzle<1,4,3> 将位 7 异或到位 4，模式在每 8 行重复。
  const auto address = desc.base + 32 * row + 2 * k;
  return address ^ ((address >> 3) & 16);
}
}  // namespace tcmodel
