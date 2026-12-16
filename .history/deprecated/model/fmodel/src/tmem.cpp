#include <algorithm>
#include <bit>
#include <stdexcept>
#include <tcmodel/fmodel/tmem.hpp>

namespace tcmodel {
using G = TmemGeometry;
std::uint32_t TmemAddress::encode() const {
  if (lane >= G::lanes || column >= G::columns)
    throw std::out_of_range("TMEM 地址越界");
  return static_cast<std::uint32_t>((lane << 16) | column);
}
TmemAddress TmemAddress::decode(std::uint32_t raw) {
  TmemAddress a{raw >> 16, raw & 0xffff};
  (void)a.encode();
  return a;
}
std::size_t TmemAddress::partition() const {
  return (encode() >> 16) / G::local_lanes;
}
std::size_t TmemAddress::local_lane() const {
  return (encode() >> 16) % G::local_lanes;
}
std::optional<TmemAllocation> TmemAllocator::find(std::size_t columns, bool half) const {
  if (columns < G::granule || columns > G::columns || !std::has_single_bit(columns))
    throw std::invalid_argument("TMEM 连续列数非法");
  std::array<std::size_t, 2> run{};
  for (std::size_t i = 0; i < blocks_.size(); ++i) {
    for (std::size_t side = 0; side < 2; ++side)
      run[side] = blocks_[i][side].generation ? 0 : run[side] + G::granule;
    const bool low = run[0] >= columns, high = run[1] >= columns;
    if (half ? (low || high) : (low && high))
      return TmemAllocation{(i + 1) * G::granule - columns, columns, 0, 0,
                            !half ? TmemLanes::full
                            : low ? TmemLanes::low
                                  : TmemLanes::high};
  }
  return {};
}
bool TmemAllocator::fits(std::size_t columns, bool half) const {
  return find(columns, half).has_value();
}
TmemAllocation TmemAllocator::allocate(std::size_t columns, std::uint64_t owner, bool half) {
  auto candidate = find(columns, half);
  if (!candidate)
    throw std::length_error("TMEM 连续列不足");
  auto h       = *candidate;
  h.owner      = owner;
  h.generation = ++generation_;
  for (std::size_t col = h.base; col < h.base + h.columns; col += G::granule) {
    auto& block = blocks_[col / G::granule];
    if (h.lanes != TmemLanes::high)
      block[0] = h;
    if (h.lanes != TmemLanes::low)
      block[1] = h;
  }
  return h;
}
bool TmemAllocator::valid(TmemAllocation h) const {
  return h.generation && h.base < G::columns &&
         blocks_[h.base / G::granule][h.lanes == TmemLanes::high] == h;
}
void TmemAllocator::release(TmemAllocation h) {
  if (!valid(h))
    throw std::invalid_argument("失效的 TMEM 分配");
  for (std::size_t col = h.base; col < h.base + h.columns; col += G::granule)
    for (auto& part : blocks_[col / G::granule])
      if (part == h)
        part = {};
}
void TmemAllocator::reset() {
  blocks_ = {};
}
std::size_t TmemAllocator::used_columns() const {
  std::size_t count = 0;
  for (auto& block : blocks_)
    if (block[0].generation || block[1].generation)
      count += G::granule;
  return count;
}
std::size_t TmemAllocator::used_bytes() const {
  std::size_t bytes = 0;
  for (auto& block : blocks_)
    for (auto& part : block)
      if (part.generation)
        bytes += G::granule * G::lanes * 2;
  return bytes;
}
TmemAddress TmemLayout::address(TmemAllocation h, std::size_t index) const {
  if (!rows || !columns || first_lane >= G::lanes || rows > G::lanes - first_lane ||
      h.base >= G::columns || h.columns > G::columns - h.base || offset >= h.columns ||
      columns > h.columns - offset || index >= rows * columns)
    throw std::out_of_range("TMEM 矩阵布局越界");
  if (half_lanes && (rows != 64 || (first_lane != 0 && first_lane != 16)))
    throw std::out_of_range("M64 TMEM 半区越界");
  const auto row = index / columns;
  return {first_lane + row + (half_lanes ? row / 16 * 16 : 0), h.base + offset + index % columns};
}
TmemLayout tcgen05_layout(Shape shape, std::size_t first_lane) {
  if (!is_tcgen05_fp16(shape) || (first_lane && !(shape.m == 64 && first_lane == 16)))
    throw std::invalid_argument("tcgen05 TMEM 布局不合法");
  return {first_lane, 0, shape.m, shape.n, shape.m == 64};
}
std::size_t tcgen05_columns(Shape shape) {
  if (!is_tcgen05_fp16(shape))
    throw std::invalid_argument("tcgen05 TMEM 列数不合法");
  return std::bit_ceil(std::max(G::granule, shape.n));
}
TmemLayout tmem_a_layout(Shape s, TmemAllocation h, unsigned version) {
  if (!is_tcgen05_fp16(s) || h.columns != G::granule || version > 1 ||
      (s.m == 64 ? h.lanes != TmemLanes::low && h.lanes != TmemLanes::high
                 : h.lanes != TmemLanes::full))
    throw std::invalid_argument("invalid K16 TMEM A layout");
  return {h.lanes == TmemLanes::high ? 16u : 0u, version * 8, s.m, 8, s.m == 64};
}
std::vector<std::uint32_t> pack_tmem_a(Shape s, std::span<const Fp16Bits> a) {
  if (!is_tcgen05_fp16(s) || a.size() != s.m * 16)
    throw std::invalid_argument("invalid K16 TMEM A input");
  std::vector<std::uint32_t> data(a.size() / 2);
  for (std::size_t i = 0; i < data.size(); ++i)
    data[i] = a[2 * i] | (std::uint32_t{a[2 * i + 1]} << 16);
  return data;
}
void TmemStorage::reset() {
  allocator.reset();
  std::fill(data_.begin(), data_.end(), 0);
}
void TmemStorage::check(TmemAllocation h, TmemAddress a) const {
  if (!allocator.valid(h))
    throw std::invalid_argument("TMEM 句柄代次或所有者错误");
  if (h.lanes != TmemLanes::full && (a.local_lane() >= 16) != (h.lanes == TmemLanes::high))
    throw std::out_of_range("TMEM 访问超过分配半区");
  if (a.lane >= G::lanes || a.column < h.base || a.column >= h.base + h.columns)
    throw std::out_of_range("TMEM 访问超过分配范围");
}
std::uint32_t TmemStorage::read(TmemAllocation h, TmemAddress a) const {
  check(h, a);
  return data_[a.lane * G::columns + a.column];
}
void TmemStorage::write(TmemAllocation h, TmemAddress a, std::uint32_t value) {
  check(h, a);
  data_[a.lane * G::columns + a.column] = value;
}
void TmemStorage::store(TmemAllocation h, TmemLayout l, std::span<const std::uint32_t> data) {
  (void)l.address(h, 0);
  if (data.size() != l.rows * l.columns)
    throw std::invalid_argument("TMEM 数据长度错误");
  if (h.lanes != TmemLanes::full)
    for (std::size_t row = 0; row < l.rows; ++row)
      check(h, l.address(h, row * l.columns));
  for (std::size_t i = 0; i < data.size(); ++i)
    write(h, l.address(h, i), data[i]);
}
std::vector<std::uint32_t> TmemStorage::load(TmemAllocation h, TmemLayout l) const {
  (void)l.address(h, 0);
  std::vector<std::uint32_t> data(l.rows * l.columns);
  for (std::size_t i = 0; i < data.size(); ++i)
    data[i] = read(h, l.address(h, i));
  return data;
}
MmaResult evaluate_tmem_mma(TmemStorage& memory, TmemAllocation h, std::span<const Fp16Bits> a,
                            std::span<const Fp16Bits> b, TmemMmaConfig c) {
  if (c.layout.rows != c.mma.shape.m || c.layout.columns != c.mma.shape.n)
    throw std::invalid_argument("TMEM 布局与 MMA 不匹配");
  memory.check(h, c.layout.address(h, 0));
  const auto input =
      c.mode == AccumulatorMode::accumulate ? memory.load(h, c.layout) : std::vector<Fp32Bits>{};
  auto result = evaluate_mma(a, b, input, c.mma, c.mode);
  memory.store(h, c.layout, result.structural);
  return result;
}
MmaResult evaluate_tmem_tcgen05_fp16(TmemStorage& memory, TmemAllocation h,
                                     std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                                     Shape shape, AccumulatorMode mode, std::size_t first_lane) {
  const auto layout = tcgen05_layout(shape, first_lane);
  memory.check(h, layout.address(h, 0));
  const auto c =
      mode == AccumulatorMode::accumulate ? memory.load(h, layout) : std::vector<Fp32Bits>{};
  auto result = evaluate_tcgen05_fp16(a, b, c, shape, mode);
  memory.store(h, layout, result.structural);
  return result;
}
}
