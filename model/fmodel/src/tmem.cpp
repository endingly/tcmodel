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
std::size_t TmemWarpFragment::words() const {
  if (warp >= G::partitions || !std::has_single_bit(count) || count > 128)
    throw std::invalid_argument("非法的 .32x32b warp 或重复次数");
  return G::local_lanes * count;
}
TmemAddress TmemWarpFragment::address(TmemAllocation h, std::size_t word) const {
  if (word >= words() || h.lanes != TmemLanes::full || h.base >= G::columns ||
      h.columns > G::columns - h.base || offset >= h.columns || count > h.columns - offset)
    throw std::out_of_range("warp 访问超过 TMEM 整列分配");
  return {warp * G::local_lanes + word % G::local_lanes, h.base + offset + word / G::local_lanes};
}
std::vector<Fp32Bits> TmemStorage::load_warp(TmemAllocation h, TmemWarpFragment f) const {
  std::vector<Fp32Bits> values(f.words());
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = read(h, f.address(h, i));
  return values;
}
void TmemStorage::store_warp(TmemAllocation h, TmemWarpFragment f,
                             std::span<const Fp32Bits> values) {
  if (values.size() != f.words())
    throw std::invalid_argument("warp 寄存器长度错误");
  for (std::size_t i = 0; i < values.size(); ++i)
    write(h, f.address(h, i), values[i]);
}
void TmemStorage::mma_fp16_chain(TmemAllocation h, TmemLayout l, std::size_t k,
                                 std::span<const Fp16Bits> a, std::span<const Fp16Bits> b,
                                 AccumulatorMode mode) {
  // 整列分配。M64 每区使用低 16 行，另外半区不参与读写。
  if (h.lanes != TmemLanes::full || l.first_lane || l.half_lanes != (l.rows == 64))
    throw std::invalid_argument("非法 SM 驻留布局");
  check(h, l.address(h, 0));
  const Shape shape{l.rows, l.columns, k};
  // 先校验整份输入，避免短 B 在后续步骤失败时已改写部分 D。
  if (!valid_fp16_sm_operands(shape, a, b, {}, AccumulatorMode::overwrite) ||
      (mode != AccumulatorMode::accumulate && mode != AccumulatorMode::overwrite))
    throw std::invalid_argument("非法 SS 指令链");
  std::vector<Fp16Bits> rows(l.rows * 16);
  for (std::size_t u = 0; u < k; u += 16) {
    for (std::size_t i = 0; i < l.rows; ++i)
      std::copy_n(a.begin() + i * k + u, 16, rows.begin() + i * 16);
    mma_fp16_k16(h, l, rows, b.subspan(u * l.columns, 16 * l.columns),
                 u ? AccumulatorMode::accumulate : mode);
  }
}
void TmemStorage::mma_fp16_k16(TmemAllocation h, TmemLayout l, std::span<const Fp16Bits> a,
                               std::span<const Fp16Bits> b, AccumulatorMode mode) {
  auto c = mode == AccumulatorMode::accumulate ? load(h, l) : std::vector<Fp32Bits>{};
  // 切分只影响发射顺序。按逻辑矩阵求整条 K16，C/D 由显式布局映射到物理 lane。
  const Shape shape{l.rows, l.columns, 16};
  if (l.rows == 64 || l.rows == 128)
    store(h, l, evaluate_fp16_sm(shape, a, b, c, mode));
  else
    store(h, l, evaluate_fp16(shape, a, b, c, mode));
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
std::uint64_t TmemStorage::read_pair(TmemAllocation h, TmemAddress a) const {
  check(h, a);
  if (a.column % 2)
    throw std::invalid_argument("TMEM 列对必须从偶列开始");
  // 整列分配起点和宽度均为 32 的倍数，偶列的另一半一定在同一分配内。
  const auto i = a.lane * G::columns + a.column;
  return data_[i] | (std::uint64_t{data_[i + 1]} << 32);
}
void TmemStorage::write_pair(TmemAllocation h, TmemAddress a, std::uint64_t bits, unsigned mask) {
  check(h, a);
  if (a.column % 2 || !mask || mask > 3)
    throw std::invalid_argument("TMEM 列对基址或掩码非法");
  const auto i = a.lane * G::columns + a.column;
  if (mask & 1)
    data_[i] = static_cast<std::uint32_t>(bits);
  if (mask & 2)
    data_[i + 1] = static_cast<std::uint32_t>(bits >> 32);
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
}
