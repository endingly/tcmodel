#pragma once
#include <tcmodel/cmodel/fp16_sm.hpp>

namespace tcmodel::resident {
// 每个 16 行面板最多两段。24 列先消费 SMEM 同拍返回的外侧两组，再消费中间 8 列。
// col 是输出列偏移，pair 是本路本地 B 的起点。所有段均保持 4x2 输出批次。
struct TailSegment {
  unsigned row, rows, col, cols, pair;
};
inline TailSegment tail_segment(SmTail mode, unsigned width, unsigned lane, bool second) {
  if (width == 24 && !second)
    return {0, 16, 16 * lane, 8, 0};
  const unsigned base = second ? 8 : 0;
  const unsigned span = second ? 8 : width;
  if (mode == SmTail::rows)
    return {8 * lane, 8, base, span, base};
  return {0, 16, base + lane * (span / 2), span / 2, base};
}

// bit 0/1/2 分别为 A、B0、B1 的写使能。按行切时 B 向量同时写两份。
struct SlotRoute {
  unsigned mask, index;
};
inline SlotRoute slot_route(SmTail mode, unsigned width, unsigned line) {
  if (line < 16 || mode == SmTail::fixed || width == 32)
    return {1u << (line / 16), line % 16};
  unsigned   col    = line - 16;
  const bool second = width == 24 && col >= 8 && col < 16;
  unsigned   mask = 0, index = 0;
  for (unsigned lane = 0; lane < 2; ++lane) {
    auto seg = tail_segment(mode, width, lane, second);
    if (col >= seg.col && col < seg.col + seg.cols) {
      mask |= 2u << lane;
      index = seg.pair + col - seg.col;
    }
  }
  return {mask, index};
}
}
