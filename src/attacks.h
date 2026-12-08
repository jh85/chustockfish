// Shared attack detection (scalashogi posThreatened equivalent), used by the
// move generator, SEE, and game-end status evaluation.

#pragma once

#include "position.h"

namespace chu {

namespace detail {

constexpr int kRayDx[8] = {0, 0, -1, 1, -1, 1, -1, 1};
constexpr int kRayDy[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
constexpr int kRayStep[8] = {-kFiles, kFiles, -1, 1, -kFiles - 1, -kFiles + 1, kFiles - 1, kFiles + 1};

struct AttackTable {
  // 0 = cannot attack, 1 = direct/jump attack, 2..9 = ray index (code - 2).
  uint8_t code[RoleCount][2][23][23]{};
  AttackTable() {
    const auto& rmAll = roleMoves();
    for (int r = 0; r < RoleCount; ++r) {
      for (int c = 0; c < 2; ++c) {
        const Color col = static_cast<Color>(c);
        const int ySign = (col == Sente) ? 1 : -1;
        for (Dir d : rmAll[r].proj) {
          const int ux = d.dx;
          const int uy = d.dy * ySign;
          int rayIdx = -1;
          for (int k = 0; k < 8; ++k) {
            if (kRayDx[k] == ux && kRayDy[k] == uy) {
              rayIdx = k;
              break;
            }
          }
          if (rayIdx < 0) continue;
          for (int step = 1; step < kFiles; ++step) {
            const int dx = ux * step;
            const int dy = uy * step;
            if (dx >= -11 && dx <= 11 && dy >= -11 && dy <= 11)
              code[r][c][dx + 11][dy + 11] = static_cast<uint8_t>(2 + rayIdx);
          }
        }
        for (Dir d : rmAll[r].direct) {
          const int dx = d.dx;
          const int dy = d.dy * ySign;
          if (dx >= -11 && dx <= 11 && dy >= -11 && dy <= 11)
            code[r][c][dx + 11][dy + 11] = 1;
        }
      }
    }
  }
};

inline const AttackTable& attackTable() {
  static const AttackTable tbl{};
  return tbl;
}

}  // namespace detail

// Squares rem1/rem2 (kNoSquare allowed) are treated as empty, mirroring
// scalashogi's Board.forceTake in the lion-capture threat tests.
inline bool squareEmpty(const Position& pos, int sq, int rem1, int rem2) {
  return sq == rem1 || sq == rem2 || pos.board[sq] == 0;
}

inline Dir physical(Dir d, Color c) {
  return {d.dx, static_cast<int8_t>(c == Sente ? d.dy : -d.dy)};
}

// Can the piece of color `by` on `from` capture on `to`, ignoring the mover's
// own safety? Jumps and steps ignore intervening pieces; sliders need a clear
// path. Equivalent to the per-piece test in scalashogi's posThreatened.
inline bool pieceAttacks(const Position& pos, int from, int to, Color by,
                         int rem1, int rem2) {
  const int dx = sqX(to) - sqX(from);
  const int dy = sqY(to) - sqY(from);
  const uint8_t c = detail::attackTable().code[roleOf(pos.board[from])][by][dx + 11][dy + 11];
  if (!c) return false;
  if (c == 1) return true;
  const int step = detail::kRayStep[c - 2];
  for (int sq = from + step; sq != to; sq += step) {
    if (!squareEmpty(pos, sq, rem1, rem2)) return false;
  }
  return true;
}

// Variant of pieceAttacks accepting an arbitrary 144-bit removed-squares mask
// (3 x uint64_t) for multi-capture Static Exchange Evaluation (SEE).
struct SquareMask144 {
  uint64_t w[3]{};
  inline void set(int sq) { w[sq >> 6] |= (1ULL << (sq & 63)); }
  inline bool has(int sq) const { return (w[sq >> 6] & (1ULL << (sq & 63))) != 0; }
};

inline bool pieceAttacksMask(const Position& pos, int from, int to, Color by,
                             const SquareMask144& removed) {
  const int dx = sqX(to) - sqX(from);
  const int dy = sqY(to) - sqY(from);
  const uint8_t c = detail::attackTable().code[roleOf(pos.board[from])][by][dx + 11][dy + 11];
  if (!c) return false;
  if (c == 1) return true;
  const int step = detail::kRayStep[c - 2];
  for (int sq = from + step; sq != to; sq += step) {
    if (pos.board[sq] != 0 && !removed.has(sq)) return false;
  }
  return true;
}

// posThreatened: is `target` attacked by any piece of color `by`?
// pawnsOnly restricts attackers to pawns and go-betweens (the lion-trading
// rule for "insignificant" defenders).
inline bool threatened(const Position& pos, Color by, int target,
                       bool pawnsOnly, int rem1, int rem2) {
  const auto& tbl = detail::attackTable();
  const int tx = sqX(target), ty = sqY(target);
  for (int f = 0; f < kSquares; ++f) {
    if (f == rem1 || f == rem2) continue;
    uint8_t p = pos.board[f];
    if (!p || colorOf(p) != by) continue;
    Role r = roleOf(p);
    if (pawnsOnly && r != Pawn && r != GoBetween) continue;
    const uint8_t c = tbl.code[r][by][tx - sqX(f) + 11][ty - sqY(f) + 11];
    if (!c) continue;
    if (c == 1) return true;
    const int step = detail::kRayStep[c - 2];
    bool blocked = false;
    for (int sq = f + step; sq != target; sq += step) {
      if (!squareEmpty(pos, sq, rem1, rem2)) {
        blocked = true;
        break;
      }
    }
    if (!blocked) return true;
  }
  return false;
}

// Variant.check: is any royal (king or prince) of `color` under attack?
inline bool inCheck(const Position& pos, Color color) {
  for (int s = 0; s < kSquares; ++s) {
    uint8_t p = pos.board[s];
    if (p && colorOf(p) == color && isRoyal(roleOf(p)) &&
        threatened(pos, !color, s, /*pawnsOnly=*/false, kNoSquare, kNoSquare))
      return true;
  }
  return false;
}

}  // namespace chu
