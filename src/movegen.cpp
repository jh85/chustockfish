#include "movegen.h"

#include "attacks.h"

namespace chu {

namespace {

// ---- Rule differences between lishogi and JCSA (docs/jcsa/jcsa-delta.md,
// rows 1-3). The generator calls them with its RuleSet parameter.

// R-P3, R-P4: who may promote on reaching the last rank without entering the
// zone or capturing. lishogi: the pawn and the lance. JCSA: the pawn only; a
// lance that reaches the last rank unpromoted becomes a dead piece (the lance
// relief of R-P5 is for correspondence games only and is not applied).
template <RuleSet R>
bool lastRankPromotion(Role role) {
  if constexpr (R == RuleSet::JCSA)
    return role == Pawn;
  else
    return role == Pawn || role == Lance;
}

// canPromote() under rule set R.
template <RuleSet R>
bool mayPromote(Role role, Color c, int from, int to, bool capture) {
  if (promoteRole(role) < 0) return false;
  if (zonePromotion(c, from, to, capture)) return true;
  return lastRankPromotion<R>(role) && sqY(to) == backrankY(c);
}

// U2, U3: the lion on `sq` has a foot if a piece of its own side protects
// that square. Judged at the attempted capture, with the capturing piece
// lifted from `from` (X-rays through it count), for each lion separately.
bool lionHasFoot(const Position& pos, int sq, int from) {
  return threatened(pos, colorOf(pos.board[sq]), sq, /*pawnsOnly=*/false,
                    from, kNoSquare);
}

// R-L4, H-3⑥: the counter-strike ban (sakishishi). After a non-lion captured
// a lion on pos.lastLionCapture, a non-lion moving from `from` may not take
// an enemy lion on `sq`. lishogi exempts the capture square itself (a kirin
// that took the lion there and promoted) and bans every other such capture;
// JCSA (delta row 1b, U4) has no capture-square exemption and bans the
// capture of every lion with a foot. Lions never consult this: JCSA's ban
// binds them too (U1), but its exceptions (an adjacent lion, tsukegui) leave
// only captures that the lion-trading rules (R-L2, R-L3) already forbid.
template <RuleSet R>
bool counterStrikeBanned(const Position& pos, int from, int sq) {
  const int llc = pos.lastLionCapture;
  if (llc == kNoSquare) return false;
  if (R == RuleSet::Lishogi && sq == llc) return false;
  const uint8_t occ = pos.board[sq];
  if (!occ || colorOf(occ) == pos.sideToMove || !isLion(roleOf(occ)))
    return false;
  if constexpr (R == RuleSet::JCSA)
    return lionHasFoot(pos, sq, from);
  else
    return true;
}

template <RuleSet R, bool FirstOnly, bool TacticalOnly>
bool generate(const Position& pos, std::vector<Move>& out) {
  const Color us = pos.sideToMove;
  const Color them = !us;

  for (int s = 0; s < kSquares; ++s) {
    const uint8_t pc = pos.board[s];
    if (!pc || colorOf(pc) != us) continue;
    const Role role = roleOf(pc);
    const RoleMoves& rm = roleMoves()[role];
    const bool lion = isLion(role);
    const bool canProm = promoteRole(role) >= 0;

    auto keepSingle = [&](int d) {
      if (lion) {
        uint8_t occ = pos.board[d];
        if (occ && colorOf(occ) == them && isLion(roleOf(occ)) &&
            dist(s, d) > 1 &&
            threatened(pos, them, d, /*pawnsOnly=*/false, s, kNoSquare))
          return false;
        return true;
      }
      return !counterStrikeBanned<R>(pos, s, d);
    };
    auto emitSingle = [&](int d, bool cap) {
      if constexpr (TacticalOnly) {
        if (!cap) {
          if (!canProm || !mayPromote<R>(role, us, s, d, false)) return false;
          if constexpr (FirstOnly) return true;
          out.push_back({static_cast<int16_t>(s), kNoSquare,
                         static_cast<int16_t>(d), true});
          return false;
        }
      }
      if (!keepSingle(d)) return false;
      if constexpr (FirstOnly) return true;
      out.push_back({static_cast<int16_t>(s), kNoSquare,
                     static_cast<int16_t>(d), false});
      if (canProm && mayPromote<R>(role, us, s, d, cap))
        out.push_back({static_cast<int16_t>(s), kNoSquare,
                       static_cast<int16_t>(d), true});
      return false;
    };

    // Direct moves (steps and jumps).
    // Only lion-power pieces revisit the direct destinations on a second step.
    std::array<int, 24> shortDests;
    int directCount = 0;
    const int sx = sqX(s), sy = sqY(s);
    for (Dir d : rm.direct) {
      Dir p = physical(d, us);
      int x = sx + p.dx, y = sy + p.dy;
      if (!onBoard(x, y)) continue;
      int t = makeSq(x, y);
      uint8_t occ = pos.board[t];
      if (!occ || colorOf(occ) != us) {
        if (emitSingle(t, occ != 0)) return true;
        if (hasLionPower(role)) shortDests[directCount++] = t;
      }
    }
    // Sliding moves.
    for (Dir d : rm.proj) {
      Dir u = physical(d, us);
      int x = sx + u.dx, y = sy + u.dy;
      while (onBoard(x, y)) {
        int t = makeSq(x, y);
        uint8_t occ = pos.board[t];
        if (!occ) {
          if constexpr (!TacticalOnly) {
            if (emitSingle(t, false)) return true;
          } else if (canProm) {
            if (emitSingle(t, false)) return true;
          }
        } else {
          if (colorOf(occ) != us && emitSingle(t, true)) return true;
          break;
        }
        x += u.dx;
        y += u.dy;
      }
    }

    // Two-step moves of lion-power pieces.
    // Every legal double move has a legal first single step. A lion's
    // adjacent capture is unrestricted; falcon and eagle also check the
    // counter-strike ban on that first square. This includes returns/passes.
    if constexpr (FirstOnly) continue;
    if (!hasLionPower(role)) continue;
    for (int i = 0; i < directCount; ++i) {
      int ms = shortDests[i];
      if (dist(s, ms) != 1) continue;  // first step must be adjacent
      if (!lion && counterStrikeBanned<R>(pos, s, ms)) continue;
      const uint8_t midOcc = pos.board[ms];
      // Returning to the origin (igui after a capture, or jitto pass) is
      // always included once the mid step itself is playable.
      if (!TacticalOnly || midOcc != 0) {
        out.push_back({static_cast<int16_t>(s), static_cast<int16_t>(ms),
                       static_cast<int16_t>(s), false});
      }
      for (int j = 0; j < directCount; ++j) {
        int d = shortDests[j];
        if (dist(d, ms) != 1) continue;
        const uint8_t occ = pos.board[d];
        if constexpr (TacticalOnly) {
          if (!midOcc && !occ) continue;
        }
        if (lion) {
          if (!occ) {
            out.push_back({static_cast<int16_t>(s), static_cast<int16_t>(ms),
                           static_cast<int16_t>(d), false});
            continue;
          }
          // Capturing on the second step.
          if (dist(d, s) == 1 || !isLion(roleOf(occ))) {
            out.push_back({static_cast<int16_t>(s), static_cast<int16_t>(ms),
                           static_cast<int16_t>(d), false});
            continue;
          }
          // Capturing a non-adjacent enemy lion.
          const bool midSubstantial =
              midOcc && roleOf(midOcc) != Pawn && roleOf(midOcc) != GoBetween;
          if (midSubstantial ||
              (!threatened(pos, them, d, /*pawnsOnly=*/false, s, ms) &&
               !threatened(pos, them, d, /*pawnsOnly=*/true, s, kNoSquare)))
            out.push_back({static_cast<int16_t>(s), static_cast<int16_t>(ms),
                           static_cast<int16_t>(d), false});
        } else {
          // Horned falcon / soaring eagle: second-step destinations are only
          // restricted by the lion-recapture ban.
          if (counterStrikeBanned<R>(pos, s, d)) continue;
          out.push_back({static_cast<int16_t>(s), static_cast<int16_t>(ms),
                         static_cast<int16_t>(d), false});
        }
      }
    }
  }
  return !out.empty();
}

}  // namespace

void generateLegalInto(const Position& pos, std::vector<Move>& out) {
  out.clear();
  if (pos.rules == RuleSet::JCSA) generate<RuleSet::JCSA, false, false>(pos, out);
  else generate<RuleSet::Lishogi, false, false>(pos, out);
}

void generateTacticalInto(const Position& pos, std::vector<Move>& out) {
  out.clear();
  if (pos.rules == RuleSet::JCSA) generate<RuleSet::JCSA, false, true>(pos, out);
  else generate<RuleSet::Lishogi, false, true>(pos, out);
}

std::vector<Move> generateLegal(const Position& pos) {
  std::vector<Move> moves;
  moves.reserve(128);
  generateLegalInto(pos, moves);
  return moves;
}

bool hasLegalMove(const Position& pos) {
  std::vector<Move> unused;
  return pos.rules == RuleSet::JCSA ? generate<RuleSet::JCSA, true, false>(pos, unused)
                                    : generate<RuleSet::Lishogi, true, false>(pos, unused);
}

bool isLegal(const Position& pos, const Move& m) {
  for (const Move& g : generateLegal(pos))
    if (g.from == m.from && g.mid == m.mid && g.to == m.to &&
        g.promote == m.promote)
      return true;
  return false;
}

}  // namespace chu
