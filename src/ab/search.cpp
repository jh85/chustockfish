#include "search.h"
#include "solve.h"
#include "../attacks.h"
#include "../movegen.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>

namespace chu::ab {

namespace {

constexpr int Inf = Win + 1;
constexpr int BoundNone = 0;
constexpr int BoundLower = 1;
constexpr int BoundUpper = 2;
constexpr int BoundExact = 3;

struct Stopped {};

struct ScopedLazyAcc {
  State& s;
  AccStack* prevAcc;
  DualAccStack* prevDual;
  ScopedLazyAcc(State& state, AccStack& stack, DualAccStack& dstack)
      : s(state), prevAcc(state.accStack), prevDual(state.dualStack) {
    if (!s.net) return;
    if (s.net->dualNet) {
      dstack.reset(s.dualAcc);
      s.dualStack = &dstack;
    } else if (s.net->width > NarrowWidth && !s.net->colorSeparated && !s.net->lionRoyalDistance) {
      stack.reset(s.acc);
      s.accStack = &stack;
    }
  }
  ~ScopedLazyAcc() {
    s.accStack = prevAcc;
    s.dualStack = prevDual;
  }
};

inline bool sameMove(Move a, Move b) {
  return a.from == b.from && a.mid == b.mid && a.to == b.to && a.promote == b.promote;
}

inline int scoreToTT(int v, int ply) {
  return v > 25000 ? v + ply : v < -25000 ? v - ply : v;
}

inline int scoreFromTT(int v, int ply) {
  return v > 25000 ? v - ply : v < -25000 ? v + ply : v;
}

inline int terminalScore(const StatusResult& r, Color turn, int ply) {
  if (r.winner < 0) return 0;
  return r.winner == turn ? Win - ply : ply - Win;
}

inline uint64_t packTTData(Move m, int score, int depth, int bound, uint8_t gen) {
  const uint64_t f = uint8_t(m.from + 1);
  const uint64_t mi = uint8_t(m.mid + 1);
  const uint64_t t = uint8_t(m.to + 1);
  const uint64_t pr = m.promote ? 1ULL : 0ULL;
  const uint64_t b = uint64_t(bound & 3);
  const uint64_t d = uint64_t(std::clamp(depth + 1, 0, 127));
  const uint64_t g = uint64_t(gen & 63);
  const uint64_t sc = uint16_t(static_cast<int16_t>(std::clamp(score, -32000, 32000)));
  return f | (mi << 8) | (t << 16) | (pr << 24) | (b << 25) | (d << 27) | (g << 34) | (sc << 40);
}

inline void unpackTTData(uint64_t data, Move& m, int& score, int& depth, int& bound, uint8_t& gen) {
  m.from = int(uint8_t(data & 0xFF)) - 1;
  m.mid = int(uint8_t((data >> 8) & 0xFF)) - 1;
  m.to = int(uint8_t((data >> 16) & 0xFF)) - 1;
  m.promote = ((data >> 24) & 1) != 0;
  bound = int((data >> 25) & 3);
  depth = int((data >> 27) & 127) - 1;
  gen = uint8_t((data >> 34) & 63);
  score = int(static_cast<int16_t>((data >> 40) & 0xFFFF));
}

inline int captureGain(const State& s, Move m, int& takenRoyals) {
  int gain = 0;
  for (int sq : {m.mid, m.to}) {
    if (sq < 0 || sq == m.from || !s.pos.at(sq)) continue;
    auto r = roleOf(s.pos.at(sq));
    takenRoyals += isRoyal(r);
    gain += material(r);
  }
  return gain;
}

inline int promotionGain(const State& s, Move m) {
  if (!m.promote) return 0;
  Role fromR = roleOf(s.pos.at(m.from));
  return material(static_cast<Role>(promoteRole(fromR))) - material(fromR);
}

// Multi-capture Chu Shogi Static Exchange Evaluation threshold check.
// Handles igui (m.from == m.to), double captures (m.mid), promotions, and X-ray recaptures.
inline bool seeGe(const State& s, Move m, int gain, int threshold) {
  if (m.promote || m.from == m.to) return gain >= threshold;
  int swap = gain - threshold;
  if (swap < 0) return false;
  const int attVal = material(roleOf(s.pos.at(m.from)));
  swap = attVal - swap;
  if (swap <= 0) return true;

  SquareMask144 removed;
  removed.set(m.from);
  if (m.mid >= 0 && m.mid != m.from && m.mid != m.to) removed.set(m.mid);

  int res = 1;
  Color side = !s.pos.sideToMove;
  const int target = m.to;
  for (int iter = 0; iter < 8; ++iter) {
    int bestSq = -1;
    int bestVal = 100000;
    for (int f = 0; f < kSquares; ++f) {
      if (removed.has(f)) continue;
      uint8_t p = s.pos.board[f];
      if (!p || colorOf(p) != side) continue;
      int v = material(roleOf(p));
      if (v >= bestVal) continue;
      if (pieceAttacksMask(s.pos, f, target, side, removed)) {
        bestVal = v;
        bestSq = f;
      }
    }
    if (bestSq < 0) break;
    removed.set(bestSq);
    res ^= 1;
    swap = bestVal - swap;
    if (swap < res) break;
    side = !side;
  }
  return res != 0;
}

struct LMRTable {
  int table[64][64]{};
  void init(int baseHundredths, int divHundredths) {
    const double base = double(baseHundredths) / 100.0;
    const double div = std::max(0.5, double(divHundredths) / 100.0);
    for (int d = 1; d < 64; ++d) {
      for (int m = 1; m < 64; ++m) {
        table[d][m] = std::max(0, int(base + std::log(double(d)) * std::log(double(m)) / div));
      }
    }
  }
};

struct Candidate {
  Move move;
  int rank;
  int gain;
  int promo;
  bool seeOk;
};

struct Worker {
  std::atomic<bool>& stop;
  std::atomic<bool>& smpStop;
  TranspositionTable& tt;
  Limits limits;
  const LMRTable& lmr;
  std::chrono::steady_clock::time_point deadline;
  std::atomic<int64_t>* sharedNodes = nullptr;
  bool isMain = true;
  size_t rootHistSize = 0;

  AccStack accStack;
  DualAccStack dualStack;
  std::vector<Move> moveBuf[MaxPly];
  std::vector<Candidate> candBuf[MaxPly];
  Move killers[MaxPly][2]{};
  int16_t history[2][kSquares][kSquares]{};
  int16_t capHistory[2][RoleCount][kSquares]{};
  Move counterMove[2][kSquares][kSquares]{};
  int evalStack[MaxPly]{};

  Result result{};
  uint32_t pollCounter = 0;

  Worker(std::atomic<bool>& gStop, std::atomic<bool>& sStop, TranspositionTable& table,
         Limits lim, const LMRTable& lmrTbl, std::chrono::steady_clock::time_point dl, bool mainThread)
      : stop(gStop), smpStop(sStop), tt(table), limits(lim), lmr(lmrTbl), deadline(dl), isMain(mainThread) {}

  inline void checkStop() {
    if (stop.load(std::memory_order_relaxed) || smpStop.load(std::memory_order_relaxed))
      throw Stopped{};
    if (limits.nodes && result.nodes >= limits.nodes) throw Stopped{};
    if (limits.ms >= 0) {
      if (limits.nodes || ((++pollCounter & 1023) == 0)) {
        if (std::chrono::steady_clock::now() >= deadline) throw Stopped{};
      }
    }
  }

  inline void countNode() {
    checkStop();
    if (sharedNodes && sharedNodes->fetch_add(1, std::memory_order_relaxed) >= limits.nodes)
      throw Stopped{};
    ++result.nodes;
  }

  inline void updateHistory(Color c, Move m, int bonus) {
    if (m.from < 0 || m.to < 0) return;
    int16_t& h = history[c][m.from][m.to];
    int clamped = std::clamp(bonus, -2000, 2000);
    h = int16_t(h + clamped - (int(h) * std::abs(clamped)) / 16384);
  }

  inline void updateCapHistory(Color c, Role movedRole, Move m, int bonus) {
    if (m.to < 0) return;
    int16_t& h = capHistory[c][movedRole][m.to];
    int clamped = std::clamp(bonus, -2000, 2000);
    h = int16_t(h + clamped - (int(h) * std::abs(clamped)) / 16384);
  }

  bool isRepetition(const State& s, int ply) const {
    if (s.drawnByHistory()) return true;
    // Detect 2-fold repetition strictly inside the search tree to cut loops immediately.
    if (ply >= 4 && s.history.size() > rootHistSize + 2) {
      const size_t begin = std::max(s.start, rootHistSize);
      for (size_t i = s.history.size() - 1; i-- > begin;) {
        if (s.history[i] == s.key) return true;
      }
    }
    return false;
  }

  int qsearch(State& s, int qply, int ply, int alpha, int beta, bool pvNode) {
    countNode();
    ++result.qnodes;
    const Color us = s.pos.sideToMove;
    auto end = s.status(hasLegalMove(s.pos));
    if (end.end != GameEnd::Playing) return terminalScore(end, us, ply);
    if (isRepetition(s, ply)) return 0;

    const bool frontier = qply >= limits.qdepth || ply >= MaxPly - 2;
    if (frontier) {
      if (!inCheck(s.pos, !us)) return s.eval(true);
      auto& moves = moveBuf[ply];
      generateTacticalInto(s.pos, moves);
      for (Move m : moves) {
        int royals = 0;
        captureGain(s, m, royals);
        if (royals && royals == s.royals[!us]) return Win - ply - 1;
      }
      return s.eval(true);
    }

    const bool useTT = s.pos.moveNumber < 980;
    const uint64_t ttKey = s.key;
    Move ttMove{};
    if (useTT) {
      TTProbe ttp = tt.probe(ttKey, ply);
      if (ttp.hit) {
        ttMove = ttp.move;
        if (!pvNode && ttp.depth >= 0) {
          if (ttp.bound == BoundExact || (ttp.bound == BoundLower && ttp.score >= beta) ||
              (ttp.bound == BoundUpper && ttp.score <= alpha)) {
            ++result.hits;
            return ttp.score;
          }
        }
      }
    }

    const bool small = s.live[0] <= 2 || s.live[1] <= 2;
    const bool threatenedRoyal = inCheck(s.pos, us);
    const int originalAlpha = alpha;

    int best = -Inf;
    int standPat = -Inf;
    if (!threatenedRoyal && !small) {
      standPat = s.eval(false);
      best = standPat;
      if (best >= beta) return best;
      if (best > alpha) alpha = best;
    }

    auto& moves = moveBuf[ply];
    if (!threatenedRoyal && !small) {
      generateTacticalInto(s.pos, moves);
    } else {
      generateLegalInto(s.pos, moves);
    }

    const SearchParams& P = limits.params;
    auto& ordered = candBuf[ply];
    ordered.clear();
    for (Move m : moves) {
      int royals = 0;
      int gain = captureGain(s, m, royals);
      if (royals && royals == s.royals[!us]) return Win - ply - 1;
      if (!threatenedRoyal && !small && !gain && !m.promote) continue;
      int promo = promotionGain(s, m);
      // Delta & SEE pruning in quiescence when not in check or bare-king endgame.
      if (!threatenedRoyal && !small && !m.promote) {
        if (standPat + gain + P.qDeltaMargin < alpha) continue;
        if (!seeGe(s, m, gain, P.qSeeMargin)) continue;
      }
      Role movedRole = roleOf(s.pos.at(m.from));
      int rank = gain ? (16 * gain - material(movedRole) + int(capHistory[us][movedRole][m.to]) / 8) : 0;
      rank += promo;
      if (sameMove(m, ttMove)) rank += 1000000;
      ordered.push_back({m, rank, gain, promo, true});
    }

    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const Candidate& a, const Candidate& b) { return a.rank > b.rank; });

    Move bestMove{};
    for (size_t idx = 0; idx < ordered.size(); ++idx) {
      const Move mv = ordered[idx].move;
      Undo u = s.make(mv);
      int v;
      try {
        v = -qsearch(s, qply + 1, ply + 1, -beta, -alpha, pvNode);
      } catch (Stopped&) {
        s.undo(u);
        throw;
      }
      s.undo(u);
      if (v > best) {
        best = v;
        bestMove = mv;
        if (best > alpha) {
          alpha = best;
          if (alpha >= beta || best == Win - ply - 1) break;
        }
      }
    }
    if (useTT) {
      int bound = best >= beta ? BoundLower : (best <= originalAlpha ? BoundUpper : BoundExact);
      tt.store(ttKey, bestMove, best, 0, bound, ply);
    }
    return best;
  }

  int negamax(State& s, int depth, int ply, int alpha, int beta, bool prevNull, Move prevMove,
              Move* principal, const std::vector<Move>* allowedRootMoves = nullptr,
              Move excludedMove = Move{}) {
    if (depth <= 0 || ply >= MaxPly - 2) {
      return qsearch(s, 0, ply, alpha, beta, alpha + 1 < beta);
    }
    countNode();

    const Color us = s.pos.sideToMove;
    const bool rootNode = (ply == 0);
    const bool pvNode = (alpha + 1 < beta) || rootNode;
    const bool hasExcluded = excludedMove.from >= 0;

    auto& moves = moveBuf[ply];
    if (allowedRootMoves) {
      moves = *allowedRootMoves;
    } else {
      generateLegalInto(s.pos, moves);
    }
    auto end = s.status(!moves.empty());
    if (end.end != GameEnd::Playing) return terminalScore(end, us, ply);
    if (!rootNode && isRepetition(s, ply)) return 0;

    // Mate-distance pruning.
    if (!rootNode) {
      alpha = std::max(alpha, ply - Win);
      beta = std::min(beta, Win - ply - 1);
      if (alpha >= beta) return alpha;
    }

    const int originalAlpha = alpha;
    const bool useTT = !allowedRootMoves && !hasExcluded && s.pos.moveNumber < 980;
    const uint64_t ttKey = s.key;
    Move ttMove = principal ? *principal : Move{};
    TTProbe ttp{};
    if (useTT) {
      ttp = tt.probe(ttKey, ply);
      if (ttp.hit) {
        if (ttp.move.from >= 0) ttMove = ttp.move;
        if (!pvNode && ttp.depth >= depth) {
          if (ttp.bound == BoundExact || (ttp.bound == BoundLower && ttp.score >= beta) ||
              (ttp.bound == BoundUpper && ttp.score <= alpha)) {
            ++result.hits;
            return ttp.score;
          }
        }
      }
    }

    const SearchParams& P = limits.params;
    const bool small = s.live[0] <= 2 || s.live[1] <= 2;
    const bool inChk = inCheck(s.pos, us);
    // Check extension (bounded by ply).
    if (inChk && !rootNode && ply < MaxPly - 4) ++depth;
    // Internal Iterative Reductions (IIR) when no TT move is available at sufficient depth.
    else if (!rootNode && !hasExcluded && !inChk && depth >= P.iirMinDepth && ttMove.from < 0) {
      --depth;
    }

    int staticEval = inChk ? -Inf : s.eval(false);
    evalStack[ply] = staticEval;
    const bool improving = !inChk && ply >= 2 && evalStack[ply - 2] > -Inf && staticEval > evalStack[ply - 2];

    // Reverse Futility Pruning (static null move) on non-PV, non-check, non-endgame nodes.
    if (!pvNode && !hasExcluded && !inChk && !small && depth <= P.rfpMaxDepth &&
        beta < 25000 && beta > -25000) {
      int margin = std::max(10, P.rfpMargin - P.rfpImpMargin * int(improving)) * depth;
      if (staticEval - margin >= beta) return staticEval;
    }

    // Null-Move Pruning (strictly guarded for Chu Shogi lion-immunity and bare-king zugzwang).
    bool mateThreat = false;
    if (!pvNode && !hasExcluded && !inChk && !prevNull && depth >= 3 && s.pos.lastLionCapture < 0 &&
        s.live[0] > 4 && s.live[1] > 4 && staticEval >= beta && beta < 25000) {
      int R = P.nmpBase + depth / std::max(1, P.nmpDepthDiv) +
              std::min(3, (staticEval - beta) / std::max(20, P.nmpEvalDiv));
      NullUndo nu = s.makeNull();
      int v;
      try {
        v = -negamax(s, depth - 1 - R, ply + 1, -beta, -beta + 1, true, Move{}, nullptr);
      } catch (Stopped&) {
        s.undoNull(nu);
        throw;
      }
      s.undoNull(nu);
      if (v >= beta) return v >= 25000 ? beta : v;
      if (v <= -25000) mateThreat = true;
    }

    const Move cm = (prevMove.from >= 0 && prevMove.to >= 0) ? counterMove[!us][prevMove.from][prevMove.to] : Move{};

    auto& ordered = candBuf[ply];
    ordered.clear();
    for (Move m : moves) {
      if (hasExcluded && sameMove(m, excludedMove)) continue;
      int royals = 0;
      int gain = captureGain(s, m, royals);
      if (royals && royals == s.royals[!us]) {
        if (principal) *principal = m;
        return Win - ply - 1;
      }
      int promo = promotionGain(s, m);
      int rank = 0;
      bool seeOk = true;
      if (sameMove(m, ttMove)) {
        rank = 2000000;
      } else if (gain || m.promote) {
        seeOk = seeGe(s, m, gain, 0);
        Role movedRole = roleOf(s.pos.at(m.from));
        int mvv = 16 * gain - material(movedRole) + promo + int(capHistory[us][movedRole][m.to]) / 8;
        rank = seeOk ? (1000000 + mvv) : (-1000000 + mvv);
      } else if (sameMove(m, killers[ply][0])) {
        rank = 900000;
      } else if (sameMove(m, killers[ply][1])) {
        rank = 890000;
      } else if (sameMove(m, cm)) {
        rank = 880000;
      } else {
        rank = int(history[us][m.from][m.to]);
      }
      ordered.push_back({m, rank, gain, promo, seeOk});
    }
    if (ordered.empty()) return hasExcluded ? alpha : terminalScore(s.status(false), us, ply);

    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const Candidate& a, const Candidate& b) { return a.rank > b.rank; });

    // Copy candidates to a small local view only if singular extension recurses at this ply;
    // otherwise iterating `ordered` by index is safe because child calls use ply + 1.
    const bool canSingular = !rootNode && !hasExcluded && depth >= P.seMinDepth && ttp.hit &&
                             ttp.depth >= depth - 3 &&
                             (ttp.bound == BoundLower || ttp.bound == BoundExact) &&
                             std::abs(ttp.score) < 25000 && ttMove.from >= 0 && ply < MaxPly - 6;

    int best = -Inf;
    Move bestMove{};
    Move quietTried[64];
    int quietCount = 0;
    struct CapRec { Move m; Role r; };
    CapRec capTried[32];
    int capCount = 0;
    int movesSearched = 0;

    for (size_t idx = 0; idx < ordered.size(); ++idx) {
      const Candidate c = ordered[idx];
      const bool isQuiet = (c.gain == 0 && !c.move.promote);
      const bool isSpecial = sameMove(c.move, ttMove) || sameMove(c.move, killers[ply][0]) ||
                             sameMove(c.move, killers[ply][1]) || sameMove(c.move, cm);

      // Late Move Pruning & Futility Pruning for late quiet moves at shallow depth.
      if (!rootNode && !pvNode && !hasExcluded && !inChk && !small && !mateThreat &&
          isQuiet && !isSpecial && best > -25000) {
        if (depth <= 3) {
          int lmpLimit = (P.lmpBase + P.lmpMul * depth * depth) / (2 - int(improving));
          if (movesSearched >= lmpLimit) continue;
          if (staticEval + P.futilityMul * depth + P.futilityBase <= alpha) continue;
        }
      }

      // Singular Extension check for the TT move at high depth.
      int ext = 0;
      if (canSingular && idx == 0 && sameMove(c.move, ttMove)) {
        const int sBeta = std::max(-24000, ttp.score - 2 * depth);
        // Save ordered[idx..] before same-ply verification search reuses moveBuf[ply]/candBuf[ply].
        std::vector<Candidate> savedOrdered = ordered;
        int sVal = negamax(s, (depth - 1) / 2, ply, sBeta - 1, sBeta, false, prevMove,
                           nullptr, nullptr, c.move);
        ordered = std::move(savedOrdered);
        if (sVal < sBeta) ext = 1;
      }

      const Role movedRole = roleOf(s.pos.at(c.move.from));
      Undo u = s.make(c.move);
      const bool givesChk = depth >= 3 && inCheck(s.pos, s.pos.sideToMove);
      int v;
      try {
        const int newDepth = depth - 1 + ext;
        if (movesSearched == 0 || !limits.pvs) {
          v = -negamax(s, newDepth, ply + 1, -beta, -alpha, false, c.move, nullptr);
        } else {
          // Late Move Reductions on late quiet non-checking moves and losing captures.
          int r = 0;
          if (depth >= 3 && movesSearched >= 3 && !inChk && !givesChk) {
            if (isQuiet) {
              r = lmr.table[std::min(depth, 63)][std::min(movesSearched, 63)];
              if (!pvNode) ++r;
              if (!improving && !pvNode) ++r;
              if (isSpecial || mateThreat) --r;
              int h = int(history[us][c.move.from][c.move.to]);
              r -= h / std::max(500, P.histLmrDiv);
              r = std::clamp(r, 0, std::max(0, newDepth - 1));
            } else if (!c.seeOk && !c.move.promote && !mateThreat && depth >= 4) {
              r = std::min(2, std::max(0, newDepth - 1));
            }
          }
          v = -negamax(s, newDepth - r, ply + 1, -alpha - 1, -alpha, false, c.move, nullptr);
          if (r > 0 && v > alpha) {
            v = -negamax(s, newDepth, ply + 1, -alpha - 1, -alpha, false, c.move, nullptr);
          }
          if (v > alpha && v < beta) {
            v = -negamax(s, newDepth, ply + 1, -beta, -alpha, false, c.move, nullptr);
          }
        }
      } catch (Stopped&) {
        s.undo(u);
        throw;
      }
      s.undo(u);
      ++movesSearched;

      if (v > best) {
        best = v;
        bestMove = c.move;
        if (principal) *principal = bestMove;
        if (best > alpha) {
          alpha = best;
          if (alpha >= beta || best == Win - ply - 1) {
            const int bonus = std::min(1600, depth * depth * 16);
            if (isQuiet) {
              if (!sameMove(killers[ply][0], c.move)) {
                killers[ply][1] = killers[ply][0];
                killers[ply][0] = c.move;
              }
              if (prevMove.from >= 0 && prevMove.to >= 0) {
                counterMove[!us][prevMove.from][prevMove.to] = c.move;
              }
              updateHistory(us, c.move, bonus);
              for (int qi = 0; qi < quietCount; ++qi) {
                updateHistory(us, quietTried[qi], -(bonus / 2));
              }
            } else if (c.gain > 0) {
              updateCapHistory(us, movedRole, c.move, bonus);
              for (int ci = 0; ci < capCount; ++ci) {
                updateCapHistory(us, capTried[ci].r, capTried[ci].m, -(bonus / 2));
              }
            }
            break;
          }
        }
      }
      if (isQuiet && quietCount < 64) quietTried[quietCount++] = c.move;
      else if (c.gain > 0 && capCount < 32) capTried[capCount++] = {c.move, movedRole};
    }

    if (useTT) {
      int bound = best >= beta ? BoundLower : (best <= originalAlpha ? BoundUpper : BoundExact);
      tt.store(ttKey, bestMove, best, depth, bound, ply);
    }
    return best;
  }

  bool guardRejects(State& s, Move move, std::chrono::microseconds timeLeft) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto end = limits.ms < 0 ? Clock::time_point::max() : std::min(deadline, start + timeLeft);
    auto charge = [&] {
      if (Clock::now() >= end) return false;
      try { countNode(); } catch (Stopped&) { return false; }
      ++result.guardNodes;
      return true;
    };
    auto u = s.make(move);
    const int64_t budget = std::min<int64_t>(limits.rootGuardNodes, 4LL * limits.rootGuardNodes - result.guardNodes);
    auto proof = proveWinInThree(s, budget, charge);
    s.undo(u);
    ++result.guardProbes;
    result.guardUnknown += proof == Proof::Unknown;
    result.guardUs += std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
    if (proof == Proof::Yes) result.guardRejected.push_back(move);
    return proof == Proof::Yes;
  }

  // Root aspiration search for one iteration depth `d`.
  int searchRootDepth(State& s, int d, Move& pv, int prevScore, const std::vector<Move>* allowed) {
    ScopedLazyAcc lazy(s, accStack, dualStack);
    if (d < 4 || std::abs(prevScore) > 20000) {
      return negamax(s, d, 0, -Inf, Inf, false, Move{}, &pv, allowed);
    }
    int delta = std::max(10, limits.params.aspDelta);
    int alpha = std::max(-Inf, prevScore - delta);
    int beta = std::min(Inf, prevScore + delta);
    while (true) {
      int v = negamax(s, d, 0, alpha, beta, false, Move{}, &pv, allowed);
      if (v <= alpha) {
        beta = (alpha + beta) / 2;
        alpha = std::max(-Inf, alpha - delta);
        delta += delta / 2 + 20;
      } else if (v >= beta) {
        beta = std::min(Inf, beta + delta);
        delta += delta / 2 + 20;
      } else {
        return v;
      }
      if (delta > 3000) {
        alpha = -Inf;
        beta = Inf;
      }
    }
  }
};

}  // namespace

TranspositionTable::TranspositionTable(size_t mb) { resize(mb); }

void TranspositionTable::resize(size_t mb) {
  size_t bytes = std::max<size_t>(1, mb) * 1024ULL * 1024ULL;
  size_t count = bytes / sizeof(Bucket);
  size_t pow2 = 1;
  while ((pow2 << 1) <= count) pow2 <<= 1;
  buckets_ = std::make_unique<Bucket[]>(pow2);
  mask_ = pow2 - 1;
  gen_ = 0;
}

void TranspositionTable::clear() {
  if (!buckets_) return;
  const size_t n = mask_ + 1;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < BucketSize; ++j) {
      buckets_[i].slots[j].keyXor.store(0, std::memory_order_relaxed);
      buckets_[i].slots[j].data.store(0, std::memory_order_relaxed);
    }
  }
  gen_ = 0;
}

TTProbe TranspositionTable::probe(uint64_t key, int ply) const {
  TTProbe out{};
  const Bucket& b = buckets_[key & mask_];
  for (size_t j = 0; j < BucketSize; ++j) {
    uint64_t kx = b.slots[j].keyXor.load(std::memory_order_relaxed);
    uint64_t d = b.slots[j].data.load(std::memory_order_relaxed);
    if (d != 0 && (kx ^ d) == key) {
      uint8_t g = 0;
      unpackTTData(d, out.move, out.score, out.depth, out.bound, g);
      out.score = scoreFromTT(out.score, ply);
      out.hit = true;
      return out;
    }
  }
  return out;
}

void TranspositionTable::store(uint64_t key, Move m, int score, int depth, int bound, int ply) {
  Bucket& b = buckets_[key & mask_];
  const int ttScore = scoreToTT(score, ply);
  size_t replaceIdx = 0;
  int lowestPriority = 1000000;

  for (size_t j = 0; j < BucketSize; ++j) {
    uint64_t kx = b.slots[j].keyXor.load(std::memory_order_relaxed);
    uint64_t d = b.slots[j].data.load(std::memory_order_relaxed);
    if (d == 0) {
      replaceIdx = j;
      break;
    }
    Move om{};
    int osc = 0, od = -1, ob = 0;
    uint8_t og = 0;
    unpackTTData(d, om, osc, od, ob, og);
    if ((kx ^ d) == key) {
      if (m.from < 0) m = om;  // Preserve best move if this update has none.
      if (bound != BoundExact && og == gen_ && depth + 3 < od) return;
      uint64_t nd = packTTData(m, ttScore, depth, bound, gen_);
      b.slots[j].data.store(nd, std::memory_order_relaxed);
      b.slots[j].keyXor.store(key ^ nd, std::memory_order_relaxed);
      return;
    }
    int priority = (og == gen_ ? 256 : 0) + od;
    if (priority < lowestPriority) {
      lowestPriority = priority;
      replaceIdx = j;
    }
  }
  uint64_t nd = packTTData(m, ttScore, depth, bound, gen_);
  b.slots[replaceIdx].data.store(nd, std::memory_order_relaxed);
  b.slots[replaceIdx].keyXor.store(key ^ nd, std::memory_order_relaxed);
}

Search::Search(std::atomic<bool>& stop, size_t hashMb) : stop_(stop), tt_(hashMb) {}

Result Search::run(State& s, Limits limits) {
  using Clock = std::chrono::steady_clock;
  const auto searchStart = Clock::now();
  const auto deadline = searchStart + std::chrono::milliseconds(std::max<int64_t>(0, limits.ms));

  if (s.net != lastNet_ || limits.qdepth != lastQDepth_ || s.advance != lastAdvance_ ||
      limits.fastQLeaf != lastFastQLeaf_) {
    tt_.clear();
    lastNet_ = s.net;
    lastQDepth_ = limits.qdepth;
    lastAdvance_ = s.advance;
    lastFastQLeaf_ = limits.fastQLeaf;
  } else {
    tt_.newSearch();
  }

  Result empty{};
  auto moves = generateLegal(s.pos);
  auto end = s.status(!moves.empty());
  if (end.end != GameEnd::Playing || s.drawnByHistory()) {
    empty.score = terminalScore(end, s.pos.sideToMove, 0);
    return empty;
  }

  LMRTable lmrTbl;
  lmrTbl.init(limits.params.lmrBase, limits.params.lmrDiv);

  std::atomic<bool> smpStop{false};
  Worker mainW(stop_, smpStop, tt_, limits, lmrTbl, deadline, /*mainThread=*/true);
  mainW.rootHistSize = s.history.size();
  mainW.result.move = moves.front();

  std::vector<std::unique_ptr<Worker>> helperWorkers;
  std::vector<std::thread> helperThreads;
  std::atomic<int64_t> sharedTotal{0};

  try {
    // Detect immediate 1-ply wins (including quiet baring/stalemate) with NNUE detached.
    {
      struct SuspendNet {
        State& state;
        const Network* prev;
        explicit SuspendNet(State& st) : state(st), prev(st.net) { state.net = nullptr; }
        ~SuspendNet() { state.net = prev; }
      } suspend(s);
      for (Move m : moves) {
        mainW.countNode();
        auto u = s.make(m);
        auto child = s.status(hasLegalMove(s.pos));
        s.undo(u);
        if (child.winner == s.pos.sideToMove) {
          mainW.result.move = m;
          mainW.result.score = Win - 1;
          mainW.result.depth = 1;
          return mainW.result;
        }
      }
    }

    // Launch Lazy SMP helper threads when searching multi-threaded beyond depth 1.
    const int nHelpers = (limits.threads > 1 && limits.depth > 1 && moves.size() > 1)
                             ? (limits.threads - 1)
                             : 0;
    if (nHelpers > 0) {
      if (limits.nodes) {
        sharedTotal.store(mainW.result.nodes, std::memory_order_relaxed);
        mainW.sharedNodes = &sharedTotal;
      }
      for (int tid = 1; tid <= nHelpers; ++tid) {
        auto hw = std::make_unique<Worker>(stop_, smpStop, tt_, limits, lmrTbl, deadline, /*mainThread=*/false);
        hw->rootHistSize = s.history.size();
        if (limits.nodes) hw->sharedNodes = &sharedTotal;
        Worker* ptr = hw.get();
        helperWorkers.push_back(std::move(hw));
        State localRoot = s;
        Move initPv = moves.front();
        helperThreads.emplace_back([ptr, localRoot, initPv, tid, maxD = limits.depth]() mutable {
          Move pv = initPv;
          int score = 0;
          try {
            for (int d = 1 + (tid % 2); d <= maxD; ++d) {
              if (d > 2 && ((d + tid) % 3 == 0)) continue;
              score = ptr->searchRootDepth(localRoot, d, pv, score, nullptr);
              if (std::abs(score) > 25000) break;
            }
          } catch (Stopped&) {}
        });
      }
    }

    std::vector<Move> inspected;
    Move firstRejected{};
    int firstScore = 0, firstDepth = 0;
    int prevIterScore = 0;
    Move prevIterMove{};

    for (int d = 1; d <= limits.depth;) {
      Move previous = mainW.result.move, pv = previous;
      int previousScore = mainW.result.score, previousDepth = mainW.result.depth;
      const auto* allowed = mainW.result.guardRejected.empty() ? nullptr : &moves;
      int v = mainW.searchRootDepth(s, d, pv, prevIterScore, allowed);

      mainW.result.move = pv;
      mainW.result.depth = d;
      mainW.result.score = v;

      if (limits.rootGuardNodes > 0 && mainW.result.guardNodes < 4LL * limits.rootGuardNodes &&
          (limits.ms < 0 || mainW.result.guardUs < limits.ms * 100) &&
          std::none_of(inspected.begin(), inspected.end(), [&](Move m) { return sameMove(m, pv); })) {
        inspected.push_back(pv);
        auto left = std::chrono::microseconds(limits.ms < 0 ? 0 : limits.ms * 100 - mainW.result.guardUs);
        if (mainW.guardRejects(s, pv, left)) {
          if (firstRejected.from < 0) {
            firstRejected = pv;
            firstScore = v;
            firstDepth = d;
          }
          moves.erase(std::find_if(moves.begin(), moves.end(), [&](Move m) { return sameMove(m, pv); }));
          if (moves.empty()) {
            mainW.result.move = firstRejected;
            mainW.result.score = firstScore;
            mainW.result.depth = firstDepth;
            break;
          }
          const bool keep = !sameMove(previous, pv);
          mainW.result.move = keep ? previous : moves.front();
          mainW.result.depth = keep ? previousDepth : 0;
          mainW.result.score = keep ? previousScore : 0;
          continue;
        }
      }

      if (std::abs(v) > 25000) break;

      // Adaptive soft time stop for Fischer / byoyomi clocks (disabled when MoveTimeMs > 0).
      if (limits.softMs > 0 && d >= 3) {
        auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - searchStart).count();
        const bool stableMove = sameMove(pv, prevIterMove);
        const bool scoreDropped = (d >= 4 && v + 40 < prevIterScore);
        if (elapsedMs >= limits.softMs && stableMove && !scoreDropped) break;
        if (elapsedMs >= limits.softMs * 3 / 2 && !scoreDropped) break;
      }

      prevIterScore = v;
      prevIterMove = pv;
      ++d;
    }
  } catch (Stopped&) {}

  smpStop.store(true, std::memory_order_relaxed);
  for (auto& t : helperThreads) t.join();
  for (auto& hw : helperWorkers) {
    mainW.result.nodes += hw->result.nodes;
    mainW.result.qnodes += hw->result.qnodes;
    mainW.result.hits += hw->result.hits;
  }
  return mainW.result;
}

}  // namespace chu::ab
