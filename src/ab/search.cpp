#include "search.h"
#include "solve.h"
#include "../attacks.h"
#include "../movegen.h"
#include <mutex>
#include <thread>

namespace chu::ab {
namespace {
constexpr int Inf = Win + 1;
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
bool same(Move a, Move b) {
  return a.from == b.from && a.mid == b.mid && a.to == b.to && a.promote == b.promote;
}
int packed(int v, int ply) {
  return v > 25000 ? v + ply : v < -25000 ? v - ply : v;
}
int terminal(const StatusResult& r, Color turn, int ply) {
  if (r.winner < 0) return 0;
  return r.winner == turn ? Win - ply : ply - Win;
}
struct Candidate { Move move; int rank; };
int captureGain(const State& s, Move m, int& takenRoyals) {
  int gain = 0;
  for (int sq : {m.mid, m.to}) {
    if (sq < 0 || sq == m.from || !s.pos.at(sq)) continue;
    auto r = roleOf(s.pos.at(sq));
    takenRoyals += isRoyal(r);
    gain += material(r);
  }
  return gain;
}
}
void Search::poll() {
  if (stop_.load(std::memory_order_relaxed) ||
      (limits_.nodes && result_.nodes >= limits_.nodes) ||
      (limits_.ms >= 0 && std::chrono::steady_clock::now() >= deadline_)) throw Stopped{};
}
void Search::countNode() {
  poll();
  if (sharedNodes_ && sharedNodes_->fetch_add(1, std::memory_order_relaxed) >= limits_.nodes)
    throw Stopped{};
  ++result_.nodes;
}
int Search::visit(State& s, int depth, int ply, int alpha, int beta, Move* principal,
                  const std::vector<Move>* allowedRootMoves) {
  countNode();
  bool q = depth <= 0;
  result_.qnodes += q;
  const bool frontier = q && -depth >= limits_.qdepth;
  // At the cap we still recognize last-royal captures, including two-step
  // moves. Both capture squares of a double are in the mover's direct
  // destinations. If any enemy royal is attacked, use the full legal list.
  const bool quietLeaf = limits_.fastQLeaf && frontier && !inCheck(s.pos, !s.pos.sideToMove);
  std::vector<Move> moves;
  if (!quietLeaf) moves = allowedRootMoves ? *allowedRootMoves : generateLegal(s.pos);
  auto end = s.status(quietLeaf ? hasLegalMove(s.pos) : !moves.empty());
  if (end.end != GameEnd::Playing) return terminal(end, s.pos.sideToMove, ply);
  if (s.drawnByHistory()) return 0;
  if (quietLeaf) return s.eval(true);
  uint64_t key = s.ttKey();
  auto& entry = table_[key % table_.size()];
  Move preferred = principal ? *principal : Move{};
  if (!q && entry.depth >= 0 && entry.key == key) {
    preferred = entry.move;
    if (entry.depth == depth && !principal) {
      int v = packed(entry.score, -ply);
      if (!entry.bound || (entry.bound > 0 && v >= beta) || (entry.bound < 0 && v <= alpha)) {
        ++result_.hits;
        return v;
      }
    }
  }
  const bool small = s.live[0] <= 2 || s.live[1] <= 2;
  const bool threatenedRoyal = q && !frontier && inCheck(s.pos, s.pos.sideToMove);
  int best = -Inf;
  int originalAlpha = alpha;
  std::vector<Candidate> ordered;
  for (Move m : moves) {
    int royals = 0;
    int gain = captureGain(s, m, royals);
    if (royals && royals == s.royals[!s.pos.sideToMove]) {
      if (principal) *principal = m;
      return Win - ply - 1;
    }
    if (frontier || (q && !threatenedRoyal && !small && !gain && !m.promote)) continue;
    int rank = gain ? 16 * gain - material(roleOf(s.pos.at(m.from))) : 0;
    if (m.promote) rank += material(static_cast<Role>(promoteRole(roleOf(s.pos.at(m.from))))) -
                            material(roleOf(s.pos.at(m.from)));
    if (same(m, preferred)) rank += 1000000;
    ordered.push_back({m, rank});
  }
  if (frontier) return s.eval(true);
  if (q && !threatenedRoyal && !small) {
    best = s.eval();
    alpha = std::max(alpha, best);
    if (alpha >= beta) return best;
  }
  std::stable_sort(ordered.begin(), ordered.end(), [](const Candidate& a, const Candidate& b) {
    return a.rank > b.rank;
  });
  Move bestMove;
  for (auto c : ordered) {
    Undo u = s.make(c.move);
    int v;
    try {
      if (limits_.pvs && !q && bestMove.from >= 0 && alpha + 1 < beta) {
        v = -visit(s, depth - 1, ply + 1, -alpha - 1, -alpha, nullptr);
        if (v > alpha && v < beta)
          v = -visit(s, depth - 1, ply + 1, -beta, -alpha, nullptr);
      } else v = -visit(s, depth - 1, ply + 1, -beta, -alpha, nullptr);
    } catch (Stopped&) {
      s.undo(u);
      throw;
    }
    s.undo(u);
    if (v > best) {
      best = v;
      bestMove = c.move;
      if (principal) *principal = bestMove;
    }
    alpha = std::max(alpha, best);
    if (alpha >= beta || best == Win - ply - 1) break;
  }
  if (!q && !allowedRootMoves) entry = {key, bestMove, packed(best, ply), depth,
                   best >= beta ? 1 : best <= originalAlpha ? -1 : 0};
  return best;
}
// Search the previous PV move first to establish a useful root bound.
// Each helper owns its TT, state and statistics. A stale alpha only costs
// work. A worker that beats its snapshot searched an exact root score.
int Search::splitRoot(State& root, std::vector<Move>& moves, int depth, Move& pv,
                      std::vector<std::unique_ptr<Search>>& helpers) {
  countNode();
  auto first = std::find_if(moves.begin(), moves.end(), [&](Move m) { return same(m,pv); });
  std::iter_swap(moves.begin(), first);
  int best;
  {
    ScopedLazyAcc lazy(root, accStack_, dualStack_);
    auto u = root.make(moves.front());
    try {
      best = -visit(root, depth-1, 1, -Inf, Inf, nullptr);
    } catch (Stopped&) {
      root.undo(u);
      throw;
    }
    root.undo(u);
  }
  size_t next = 1;
  size_t bestIdx = 0;
  std::atomic<bool> interrupted{false};
  std::mutex lock;
  auto work = [&](Search& worker) {
    State local = root;
    ScopedLazyAcc lazy(local, worker.accStack_, worker.dualStack_);
    try {
      while (!interrupted.load(std::memory_order_relaxed)) {
        size_t i;
        int alpha;
        {
          std::lock_guard<std::mutex> guard(lock);
          if (next >= moves.size()) break;
          i = next++;
          alpha = best;
        }
        auto undo = local.make(moves[i]);
        int value = -worker.visit(local, depth-1, 1, -Inf, -alpha, nullptr);
        local.undo(undo);
        if (value > alpha) {
          std::lock_guard<std::mutex> guard(lock);
          if (value > best || (value == best && i < bestIdx)) {
            best = value; bestIdx = i; pv = moves[i];
          }
        }
      }
    } catch (Stopped&) { interrupted = true; }
  };
  std::vector<std::thread> threads;
  for (auto& h : helpers) threads.emplace_back(work, std::ref(*h));
  work(*this);
  for (auto& t : threads) t.join();
  for (auto& h : helpers) {
    result_.nodes += h->result_.nodes;
    result_.qnodes += h->result_.qnodes;
    result_.hits += h->result_.hits;
    h->result_ = {};
  }
  if (interrupted) throw Stopped{};
  return best;
}
bool Search::guardRejects(State& s, Move move, std::chrono::microseconds timeLeft) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  const auto end = limits_.ms < 0 ? Clock::time_point::max() : std::min(deadline_, start + timeLeft);
  auto charge = [&] {
    if (Clock::now() >= end) return false;
    try { countNode(); } catch (Stopped&) { return false; }
    ++result_.guardNodes;
    return true;
  };
  auto u = s.make(move);
  const int64_t budget = std::min<int64_t>(limits_.rootGuardNodes, 4LL * limits_.rootGuardNodes - result_.guardNodes);
  auto proof = proveWinInThree(s, budget, charge);
  s.undo(u);
  ++result_.guardProbes;
  result_.guardUnknown += proof == Proof::Unknown;
  result_.guardUs += std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
  if (proof == Proof::Yes) result_.guardRejected.push_back(move);
  return proof == Proof::Yes;
}

Result Search::run(State& s, Limits limits) {
  limits_ = limits;
  result_ = {};
  // Scores depend on horizon, evaluator and search configuration.
  // A Search object can serve successive unrelated analysis requests.
  deadline_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max<int64_t>(0, limits.ms));
  std::fill(table_.begin(), table_.end(), Entry{});
  auto moves = generateLegal(s.pos);
  auto end = s.status(!moves.empty());
  if (end.end != GameEnd::Playing || s.drawnByHistory()) {
    result_.score = terminal(end, s.pos.sideToMove, 0);
    return result_;
  }
  result_.move = moves.front();
  try {
    // Also detect quiet baring/stalemating wins, even if ordering would
    // otherwise spend the whole first iteration on a noisy capture.
    {
      struct SuspendNet {
        State& state;
        const Network* prev;
        explicit SuspendNet(State& st) : state(st), prev(st.net) { state.net = nullptr; }
        ~SuspendNet() { state.net = prev; }
      } suspend(s);
      for (Move m : moves) {
        countNode();
        auto u = s.make(m);
        auto child = s.status(!generateLegal(s.pos).empty());
        s.undo(u);
        if (child.winner == s.pos.sideToMove) {
          result_.move = m;
          result_.score = Win - 1;
          result_.depth = 1;
          return result_;
        }
      }
    }
    std::atomic<int64_t> total{result_.nodes};
    std::vector<std::unique_ptr<Search>> helpers;
    for (int i = 1; i < std::min<int>(limits.threads, moves.size()); ++i) {
      auto helper = std::make_unique<Search>(stop_);
      helper->limits_ = limits;
      helper->deadline_ = deadline_;
      helpers.push_back(std::move(helper));
    }
    if (!helpers.empty() && limits.nodes) {
      sharedNodes_ = &total;
      for (auto& helper : helpers) helper->sharedNodes_ = &total;
    }
    std::vector<Move> inspected;
    Move firstRejected;
    int firstScore = 0, firstDepth = 0;
    for (int d = 1; d <= limits.depth;) {
      Move previous = result_.move, pv = previous;
      int previousScore = result_.score, previousDepth = result_.depth;
      const auto* allowed = result_.guardRejected.empty() ? nullptr : &moves;
      int v;
      if (helpers.empty()) {
        ScopedLazyAcc lazy(s, accStack_, dualStack_);
        v = visit(s, d, 0, -Inf, Inf, &pv, allowed);
      } else {
        v = splitRoot(s, moves, d, pv, helpers);
      }
      // If the proof runs out of time, this completed iteration is playable.
      result_.move = pv;
      result_.depth = d;
      result_.score = v;
      if (limits.rootGuardNodes > 0 && result_.guardNodes < 4LL * limits.rootGuardNodes &&
          (limits.ms < 0 || result_.guardUs < limits.ms * 100) &&
          std::none_of(inspected.begin(), inspected.end(), [&](Move m) { return same(m,pv); })) {
        inspected.push_back(pv);
        auto left = std::chrono::microseconds(limits.ms < 0 ? 0 : limits.ms * 100 - result_.guardUs);
        if (guardRejects(s, pv, left)) {
          if (firstRejected.from < 0) { firstRejected = pv; firstScore = v; firstDepth = d; }
          moves.erase(std::find_if(moves.begin(), moves.end(), [&](Move m) { return same(m,pv); }));
          if (moves.empty()) {
            result_.move = firstRejected;
            result_.score = firstScore;
            result_.depth = firstDepth;
            break;
          }
          // Re-search this depth without the refuted move. Preserve an earlier
          // completed choice if possible, or an unrefuted legal fallback on stop.
          const bool keep = !same(previous,pv);
          result_.move = keep ? previous : moves.front();
          result_.depth = keep ? previousDepth : 0;
          result_.score = keep ? previousScore : 0;
          continue;
        }
      }
      if (std::abs(v) > 25000) break;
      ++d;
    }
  } catch (Stopped&) {}
  sharedNodes_ = nullptr;
  return result_;
}
}
