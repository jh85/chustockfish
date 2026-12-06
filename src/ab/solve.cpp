#include "solve.h"
#include "../attacks.h"
#include "../movegen.h"

namespace chu::ab {
namespace {
bool takesRoyal(const State& s, int sq) {
  if (sq < 0) return false;
  auto piece = s.pos.at(sq);
  return piece && colorOf(piece) != s.pos.sideToMove && isRoyal(roleOf(piece));
}
bool takesLastRoyals(const State& s, Move m) {
  int taken = int(takesRoyal(s, m.to)) + int(m.mid != m.to && takesRoyal(s, m.mid));
  return taken && taken == s.royals[!s.pos.sideToMove];
}

Proof searchProof(State& s, Color attacker, int depth, int64_t& remaining,
                  const std::function<bool()>* charge) {
  if (!remaining || (charge && !(*charge)())) return Proof::Unknown;
  --remaining;
  // At the horizon only terminal status matters; hasLegalMove stops at the first move.
  auto moves = depth ? generateLegal(s.pos) : std::vector<Move>{};
  auto status = s.status(depth ? !moves.empty() : hasLegalMove(s.pos));
  if (status.end != GameEnd::Playing)
    return status.winner == attacker ? Proof::Yes : Proof::NoWithinDepth;
  if (!depth || s.drawnByHistory()) return Proof::NoWithinDepth;
  const bool choose = s.pos.sideToMove == attacker;
  const auto decisive = choose ? Proof::Yes : Proof::NoWithinDepth;
  if (charge) {
    // A legal move taking every remaining enemy royal ends the game immediately.
    // An attack-map hit alone is insufficient, e.g. for restricted lion captures.
    for (Move m : moves) if (takesLastRoyals(s, m)) return decisive;
    if (depth == 3) {
      std::stable_partition(moves.begin(), moves.end(), [&](Move m) {
        Position child = s.pos;
        child.apply(m);
        return inCheck(child, child.sideToMove);
      });
    } else if (!choose) {
      std::stable_partition(moves.begin(), moves.end(), [&](Move m) {
        return isRoyal(roleOf(s.pos.at(m.from)));
      });
    }
  }
  for (Move m : moves) {
    auto u = s.make(m);
    auto answer = searchProof(s, attacker, depth - 1, remaining, charge);
    s.undo(u);
    if (answer == decisive || answer == Proof::Unknown) return answer;
  }
  return choose ? Proof::NoWithinDepth : Proof::Yes;
}
struct SuspendNet {
  State& s;
  const Network* net;
  AccStack* stack;
  DualAccStack* dstack;
  explicit SuspendNet(State& state)
      : s(state), net(state.net), stack(state.accStack), dstack(state.dualStack) {
    s.net = nullptr;
    s.accStack = nullptr;
    s.dualStack = nullptr;
  }
  ~SuspendNet() {
    s.net = net;
    s.accStack = stack;
    s.dualStack = dstack;
  }
};
}  // namespace

Proof solve(State& s, Color attacker, int depth, int64_t& remaining) {
  SuspendNet suspend(s);
  return searchProof(s, attacker, depth, remaining, nullptr);
}

Proof proveWinInThree(State& s, int64_t nodes, const std::function<bool()>& charge) {
  SuspendNet suspend(s);
  return searchProof(s, s.pos.sideToMove, 3, nodes, &charge);
}
}
