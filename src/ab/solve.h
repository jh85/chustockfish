#pragma once
#include "state.h"
#include <functional>

namespace chu::ab {
// Can the attacker force a terminal win in at most depth further plies?
// All legal moves are considered, including quiet replies and legal passes.
enum class Proof { Yes, NoWithinDepth, Unknown };
Proof solve(State& state, Color attacker, int depth, int64_t& remaining);
// Ordered three-ply verifier for the playing search. Returning false from
// charge stops the proof with Unknown. Both solvers restore the input state.
Proof proveWinInThree(State& state, int64_t nodes, const std::function<bool()>& charge);
}
