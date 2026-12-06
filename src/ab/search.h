#pragma once
#include "state.h"
#include <atomic>
#include <chrono>
#include <memory>

namespace chu::ab {
constexpr int Win = 30000;
struct Limits {
  int depth = 64, qdepth = 3;
  int64_t nodes = 0, ms = -1;
  bool pvs = false;
  int threads = 1;
  bool fastQLeaf = false;
  int rootGuardNodes = 0;  // Per proposed move, zero disables the three-ply guard.
};
struct Result {
  Move move{};
  int score = 0, depth = 0;
  int64_t nodes = 0, qnodes = 0, hits = 0;
  int64_t guardNodes = 0, guardUs = 0;
  int guardProbes = 0, guardUnknown = 0;
  std::vector<Move> guardRejected;
};
class Search {
 public:
  explicit Search(std::atomic<bool>& stop) : stop_(stop), table_(1 << 17) {}
  Result run(State& s, Limits limits);
 private:
  struct Entry {
    uint64_t key = 0;
    Move move{};
    int score = 0, depth = -1, bound = 0;
  };
  std::atomic<bool>& stop_;
  std::vector<Entry> table_;
  Limits limits_;
  Result result_;
  std::chrono::steady_clock::time_point deadline_;
  std::atomic<int64_t>* sharedNodes_ = nullptr;
  AccStack accStack_;
  DualAccStack dualStack_;
  void poll();
  void countNode();
  int splitRoot(State&, std::vector<Move>&, int depth, Move& pv,
                std::vector<std::unique_ptr<Search>>& helpers);
  bool guardRejects(State&, Move, std::chrono::microseconds timeLeft);
  int visit(State&, int depth, int ply, int alpha, int beta, Move* principal,
            const std::vector<Move>* allowedRootMoves = nullptr);
};
}
