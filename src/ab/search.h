#pragma once
#include "state.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace chu::ab {

constexpr int Win = 30000;
constexpr int MaxPly = 128;

struct Limits {
  int depth = 64, qdepth = 6;
  int64_t nodes = 0, ms = -1, softMs = -1;
  bool pvs = true;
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

struct TTProbe {
  Move move{};
  int score = 0;
  int depth = -1;
  int bound = 0;  // 0=none, 1=lower, 2=upper, 3=exact
  bool hit = false;
};

// Lock-free 4-way bucketed transposition table (64 bytes per bucket = 1 cache line).
class TranspositionTable {
 public:
  explicit TranspositionTable(size_t mb = 16);
  void resize(size_t mb);
  void clear();
  void newSearch() { gen_ = static_cast<uint8_t>((gen_ + 1) & 63); }
  uint8_t gen() const { return gen_; }
  TTProbe probe(uint64_t key, int ply) const;
  void store(uint64_t key, Move m, int score, int depth, int bound, int ply);

 private:
  struct Slot {
    std::atomic<uint64_t> keyXor{0};
    std::atomic<uint64_t> data{0};
  };
  static constexpr size_t BucketSize = 4;
  struct alignas(64) Bucket {
    Slot slots[BucketSize];
  };
  std::unique_ptr<Bucket[]> buckets_;
  size_t mask_ = 0;
  uint8_t gen_ = 0;
};

class Search {
 public:
  explicit Search(std::atomic<bool>& stop, size_t hashMb = 16);
  void setHashMb(size_t mb) { tt_.resize(mb); resetConfig(); }
  void clear() { tt_.clear(); resetConfig(); }
  Result run(State& s, Limits limits);

 private:
  std::atomic<bool>& stop_;
  TranspositionTable tt_;
  const Network* lastNet_ = nullptr;
  int lastQDepth_ = -1;
  int lastAdvance_ = -1;
  bool lastFastQLeaf_ = false;
  void resetConfig() { lastNet_ = nullptr; lastQDepth_ = -1; lastAdvance_ = -1; }
};

}  // namespace chu::ab
