#pragma once

#include "../position.h"
#include "../status.h"
#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace chu::ab {

// Two signed features per piece: shared role and role-square residual.
// Gote pieces use mirrored squares and negative signs.
constexpr int NarrowWidth = 16;
#ifdef CHU_NNUE_WIDE_WIDTH
constexpr int WideWidth = CHU_NNUE_WIDE_WIDTH;
#else
constexpr int WideWidth = 1024;
#endif
static_assert(WideWidth == 64 || WideWidth == 256 || WideWidth == 1024 || WideWidth == 2048);
constexpr int SquareBase = RoleCount, FlagBase = SquareBase + RoleCount * kSquares;
constexpr int Tempo = FlagBase + kSquares, Features = Tempo + 1;
constexpr int SquareRows = RoleCount * kSquares;
constexpr int LionDistanceRows = kFiles - 1;  // Chebyshev distances 1..11.
constexpr int HalfWide = WideWidth / 2;
constexpr int DualBaseFeatures = 2 * RoleCount * kSquares + kSquares;
constexpr int DualAuxPerPersp = 32;
using Acc = std::array<int32_t, WideWidth>;
struct Network {
  bool colorSeparated = false;
  bool lionRoyalDistance = false;
  bool fineReadout = false;
  bool dualNet = false;
  int width = NarrowWidth;
  int halfWidth = 0;
  int kingBuckets = 1;
  int auxPerPersp = 0;
  int dualL1 = 0;
  int dualL2 = 0;
  int layerStacks = 1;
  std::vector<int16_t> weights;
  std::array<int16_t, WideWidth> output{};
  static constexpr int MixUnits = 8, MixScale = 1024;
  std::vector<int16_t> mixWeights;
  std::array<int16_t, WideWidth> mixBias{};
  int mixUnits = 0;
  int stackUnits = 0;
  std::vector<int16_t> stackWeights;
  std::vector<int16_t> stackBias;
  // CHUNN008/009/010 two-perspective SCReLU + PSQT + King-bucket (+ phase layer stacks + optional tactical aux).
  std::vector<int16_t> ftWeights;
  std::array<int16_t, HalfWide> ftBias{};
  std::vector<int32_t> ftPsqt;
  std::vector<int8_t> dualL1Weights;
  std::vector<int32_t> dualL1Bias;
  std::vector<int8_t> dualL2Weights;
  std::vector<int32_t> dualL2Bias;
  std::vector<int16_t> dualOutWeights;
  std::vector<int32_t> dualOutBias;
  void load(const std::string& path);
  void add(Acc& acc, int feature, int sign) const;
  int score(const Acc& acc, int perspective = 1) const;
  int scoreDual(const int16_t* stmAcc, const int16_t* nstmAcc, int32_t psqtDiff,
                int stackIdx = 0, const uint8_t* auxStm = nullptr,
                const uint8_t* auxNstm = nullptr) const;
};

void computeDualAux(const Position& pos, uint8_t out[2][DualAuxPerPersp]);

int material(Role r);
int signedValue(uint8_t piece, int square, int advance);
uint64_t mix(uint64_t x);
uint64_t positionKey(const Position& p);

struct Undo {
  int squares[3], count = 0;
  uint8_t old[3];
  int flag;
  size_t historyStart;
  uint64_t context;
};

struct AccDelta {
  static constexpr int MaxTerms = 16;
  uint16_t features[MaxTerms]{};
  int8_t signs[MaxTerms]{};
  uint8_t count = 0;
};

struct alignas(64) AccFrame {
  Acc acc{};
  AccDelta delta{};
  bool computed = false;
};

struct AccStack {
  std::vector<AccFrame> frames;
  int top = 0;
  void reset(const Acc& root) {
    if (frames.empty()) frames.resize(128);
    frames[0].acc = root;
    frames[0].delta.count = 0;
    frames[0].computed = true;
    top = 0;
  }
};

struct alignas(64) DualAcc {
  std::array<int16_t, HalfWide> acc[2]{};
  int32_t psqt[2]{};
  uint8_t bucket[2]{};
};

struct DualDelta {
  static constexpr int MaxTerms = 10;
  int32_t features[MaxTerms]{};
  int8_t signs[MaxTerms]{};
  uint8_t count = 0;
};

struct alignas(64) DualAccFrame {
  DualAcc state{};
  DualDelta delta[2]{};
  bool computed[2]{};
  bool needsRefresh[2]{};
};

struct DualAccStack {
  std::vector<DualAccFrame> frames;
  int top = 0;
  void reset(const DualAcc& root) {
    if (frames.empty()) frames.resize(128);
    frames[0].state = root;
    frames[0].delta[0].count = 0;
    frames[0].delta[1].count = 0;
    frames[0].computed[0] = frames[0].computed[1] = true;
    frames[0].needsRefresh[0] = frames[0].needsRefresh[1] = false;
    top = 0;
  }
};

struct NullUndo {
  size_t historyStart = 0;
  uint64_t context = 0;
  bool pushedAcc = false;
};

struct State {
  Position pos;
  const Network* net;
  int advance;
  uint64_t key = 0, context = 0;
  int balance = 0, live[2]{}, royals[2]{}, totalPieces = 0;
  Acc acc{}, goteAcc{};
  DualAcc dualAcc{};
  AccStack* accStack = nullptr;
  DualAccStack* dualStack = nullptr;
  std::vector<uint64_t> history;
  size_t start = 0;

  State(const Position& p, const std::vector<uint64_t>& earlier = {},
        const Network* n = nullptr, int advanceBonus = 2);
  Undo make(Move m);
  void undo(const Undo& u);
  NullUndo makeNull();
  void undoNull(const NullUndo& u);
  int eval(bool leaf = false) const;
  StatusResult status(bool hasMoves) const;
  bool drawnByHistory() const;
  uint64_t ttKey() const;
 private:
  std::array<std::vector<uint8_t>, 2> lionSquares, royalSquares;
  void updateLionRoyal(int sq, Role role, Color owner, int sign);
  void addLionDistance(int lion, const std::vector<uint8_t>& targets, int sign);
  void piece(int sq, uint8_t pc, int sign);
  void flags(int sign);
  void refreshDual(DualAcc& dst, int persp) const;
};
}
