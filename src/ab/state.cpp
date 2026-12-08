#include "state.h"
#include "../attacks.h"
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#ifdef __AVX512VNNI__
#include <immintrin.h>
#endif

namespace chu::ab {
void Network::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  char magic[8];
  if (!in.read(magic, 8))
    throw std::runtime_error("invalid NNUE header: " + path);
  auto readU16 = [&] {
    unsigned char b[2];
    if (!in.read(reinterpret_cast<char*>(b), 2)) throw std::runtime_error("truncated NNUE");
    return b[0] + 256 * b[1];
  };
  std::string version(magic, 8);
  if (version == "CHUNN008" || version == "CHUNN009" || version == "CHUNN010") {
    const bool isV9 = (version == "CHUNN009");
    const bool isV10 = (version == "CHUNN010");
    auto readI32 = [&] {
      unsigned char b[4];
      if (!in.read(reinterpret_cast<char*>(b), 4)) throw std::runtime_error("truncated NNUE");
      uint32_t v = uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
      int32_t out;
      std::memcpy(&out, &v, 4);
      return out;
    };
    const int loadedHalf = readU16();
    const int loadedBuckets = readU16();
    const int loadedBase = readU16();
    const int loadedAux = isV10 ? readU16() : 0;
    const int loadedL1 = readU16();
    const int loadedL2 = readU16();
    const int loadedStacks = (isV9 || isV10) ? readU16() : 1;
    const int qa = readU16();
    const int qw = readU16();
    const int psqtScale = readU16();
    const bool ok = (loadedHalf == NarrowWidth / 2 || loadedHalf == HalfWide)
                 && (loadedBuckets == 1 || loadedBuckets == 16 || (isV10 && loadedBuckets == 18))
                 && loadedBase == DualBaseFeatures
                 && (loadedAux == 0 || (isV10 && loadedAux == DualAuxPerPersp))
                 && loadedL1 >= 1 && loadedL1 <= 32
                 && loadedL2 >= 1 && loadedL2 <= 32
                 && (loadedStacks == 1 || loadedStacks == 4 || loadedStacks == 8)
                 && qa == 256 && qw == 64 && psqtScale == 256;
    if (!ok) throw std::runtime_error("unsupported CHUNN008/009/010 dimensions or scales");
    const size_t totalRows = size_t(loadedBuckets) * size_t(loadedBase);
    std::vector<int16_t> loadedFt(totalRows * size_t(loadedHalf));
    if (!in.read(reinterpret_cast<char*>(loadedFt.data()), std::streamsize(loadedFt.size() * 2)))
      throw std::runtime_error("truncated CHUNN008/009/010 ftWeights");
    std::array<int16_t, HalfWide> loadedFtBias{};
    if (!in.read(reinterpret_cast<char*>(loadedFtBias.data()), std::streamsize(loadedHalf * 2)))
      throw std::runtime_error("truncated CHUNN008/009/010 ftBias");
    std::vector<int32_t> loadedPsqt(totalRows);
    if (!in.read(reinterpret_cast<char*>(loadedPsqt.data()), std::streamsize(totalRows * 4)))
      throw std::runtime_error("truncated CHUNN008/009/010 ftPsqt");
    const size_t sL1W = size_t(loadedL1) * size_t(2 * loadedHalf + 2 * loadedAux);
    const size_t sL2W = size_t(loadedL2) * size_t(loadedL1);
    std::vector<int8_t> loadedL1W(size_t(loadedStacks) * sL1W);
    std::vector<int32_t> loadedL1B(size_t(loadedStacks) * size_t(loadedL1));
    std::vector<int8_t> loadedL2W(size_t(loadedStacks) * sL2W);
    std::vector<int32_t> loadedL2B(size_t(loadedStacks) * size_t(loadedL2));
    std::vector<int16_t> loadedOutW(size_t(loadedStacks) * size_t(loadedL2));
    std::vector<int32_t> loadedOutB(static_cast<size_t>(loadedStacks));
    for (int st = 0; st < loadedStacks; ++st) {
      if (!in.read(reinterpret_cast<char*>(loadedL1W.data() + size_t(st) * sL1W), std::streamsize(sL1W)))
        throw std::runtime_error("truncated CHUNN008/009/010 l1Weights");
      for (int i = 0; i < loadedL1; ++i) loadedL1B[size_t(st) * loadedL1 + i] = readI32();
      if (!in.read(reinterpret_cast<char*>(loadedL2W.data() + size_t(st) * sL2W), std::streamsize(sL2W)))
        throw std::runtime_error("truncated CHUNN008/009/010 l2Weights");
      for (int i = 0; i < loadedL2; ++i) loadedL2B[size_t(st) * loadedL2 + i] = readI32();
      if (!in.read(reinterpret_cast<char*>(loadedOutW.data() + size_t(st) * loadedL2), std::streamsize(loadedL2 * 2)))
        throw std::runtime_error("truncated CHUNN008/009/010 outWeights");
      loadedOutB[st] = readI32();
    }
    if (in.peek() != EOF) throw std::runtime_error("unexpected CHUNN008/009/010 payload");
    for (int16_t w : loadedFt)
      if (w < -320 || w > 320) throw std::runtime_error("CHUNN008/009/010 ftWeight exceeds int16 accumulator bound");
    for (int i = 0; i < loadedHalf; ++i)
      if (loadedFtBias[i] < -512 || loadedFtBias[i] > 512)
        throw std::runtime_error("CHUNN008/009/010 ftBias exceeds int16 accumulator bound");
    weights.clear();
    mixWeights.clear();
    stackWeights.clear();
    stackBias.clear();
    mixUnits = 0;
    stackUnits = 0;
    colorSeparated = false;
    lionRoyalDistance = false;
    fineReadout = false;
    dualNet = true;
    width = 2 * loadedHalf;
    halfWidth = loadedHalf;
    kingBuckets = loadedBuckets;
    auxPerPersp = loadedAux;
    dualL1 = loadedL1;
    dualL2 = loadedL2;
    layerStacks = loadedStacks;
    ftWeights = std::move(loadedFt);
    ftBias = loadedFtBias;
    ftPsqt = std::move(loadedPsqt);
    dualL1Weights = std::move(loadedL1W);
    dualL1Bias = std::move(loadedL1B);
    dualL2Weights = std::move(loadedL2W);
    dualL2Bias = std::move(loadedL2B);
    dualOutWeights = std::move(loadedOutW);
    dualOutBias = std::move(loadedOutB);
    return;
  }
  const bool distance = version == "CHUNN004";
  const bool mixed = version == "CHUNN006" || version == "CHUNN007";
  const bool stacked = version == "CHUNN007";
  const bool fine = mixed || version == "CHUNN005";
  bool split = false;
  int loadedWidth = NarrowWidth;
  int rows = Features;
  int loadedMixUnits = 0, loadedStackUnits = 0;
  if (version == "CHUNN002" || version == "CHUNN003" || distance || fine) {
    const int layout = readU16();
    loadedWidth = readU16();
    split = layout == 2;
    const bool supported = (version == "CHUNN002" && split && loadedWidth == NarrowWidth)
                        || (version == "CHUNN003" && (layout == 1 || split) && (loadedWidth == 64 || loadedWidth == WideWidth))
                        || (distance && layout == 3 && loadedWidth == NarrowWidth)
                        || (version == "CHUNN005" && layout == 1 && (loadedWidth == NarrowWidth || loadedWidth == 64 || loadedWidth == WideWidth))
                        || ((version == "CHUNN006" || stacked) && layout == 1 && loadedWidth == WideWidth);
    if (split) rows += SquareRows;
    if (distance) rows += LionDistanceRows;
    if (!supported || readU16() != rows ||
        readU16() != 256 || readU16() != (fine ? 2048 : 128))
      throw std::runtime_error("unsupported NNUE feature set, dimensions or scales");
    if (mixed) {
      loadedMixUnits = readU16();
      if (stacked) loadedStackUnits = readU16();
      if ((!stacked && loadedMixUnits != MixUnits) || loadedMixUnits < 1 ||
          loadedMixUnits + loadedStackUnits >= WideWidth ||
          readU16() != MixScale || (stacked && loadedStackUnits < 1))
        throw std::runtime_error("unsupported NNUE mixer dimensions or scale");
    }
  } else if (version != "CHUNN001") {
    throw std::runtime_error("unknown NNUE version");
  }
  auto read = [&] {
    int v = readU16();
    return v < 32768 ? v : v - 65536;
  };
  std::vector<int16_t> loaded(rows * loadedWidth);
  std::array<int16_t, WideWidth> head{};
  for (auto& w : loaded) w = read();
  std::vector<int16_t> mixer;
  std::vector<int16_t> biases;
  std::vector<int16_t> stackedWeights, stackedBias;
  if (mixed) {
    head[0] = read();  // Frozen material bypass.
    mixer.resize(loadedMixUnits * loadedWidth);
    biases.resize(loadedMixUnits);
    for (int unit = 0; unit < loadedMixUnits; ++unit)
      for (int i = 1; i < loadedWidth; ++i) mixer[unit * loadedWidth + i] = read();
    for (auto& bias : biases) bias = read();
    for (int unit = 0; unit < loadedMixUnits; ++unit) {
      int64_t bound = int64_t(std::abs(int(biases[unit]))) * MixScale;
      for (int i = 1; i < loadedWidth; ++i)
        bound += 256LL * std::abs(int(mixer[unit * loadedWidth + i]));
      if (bound > std::numeric_limits<int32_t>::max())
        throw std::runtime_error("NNUE mixer exceeds 32-bit accumulation range");
      if (!stacked) head[unit + 1] = read();
    }
    if (stacked) {
      stackedWeights.resize(loadedStackUnits * loadedMixUnits);
      stackedBias.resize(loadedStackUnits);
      for (auto& w : stackedWeights) w = read();
      for (auto& bias : stackedBias) bias = read();
      for (int unit = 0; unit < loadedStackUnits; ++unit) {
        int64_t bound = int64_t(std::abs(int(stackedBias[unit]))) * MixScale;
        for (int i = 0; i < loadedMixUnits; ++i)
          bound += 256LL * std::abs(int(stackedWeights[unit * loadedMixUnits + i]));
        if (bound > std::numeric_limits<int32_t>::max())
          throw std::runtime_error("NNUE second mixer exceeds 32-bit accumulation range");
        head[unit + 1] = read();
      }
    }
  } else {
    for (int i = 0; i < loadedWidth; ++i) head[i] = read();
  }
  if (in.peek() != EOF) throw std::runtime_error("unexpected NNUE payload");
  weights = std::move(loaded);
  output = head;
  mixWeights = std::move(mixer);
  mixBias.fill(0);
  std::copy(biases.begin(), biases.end(), mixBias.begin());
  mixUnits = loadedMixUnits;
  stackUnits = loadedStackUnits;
  stackWeights = std::move(stackedWeights);
  stackBias = std::move(stackedBias);
  colorSeparated = split;
  lionRoyalDistance = distance;
  fineReadout = fine;
  dualNet = false;
  halfWidth = 0;
  kingBuckets = 1;
  auxPerPersp = 0;
  dualL1 = 0;
  dualL2 = 0;
  layerStacks = 1;
  ftWeights.clear();
  ftPsqt.clear();
  width = loadedWidth;
}
template<int N>
static void addRow(Acc& a, const int16_t* __restrict__ row, int sign) {
  int32_t* __restrict__ dst = a.data();
  if (sign == 1) {
    for (int i = 0; i < N; ++i) dst[i] += row[i];
  } else if (sign == -1) {
    for (int i = 0; i < N; ++i) dst[i] -= row[i];
  } else {
    for (int i = 0; i < N; ++i) dst[i] += sign * row[i];
  }
}
struct FeatureBatch {
  static constexpr int MaxTerms = 20;
  uint16_t features[MaxTerms];
  const int16_t* rows[MaxTerms];
  int signs[MaxTerms];
  int n = 0;
  void push(const Network& net, int feature, int sign) {
    const uint16_t f = static_cast<uint16_t>(feature);
    for (int k = 0; k < n; ++k) {
      if (features[k] == f) {
        signs[k] += sign;
        return;
      }
    }
    features[n] = f;
    rows[n] = net.weights.data() + feature * net.width;
    signs[n] = sign;
    ++n;
  }
  template<int N>
  void apply(Acc& a) const {
    static_assert(N == NarrowWidth || N % 64 == 0);
    const int16_t* r[MaxTerms];
    int s[MaxTerms];
    int m = 0;
    for (int k = 0; k < n; ++k) {
      if (signs[k] != 0) { r[m] = rows[k]; s[m] = signs[k]; ++m; }
    }
    if (!m) return;
    int32_t* __restrict__ dst = a.data();
    constexpr int Tile = N < 64 ? N : 64;
    for (int base = 0; base < N; base += Tile) {
      int32_t tmp[Tile];
      for (int j = 0; j < Tile; ++j) tmp[j] = dst[base + j];
      for (int k = 0; k < m; ++k) {
        const int16_t* __restrict__ rk = r[k] + base;
        const int sk = s[k];
        if (sk == 1) {
          for (int j = 0; j < Tile; ++j) tmp[j] += rk[j];
        } else if (sk == -1) {
          for (int j = 0; j < Tile; ++j) tmp[j] -= rk[j];
        } else if (sk == 2) {
          for (int j = 0; j < Tile; ++j) tmp[j] += 2 * int32_t(rk[j]);
        } else if (sk == -2) {
          for (int j = 0; j < Tile; ++j) tmp[j] -= 2 * int32_t(rk[j]);
        } else {
          for (int j = 0; j < Tile; ++j) tmp[j] += sk * int32_t(rk[j]);
        }
      }
      for (int j = 0; j < Tile; ++j) dst[base + j] = tmp[j];
    }
  }
  void toDelta(AccDelta& out) const {
    uint8_t m = 0;
    for (int k = 0; k < n; ++k) {
      if (signs[k] != 0) {
        out.features[m] = features[k];
        out.signs[m] = static_cast<int8_t>(signs[k]);
        ++m;
      }
    }
    out.count = m;
  }
};
template<int N>
static void applyFromParent(const int16_t* weights, Acc& dstAcc, const Acc& srcAcc, const AccDelta& d) {
  static_assert(N == NarrowWidth || N % 64 == 0);
  const int32_t* __restrict__ src = srcAcc.data();
  int32_t* __restrict__ dst = dstAcc.data();
  if (!d.count) {
    for (int i = 0; i < N; ++i) dst[i] = src[i];
    return;
  }
  const int16_t* rows[AccDelta::MaxTerms];
  for (int k = 0; k < d.count; ++k) rows[k] = weights + int(d.features[k]) * N;
  constexpr int Tile = N < 64 ? N : 64;
  for (int base = 0; base < N; base += Tile) {
    int32_t tmp[Tile];
    for (int j = 0; j < Tile; ++j) tmp[j] = src[base + j];
    for (int k = 0; k < d.count; ++k) {
      const int16_t* __restrict__ rk = rows[k] + base;
      const int sk = d.signs[k];
      if (sk == 1) {
        for (int j = 0; j < Tile; ++j) tmp[j] += rk[j];
      } else if (sk == -1) {
        for (int j = 0; j < Tile; ++j) tmp[j] -= rk[j];
      } else if (sk == 2) {
        for (int j = 0; j < Tile; ++j) tmp[j] += 2 * int32_t(rk[j]);
      } else if (sk == -2) {
        for (int j = 0; j < Tile; ++j) tmp[j] -= 2 * int32_t(rk[j]);
      } else {
        for (int j = 0; j < Tile; ++j) tmp[j] += sk * int32_t(rk[j]);
      }
    }
    for (int j = 0; j < Tile; ++j) dst[base + j] = tmp[j];
  }
}
template<int N, bool StoreDst>
static int64_t applyFromParentAndDot(const int16_t* weights, Acc* dstAcc, const Acc& srcAcc,
                                     const AccDelta& d, const std::array<int16_t, WideWidth>& out) {
  static_assert(N == NarrowWidth || N % 64 == 0);
  const int32_t* __restrict__ src = srcAcc.data();
  int32_t* __restrict__ dst = StoreDst ? dstAcc->data() : nullptr;
  const int16_t* rows[AccDelta::MaxTerms];
  for (int k = 0; k < d.count; ++k) rows[k] = weights + int(d.features[k]) * N;
  int64_t sum = 0;
  int32_t a0 = 0;
  constexpr int Tile = N < 64 ? N : 64;
  for (int base = 0; base < N; base += Tile) {
    int32_t tmp[Tile];
    for (int j = 0; j < Tile; ++j) tmp[j] = src[base + j];
    for (int k = 0; k < d.count; ++k) {
      const int16_t* __restrict__ rk = rows[k] + base;
      const int sk = d.signs[k];
      if (sk == 1) {
        for (int j = 0; j < Tile; ++j) tmp[j] += rk[j];
      } else if (sk == -1) {
        for (int j = 0; j < Tile; ++j) tmp[j] -= rk[j];
      } else if (sk == 2) {
        for (int j = 0; j < Tile; ++j) tmp[j] += 2 * int32_t(rk[j]);
      } else if (sk == -2) {
        for (int j = 0; j < Tile; ++j) tmp[j] -= 2 * int32_t(rk[j]);
      } else {
        for (int j = 0; j < Tile; ++j) tmp[j] += sk * int32_t(rk[j]);
      }
    }
    if (base == 0) a0 = tmp[0];
    int32_t chunk = 0;
    for (int j = 0; j < Tile; ++j) {
      if constexpr (StoreDst) dst[base + j] = tmp[j];
      const int32_t v = std::clamp(tmp[j], -256, 256);
      chunk += v * int32_t(out[base + j]);
    }
    sum += chunk;
  }
  sum += int64_t(std::clamp(a0, -32768, 32768)) * out[0]
       - int64_t(std::clamp(a0, -256, 256)) * out[0];
  return sum;
}
template<int N>
static int64_t linearDot(const Acc& a, const std::array<int16_t, WideWidth>& out) {
  static_assert(N == NarrowWidth || N % 64 == 0);
  int64_t sum = int64_t(std::clamp(a[0], -32768, 32768)) * out[0]
              - int64_t(std::clamp(a[0], -256, 256)) * out[0];
  constexpr int Tile = N < 64 ? N : 64;
  // Each tile sums at most 64 * 256 * 32768 = 536,870,912 < INT32_MAX.
  for (int base = 0; base < N; base += Tile) {
    int32_t chunk = 0;
    for (int j = 0; j < Tile; ++j) {
      const int32_t v = std::clamp(a[base + j], -256, 256);
      chunk += v * int32_t(out[base + j]);
    }
    sum += chunk;
  }
  return sum;
}
void Network::add(Acc& a, int feature, int sign) const {
  const auto* row = weights.data() + feature * width;
  if (width == NarrowWidth) addRow<NarrowWidth>(a, row, sign);
  else if (width == 64) addRow<64>(a, row, sign);
  else addRow<WideWidth>(a, row, sign);
}
int Network::score(const Acc& a, int perspective) const {
  if (!mixWeights.empty()) {
    const int firstUnits = mixUnits ? mixUnits : MixUnits;
    // The accumulator is absolute; orient inputs before the asymmetric activation.
    std::array<int16_t, WideWidth> clipped;
    clipped[0] = 0;
    for (int i = 1; i < WideWidth; ++i)
      clipped[i] = perspective * std::clamp(a[i], -256, 256);
    int64_t sum = int64_t(perspective * std::clamp(a[0], -32768, 32768)) * output[0];
    std::array<int, WideWidth> first{};
    for (int unit = 0; unit < firstUnits; ++unit) {
      const int16_t* row = mixWeights.data() + unit * WideWidth;
      int32_t z = mixBias[unit] * MixScale;
      for (int i = 0; i < WideWidth; ++i) z += int32_t(clipped[i]) * row[i];
      first[unit] = 2 * (std::clamp(z, 0, 256 * MixScale) / MixScale) - 256;
    }
    if (stackUnits) {
      for (int unit = 0; unit < stackUnits; ++unit) {
        int32_t z = stackBias[unit] * MixScale;
        const int16_t* row = stackWeights.data() + unit * firstUnits;
        for (int i = 0; i < firstUnits; ++i) z += first[i] * row[i];
        const int gate = 2 * (std::clamp(z, 0, 256 * MixScale) / MixScale) - 256;
        sum += int64_t(gate) * output[unit + 1];
      }
    } else {
      for (int unit = 0; unit < firstUnits; ++unit)
        sum += int64_t(first[unit]) * output[unit + 1];
    }
    return int(std::clamp<int64_t>(sum * 100 / (256 * 2048), -24000, 24000));
  }
  const int64_t sum = (width == NarrowWidth) ? linearDot<NarrowWidth>(a, output)
                    : (width == 64)          ? linearDot<64>(a, output)
                                             : linearDot<WideWidth>(a, output);
  const auto cp = fineReadout ? sum * 100 / (256 * 2048) : sum * 100 / (256 * 128);
  return perspective * int(std::clamp<int64_t>(cp, -24000, 24000));
}
int material(Role r) {
  static constexpr int values[] = {
    100,320,140,360,520,550,240,310,310,330,400,480,630,820,860,1020,
    480,450,3200,2100,1550,400,740,450,750,950,1050,520,550,630,650,
    820,860,1020,1360,1470,2100,1550,3200};
  static_assert(std::size(values) == RoleCount);
  return values[r];
}
int signedValue(uint8_t pc, int sq, int advance) {
  const bool white = colorOf(pc) == Gote;
  const Role role = roleOf(pc);
  int progress = white ? sqY(sq) : 11 - sqY(sq);
  int value = material(role) + (isRoyal(role) ? 0 : progress * advance);
  if ((role == Pawn || role == Lance) && progress == 11) value = 0;
  return white ? -value : value;
}
uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
static uint64_t flagKey(const Position& p) {
  return mix(20000 + 2 * (p.lastLionCapture + 1) + p.sideToMove + 300 * int(p.rules));
}
uint64_t positionKey(const Position& p) {
  auto h = flagKey(p);
  for (int sq = 0; sq < kSquares; ++sq)
    if (p.at(sq)) h ^= mix(p.at(sq) * kSquares + sq);
  return h;
}
void State::addLionDistance(int lion, const std::vector<uint8_t>& targets, int sign) {
  if (targets.empty()) return;
  int nearest = LionDistanceRows;
  for (int target : targets) nearest = std::min(nearest, dist(lion, target));
  net->add(acc, Features + nearest - 1, sign);
}

void State::updateLionRoyal(int sq, Role role, Color owner, int sign) {
  const int ownerSign = owner == Sente ? 1 : -1;
  const bool lion = isLion(role);
  auto& squares = lion ? lionSquares[owner] : royalSquares[owner];
  if (lion) {
    addLionDistance(sq, royalSquares[!owner], sign * ownerSign);
  } else {
    // Remove the old nearest-target rows for enemy lions before changing their target set.
    for (int enemy : lionSquares[!owner]) addLionDistance(enemy, squares, ownerSign);
  }
  if (sign > 0) squares.push_back(static_cast<uint8_t>(sq));
  else squares.erase(std::find(squares.begin(), squares.end(), sq));
  if (!lion)
    for (int enemy : lionSquares[!owner]) addLionDistance(enemy, squares, -ownerSign);
}

void State::piece(int sq, uint8_t pc, int sign) {
  if (!pc) return;
  auto c = colorOf(pc);
  auto r = roleOf(pc);
  key ^= mix(pc * kSquares + sq);
  balance += sign * signedValue(pc, sq, advance);
  royals[c] += sign * isRoyal(r);
  live[c] += sign * !((r == Pawn || r == Lance) && sqY(sq) == backrankY(c));
  totalPieces += sign;
  if (net) {
    if (net->lionRoyalDistance && (isLion(r) || isRoyal(r))) updateLionRoyal(sq, r, c, sign);
    if (c == Gote) { sign = -sign; sq = flipSquare(sq); }
    net->add(acc, r, sign);
    const int index = r * kSquares + sq;
    if (net->colorSeparated) {
      // Each perspective has a friendly bank and an opposing bank. Board
      // coordinates are rank-mirrored by piece owner in both perspectives.
      net->add(acc, (c == Sente ? SquareBase : Features) + index, sign);
      net->add(goteAcc, r, -sign);
      net->add(goteAcc, (c == Gote ? SquareBase : Features) + index, -sign);
    } else {
      net->add(acc, SquareBase + index, sign);
    }
  }
}
void State::flags(int sign) {
  key ^= flagKey(pos);
  if (!net) return;
  const bool gote = pos.sideToMove == Gote;
  const int senteSign = gote ? -sign : sign;
  auto update = [&](int feature) {
    net->add(acc, feature, senteSign);
    if (net->colorSeparated) net->add(goteAcc, feature, -senteSign);
  };
  update(Tempo);
  if (pos.lastLionCapture >= 0)
    update(FlagBase + (gote ? flipSquare(pos.lastLionCapture) : pos.lastLionCapture));
}
static void undoScalarPiece(State& s, int sq, uint8_t pc, int sign) {
  if (!pc) return;
  const auto c = colorOf(pc);
  const auto r = roleOf(pc);
  s.key ^= mix(pc * kSquares + sq);
  s.balance += sign * signedValue(pc, sq, s.advance);
  s.royals[c] += sign * isRoyal(r);
  s.live[c] += sign * !((r == Pawn || r == Lance) && sqY(sq) == backrankY(c));
  s.totalPieces += sign;
}
// Returns packed bucketKey = (bucketIdx << 1) | mirrorX.
// For kingBuckets==16: 4x4 (3x3-square) own-king zones, mirrorX=0.
// For kingBuckets==18: HalfKAv2_hm horizontally-mirrored 6x3 (2x2-square) own-king zones.
static int dualKingBucket(const Position& p, Color persp, int kingBuckets) {
  if (kingBuckets <= 1) return 0;
  int rsq = -1;
  for (int sq = 0; sq < kSquares; ++sq) {
    const uint8_t pc = p.at(sq);
    if (pc && colorOf(pc) == persp && roleOf(pc) == King) { rsq = sq; break; }
  }
  if (rsq < 0) {
    for (int sq = 0; sq < kSquares; ++sq) {
      const uint8_t pc = p.at(sq);
      if (pc && colorOf(pc) == persp && roleOf(pc) == Prince) { rsq = sq; break; }
    }
  }
  if (rsq < 0) return 0;
  const int osq = persp == Gote ? flipSquare(rsq) : rsq;
  if (kingBuckets == 18) {
    const int kx = sqX(osq), ky = sqY(osq);
    const int mx = (kx >= 6) ? 1 : 0;
    const int mkx = mx ? (11 - kx) : kx;
    const int b = (ky / 2) * 3 + (mkx / 2);
    return (b << 1) | mx;
  }
  const int b = (sqY(osq) / 3) * 4 + (sqX(osq) / 3);
  return b << 1;
}
static inline int dualPieceFeature(int sq, uint8_t pc, Color persp, int bucketKey) {
  const Color owner = colorOf(pc);
  const Role role = roleOf(pc);
  const int b = bucketKey >> 1;
  const bool mx = (bucketKey & 1) != 0;
  int osq = persp == Gote ? flipSquare(sq) : sq;
  if (mx) osq = makeSq(11 - sqX(osq), sqY(osq));
  const int sideOff = (owner == persp) ? 0 : RoleCount * kSquares;
  return b * DualBaseFeatures + sideOff + int(role) * kSquares + osq;
}
static inline int dualFlagFeature(int lionSq, Color persp, int bucketKey) {
  const int b = bucketKey >> 1;
  const bool mx = (bucketKey & 1) != 0;
  int osq = persp == Gote ? flipSquare(lionSq) : lionSq;
  if (mx) osq = makeSq(11 - sqX(osq), sqY(osq));
  return b * DualBaseFeatures + 2 * RoleCount * kSquares + osq;
}

namespace {

struct AuxTables {
  // Per-role, per-color bitmask of sliding ray indices (bits 0..7 match detail::kRayStep[0..7]).
  uint8_t rayMask[RoleCount][2]{};
  // Max steps from `sq` along ray `k` (0..7) before leaving the 12x12 board.
  uint8_t rayLen[kSquares][8]{};
  // Mobility bucket: 0=Queen, 1=DragHorse, 2=FalcEagle, 3=RookBish, 4=MinorSlider.
  uint8_t mobBucket[RoleCount]{};
  uint8_t canProm[RoleCount]{};
  uint8_t isMajor[RoleCount]{};   // !royal && mat >= 820
  uint8_t isTarget[RoleCount]{};  // !royal && mat >= 450
  uint8_t isHeavy[RoleCount]{};   // !royal && mat >= 630

  AuxTables() {
    const auto& rmAll = roleMoves();
    for (int r = 0; r < RoleCount; ++r) {
      const Role role = static_cast<Role>(r);
      canProm[r] = promoteRole(role) >= 0 ? 1 : 0;
      const int mv = material(role);
      if (!isRoyal(role)) {
        isMajor[r] = mv >= 820 ? 1 : 0;
        isTarget[r] = mv >= 450 ? 1 : 0;
        isHeavy[r] = mv >= 630 ? 1 : 0;
      }
      if (role == Queen || role == QueenP) mobBucket[r] = 0;
      else if (role == Dragon || role == DragonP || role == Horse || role == HorseP) mobBucket[r] = 1;
      else if (role == Falcon || role == Eagle) mobBucket[r] = 2;
      else if (role == Rook || role == RookP || role == Bishop || role == BishopP) mobBucket[r] = 3;
      else mobBucket[r] = 4;
      for (int ci = 0; ci < 2; ++ci) {
        const Color c = static_cast<Color>(ci);
        uint8_t mask = 0;
        for (Dir d : rmAll[r].proj) {
          const Dir u = physical(d, c);
          for (int k = 0; k < 8; ++k) {
            if (detail::kRayDx[k] == u.dx && detail::kRayDy[k] == u.dy) {
              mask |= uint8_t(1U << k);
              break;
            }
          }
        }
        rayMask[r][ci] = mask;
      }
    }
    for (int sq = 0; sq < kSquares; ++sq) {
      const int sx = sqX(sq), sy = sqY(sq);
      for (int k = 0; k < 8; ++k) {
        int nx = sx + detail::kRayDx[k], ny = sy + detail::kRayDy[k];
        int len = 0;
        while (onBoard(nx, ny)) {
          ++len;
          nx += detail::kRayDx[k];
          ny += detail::kRayDy[k];
        }
        rayLen[sq][k] = static_cast<uint8_t>(len);
      }
    }
  }
};

inline const AuxTables& auxTables() {
  static const AuxTables tbl{};
  return tbl;
}

}  // namespace

void computeDualAux(const Position& pos, uint8_t out[2][DualAuxPerPersp]) {
  const auto& at = auxTables();
  const auto& atkTbl = detail::attackTable();
  const uint8_t* __restrict__ board = pos.board.data();

  int royalSq[2] = {-1, -1};
  bool foundKing[2] = {false, false};
  int royalCount[2] = {0, 0};
  int pieceCount[2] = {0, 0};
  int livePawnCount[2] = {0, 0};
  int promCount[2] = {0, 0};
  int nonRoyalMat[2] = {0, 0};
  int heavyInZone[2] = {0, 0};
  int promNearZone[2] = {0, 0};
  int mob[2][5]{};

  uint8_t occSq[kSquares];
  uint8_t occPc[kSquares];
  int occN = 0;
  uint8_t heavyAtk[2][kSquares]{};

  for (int sq = 0; sq < kSquares; ++sq) {
    const uint8_t pc = board[sq];
    if (!pc) continue;
    occSq[occN] = static_cast<uint8_t>(sq);
    occPc[occN] = pc;
    ++occN;

    const Color c = colorOf(pc);
    const Role r = roleOf(pc);
    const int x = sqX(sq), y = sqY(sq);
    ++pieceCount[c];
    if (r == King) {
      ++royalCount[c];
      if (!foundKing[c]) { royalSq[c] = sq; foundKing[c] = true; }
    } else if (r == Prince) {
      ++royalCount[c];
      if (royalSq[c] < 0) royalSq[c] = sq;
    } else {
      nonRoyalMat[c] += material(r);
      if (at.isHeavy[r] && (c == Sente ? y <= 3 : y >= 8)) ++heavyInZone[c];
    }
    if (r == Pawn && y != backrankY(c)) ++livePawnCount[c];
    if (int(r) >= int(Tokin)) ++promCount[c];
    if (at.canProm[r] && (c == Sente ? y <= 4 : y >= 7)) ++promNearZone[c];

    if (isLion(r)) {
      const int y0 = std::max(0, y - 2), y1 = std::min(kRanks - 1, y + 2);
      const int x0 = std::max(0, x - 2), x1 = std::min(kFiles - 1, x + 2);
      for (int ty = y0; ty <= y1; ++ty) {
        const int rowOff = ty * kFiles;
        for (int tx = x0; tx <= x1; ++tx) {
          if (tx != x || ty != y) ++heavyAtk[c][rowOff + tx];
        }
      }
    } else {
      if (r == Falcon || r == Eagle) {
        for (Dir d : roleMoves()[r].direct) {
          const Dir p = physical(d, c);
          const int nx = x + p.dx, ny = y + p.dy;
          if (onBoard(nx, ny)) ++heavyAtk[c][makeSq(nx, ny)];
        }
      }
      uint8_t mask = at.rayMask[r][c];
      if (mask) {
        int& mRef = mob[c][at.mobBucket[r]];
        uint8_t* __restrict__ hRow = heavyAtk[c];
        while (mask) {
          const int dir = __builtin_ctz(mask);
          mask &= uint8_t(mask - 1);
          const int step = detail::kRayStep[dir];
          int len = at.rayLen[sq][dir];
          for (int t = sq + step; len > 0; --len, t += step) {
            ++hRow[t];
            const uint8_t occ = board[t];
            if (!occ) {
              ++mRef;
            } else {
              if (colorOf(occ) != c) ++mRef;
              break;
            }
          }
        }
      }
    }
  }

  int minDistLion[2] = {12, 12};
  int minDistQueen[2] = {12, 12};
  int minDistFE[2] = {12, 12};
  int minDistDH[2] = {12, 12};
  int minDistRB[2] = {12, 12};
  int ringShields[2] = {0, 0};
  int ringEnemies[2] = {0, 0};
  int attNearEnK[2] = {0, 0};
  int lionAtk[2] = {0, 0};
  int queenAtk[2] = {0, 0};
  int majAtk[2] = {0, 0};
  int undefMajAtk[2] = {0, 0};
  int targetsAtk[2] = {0, 0};
  bool royalInCheck[2] = {
      royalSq[0] >= 0 && heavyAtk[1][royalSq[0]] > 0,
      royalSq[1] >= 0 && heavyAtk[0][royalSq[1]] > 0,
  };
  // Collect all royal squares (usually 1 per side; 2 if Crown Prince exists) for exact check detection.
  int allRoyals[2][2]{{-1, -1}, {-1, -1}};
  int allRoyalN[2]{0, 0};
  for (int i = 0; i < occN; ++i) {
    const Role r = roleOf(occPc[i]);
    if (isRoyal(r)) {
      const Color c = colorOf(occPc[i]);
      if (allRoyalN[c] < 2) allRoyals[c][allRoyalN[c]++] = occSq[i];
      if (heavyAtk[!c][occSq[i]] > 0) royalInCheck[c] = true;
    }
  }

  for (int i = 0; i < occN; ++i) {
    const int sq = occSq[i];
    const uint8_t pc = occPc[i];
    const Color c = colorOf(pc);
    const Color e = !c;
    const Role r = roleOf(pc);
    const int myK = royalSq[c];
    const int enK = royalSq[e];

    if (myK >= 0 && sq != myK && dist(sq, myK) == 1) ++ringShields[c];
    if (enK >= 0) {
      const int dEn = dist(sq, enK);
      if (dEn <= 2) ++ringEnemies[e];
      if (dEn <= 3 && r != Pawn && r != GoBetween) ++attNearEnK[c];
      if (isLion(r)) minDistLion[c] = std::min(minDistLion[c], dEn);
      else if (r == Queen || r == QueenP) minDistQueen[c] = std::min(minDistQueen[c], dEn);
      else if (r == Falcon || r == Eagle) minDistFE[c] = std::min(minDistFE[c], dEn);
      else if (r == Dragon || r == DragonP || r == Horse || r == HorseP) minDistDH[c] = std::min(minDistDH[c], dEn);
      else if (r == Rook || r == RookP || r == Bishop || r == BishopP) minDistRB[c] = std::min(minDistRB[c], dEn);
    }

    // Complete exact royal check detection for non-heavy/direct attackers in O(1) lookup.
    if (!royalInCheck[e]) {
      const int sx = sqX(sq), sy = sqY(sq);
      for (int ri = 0; ri < allRoyalN[e]; ++ri) {
        const int rsq = allRoyals[e][ri];
        const uint8_t code = atkTbl.code[r][c][sqX(rsq) - sx + 11][sqY(rsq) - sy + 11];
        if (code == 1) {
          royalInCheck[e] = true;
          break;
        }
      }
    }

    const uint8_t eAtk = heavyAtk[e][sq];
    if (eAtk > 0) {
      if (isLion(r)) lionAtk[c] = 1;
      else if (r == Queen || r == QueenP) queenAtk[c] = 1;
      if (at.isMajor[r]) {
        ++majAtk[c];
        if (heavyAtk[c][sq] == 0) ++undefMajAtk[c];
      }
      if (at.isTarget[r]) ++targetsAtk[e];
    }
  }

  auto ringHeavyAtk = [&](Color attacker, int centerSq) {
    if (centerSq < 0) return 0;
    const int cx = sqX(centerSq), cy = sqY(centerSq);
    const int y0 = std::max(0, cy - 1), y1 = std::min(kRanks - 1, cy + 1);
    const int x0 = std::max(0, cx - 1), x1 = std::min(kFiles - 1, cx + 1);
    int sum = 0;
    for (int ny = y0; ny <= y1; ++ny) {
      const int rowOff = ny * kFiles;
      for (int nx = x0; nx <= x1; ++nx) sum += heavyAtk[attacker][rowOff + nx];
    }
    return sum;
  };
  auto kingOpenRays = [&](int centerSq, bool diag) {
    if (centerSq < 0) return 0;
    const int d0 = diag ? 4 : 0;
    int open = 0;
    for (int dir = d0; dir < d0 + 4; ++dir) {
      const int step = detail::kRayStep[dir];
      int len = at.rayLen[centerSq][dir];
      for (int t = centerSq + step; len > 0 && board[t] == 0; --len, t += step) ++open;
    }
    return open;
  };
  auto clamp128 = [](int v) -> uint8_t { return static_cast<uint8_t>(std::clamp(v, 0, 128)); };

  for (int ci = 0; ci < 2; ++ci) {
    const Color c = static_cast<Color>(ci);
    const Color e = !c;
    const int myK = royalSq[c];
    const int enK = royalSq[e];
    uint8_t* f = out[ci];

    // King safety & royal structure (0..7)
    f[0] = royalCount[c] >= 2 ? 128 : 0;
    f[1] = royalInCheck[c] ? 128 : 0;
    f[2] = clamp128(std::min(8, ringShields[c]) * 16);
    f[3] = clamp128(std::min(8, ringEnemies[c]) * 16);
    f[4] = clamp128(std::min(8, ringHeavyAtk(e, myK)) * 16);
    f[5] = clamp128(std::min(8, kingOpenRays(myK, false)) * 16);
    f[6] = clamp128(std::min(8, kingOpenRays(myK, true)) * 16);
    f[7] = myK >= 0 ? clamp128((c == Sente ? (11 - sqY(myK)) : sqY(myK)) * 11) : 0;

    // Attacking pressure on enemy king (8..15)
    f[8] = minDistLion[c] <= 11 ? clamp128((12 - minDistLion[c]) * 10) : 0;
    f[9] = minDistQueen[c] <= 11 ? clamp128((12 - minDistQueen[c]) * 10) : 0;
    f[10] = minDistFE[c] <= 11 ? clamp128((12 - minDistFE[c]) * 10) : 0;
    f[11] = minDistDH[c] <= 11 ? clamp128((12 - minDistDH[c]) * 10) : 0;
    f[12] = minDistRB[c] <= 11 ? clamp128((12 - minDistRB[c]) * 10) : 0;
    f[13] = clamp128(std::min(8, attNearEnK[c]) * 16);
    f[14] = clamp128(std::min(8, ringHeavyAtk(c, enK)) * 16);
    f[15] = (enK >= 0 && heavyAtk[c][enK] > 0) ? 128 : 0;

    // Slider mobility & development (16..23)
    f[16] = clamp128(std::min(32, mob[c][0]) * 4);
    f[17] = clamp128(std::min(32, mob[c][1]) * 4);
    f[18] = clamp128(std::min(32, mob[c][2]) * 4);
    f[19] = clamp128(std::min(32, mob[c][3]) * 4);
    f[20] = clamp128(std::min(32, mob[c][4]) * 4);
    f[21] = clamp128(std::min(8, heavyInZone[c]) * 16);
    f[22] = clamp128(std::min(8, promNearZone[c]) * 16);
    f[23] = clamp128(std::min(16, promCount[c]) * 8);

    // Tactical threats & hanging heavy material (24..31)
    f[24] = lionAtk[c] ? 128 : 0;
    f[25] = queenAtk[c] ? 128 : 0;
    f[26] = clamp128(std::min(8, majAtk[c]) * 16);
    f[27] = clamp128(std::min(8, undefMajAtk[c]) * 16);
    f[28] = clamp128(std::min(8, targetsAtk[c]) * 16);
    f[29] = clamp128(std::min(12, livePawnCount[c]) * 10);
    f[30] = clamp128(nonRoyalMat[c] / 180);
    f[31] = clamp128(pieceCount[c] * 2);
  }
}
static inline void pushDualDelta(DualDelta& d, int32_t feat, int8_t sign) {
  for (int k = 0; k < d.count; ++k) {
    if (d.features[k] == feat) {
      d.signs[k] = static_cast<int8_t>(d.signs[k] + sign);
      return;
    }
  }
  d.features[d.count] = feat;
  d.signs[d.count] = sign;
  ++d.count;
}
static inline void compactDualDelta(DualDelta& d) {
  uint8_t m = 0;
  for (int k = 0; k < d.count; ++k) {
    if (d.signs[k] != 0) {
      d.features[m] = d.features[k];
      d.signs[m] = d.signs[k];
      ++m;
    }
  }
  d.count = m;
}
template<int H>
static void applyDualDeltaInPlace(const Network& net, int16_t* __restrict__ dst,
                                  int32_t& psqt, const DualDelta& d) {
  if (!d.count) return;
  const int16_t* rows[DualDelta::MaxTerms];
  for (int k = 0; k < d.count; ++k) {
    rows[k] = net.ftWeights.data() + size_t(d.features[k]) * H;
    psqt += int32_t(d.signs[k]) * net.ftPsqt[d.features[k]];
  }
  constexpr int Tile = H < 64 ? H : 64;
  for (int base = 0; base < H; base += Tile) {
    int16_t tmp[Tile];
    for (int j = 0; j < Tile; ++j) tmp[j] = dst[base + j];
    for (int k = 0; k < d.count; ++k) {
      const int16_t* __restrict__ rk = rows[k] + base;
      const int sk = d.signs[k];
      if (sk == 1) {
        for (int j = 0; j < Tile; ++j) tmp[j] = int16_t(tmp[j] + rk[j]);
      } else if (sk == -1) {
        for (int j = 0; j < Tile; ++j) tmp[j] = int16_t(tmp[j] - rk[j]);
      } else {
        for (int j = 0; j < Tile; ++j) tmp[j] = int16_t(tmp[j] + sk * rk[j]);
      }
    }
    for (int j = 0; j < Tile; ++j) dst[base + j] = tmp[j];
  }
}
template<int H>
static void applyDualFromParent(const Network& net, int16_t* __restrict__ dst, int32_t& dstPsqt,
                                const int16_t* __restrict__ src, int32_t srcPsqt, const DualDelta& d) {
  dstPsqt = srcPsqt;
  if (!d.count) {
    std::memcpy(dst, src, size_t(H) * sizeof(int16_t));
    return;
  }
  const int16_t* rows[DualDelta::MaxTerms];
  for (int k = 0; k < d.count; ++k) {
    rows[k] = net.ftWeights.data() + size_t(d.features[k]) * H;
    dstPsqt += int32_t(d.signs[k]) * net.ftPsqt[d.features[k]];
  }
  constexpr int Tile = H < 64 ? H : 64;
  for (int base = 0; base < H; base += Tile) {
    int16_t tmp[Tile];
    for (int j = 0; j < Tile; ++j) tmp[j] = src[base + j];
    for (int k = 0; k < d.count; ++k) {
      const int16_t* __restrict__ rk = rows[k] + base;
      const int sk = d.signs[k];
      if (sk == 1) {
        for (int j = 0; j < Tile; ++j) tmp[j] = int16_t(tmp[j] + rk[j]);
      } else if (sk == -1) {
        for (int j = 0; j < Tile; ++j) tmp[j] = int16_t(tmp[j] - rk[j]);
      } else {
        for (int j = 0; j < Tile; ++j) tmp[j] = int16_t(tmp[j] + sk * rk[j]);
      }
    }
    for (int j = 0; j < Tile; ++j) dst[base + j] = tmp[j];
  }
}
template<int H>
static void dualSCRELU(const int16_t* __restrict__ src, uint8_t* __restrict__ out) {
  for (int i = 0; i < H; ++i) {
    const int32_t c = std::clamp<int32_t>(src[i], 0, 256);
    out[i] = static_cast<uint8_t>((c * c) >> 9);
  }
}
template<int H>
static int32_t applyDualFromParentToSCRELU(const Network& net, const int16_t* __restrict__ src,
                                           int32_t srcPsqt, const DualDelta& d,
                                           uint8_t* __restrict__ out) {
  int32_t psqt = srcPsqt;
  if (!d.count) {
    dualSCRELU<H>(src, out);
    return psqt;
  }
  const int16_t* rows[DualDelta::MaxTerms];
  for (int k = 0; k < d.count; ++k) {
    rows[k] = net.ftWeights.data() + size_t(d.features[k]) * H;
    psqt += int32_t(d.signs[k]) * net.ftPsqt[d.features[k]];
  }
  constexpr int Tile = H < 64 ? H : 64;
  for (int base = 0; base < H; base += Tile) {
    int16_t tmp[Tile];
    for (int j = 0; j < Tile; ++j) tmp[j] = src[base + j];
    for (int k = 0; k < d.count; ++k) {
      const int16_t* __restrict__ rk = rows[k] + base;
      const int sk = d.signs[k];
      if (sk == 1) {
        for (int j = 0; j < Tile; ++j) tmp[j] = int16_t(tmp[j] + rk[j]);
      } else if (sk == -1) {
        for (int j = 0; j < Tile; ++j) tmp[j] = int16_t(tmp[j] - rk[j]);
      } else {
        for (int j = 0; j < Tile; ++j) tmp[j] = int16_t(tmp[j] + sk * rk[j]);
      }
    }
    for (int j = 0; j < Tile; ++j) {
      const int32_t c = std::clamp<int32_t>(tmp[j], 0, 256);
      out[base + j] = static_cast<uint8_t>((c * c) >> 9);
    }
  }
  return psqt;
}
template<int H, int AuxTotal>
static int scoreDualFromAct(const Network& net, const uint8_t* __restrict__ a0, int32_t psqtDiff, int stackIdx) {
  constexpr int In = 2 * H + AuxTotal;
  int32_t a1[32]{};
  const int u1 = net.dualL1;
  const int u2 = net.dualL2;
  const int8_t* __restrict__ l1Base = net.dualL1Weights.data() + size_t(stackIdx) * size_t(u1) * In;
  const int32_t* __restrict__ l1Bias = net.dualL1Bias.data() + size_t(stackIdx) * size_t(u1);
  const int8_t* __restrict__ l2Base = net.dualL2Weights.data() + size_t(stackIdx) * size_t(u2) * u1;
  const int32_t* __restrict__ l2Bias = net.dualL2Bias.data() + size_t(stackIdx) * size_t(u2);
  const int16_t* __restrict__ outW = net.dualOutWeights.data() + size_t(stackIdx) * size_t(u2);
  for (int u = 0; u < u1; ++u) {
    const int8_t* __restrict__ wRow = l1Base + size_t(u) * In;
    int32_t z1 = l1Bias[u];
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if constexpr (In >= 64 && (In % 64 == 0)) {
      __m512i accv = _mm512_setzero_si512();
      for (int i = 0; i < In; i += 64) {
        const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a0 + i));
        const __m512i vw = _mm512_loadu_si512(reinterpret_cast<const void*>(wRow + i));
        accv = _mm512_dpbusd_epi32(accv, va, vw);
      }
      z1 += _mm512_reduce_add_epi32(accv);
    } else
#endif
    {
      for (int i = 0; i < In; ++i) z1 += int32_t(a0[i]) * int32_t(wRow[i]);
    }
    a1[u] = std::clamp(z1, 0, 128 * 64) >> 6;
  }
  int64_t total = int64_t(psqtDiff) * 32 + net.dualOutBias[stackIdx];
  for (int u = 0; u < u2; ++u) {
    const int8_t* __restrict__ wRow = l2Base + size_t(u) * u1;
    int32_t z2 = l2Bias[u];
    for (int j = 0; j < u1; ++j) z2 += a1[j] * int32_t(wRow[j]);
    const int32_t a2 = std::clamp(z2, 0, 128 * 64) >> 6;
    total += int64_t(a2) * int64_t(outW[u]);
  }
  return int(std::clamp<int64_t>(total / 8192, -24000, 24000));
}
int Network::scoreDual(const int16_t* stmAcc, const int16_t* nstmAcc, int32_t psqtDiff,
                       int stackIdx, const uint8_t* auxStm, const uint8_t* auxNstm) const {
  alignas(64) uint8_t a0[2 * HalfWide + 2 * DualAuxPerPersp];
  if (halfWidth == NarrowWidth / 2) {
    dualSCRELU<NarrowWidth / 2>(stmAcc, a0);
    dualSCRELU<NarrowWidth / 2>(nstmAcc, a0 + NarrowWidth / 2);
    if (auxPerPersp == DualAuxPerPersp && auxStm && auxNstm) {
      std::memcpy(a0 + NarrowWidth, auxStm, DualAuxPerPersp);
      std::memcpy(a0 + NarrowWidth + DualAuxPerPersp, auxNstm, DualAuxPerPersp);
      return scoreDualFromAct<NarrowWidth / 2, 2 * DualAuxPerPersp>(*this, a0, psqtDiff, stackIdx);
    }
    return scoreDualFromAct<NarrowWidth / 2, 0>(*this, a0, psqtDiff, stackIdx);
  }
  dualSCRELU<HalfWide>(stmAcc, a0);
  dualSCRELU<HalfWide>(nstmAcc, a0 + HalfWide);
  if (auxPerPersp == DualAuxPerPersp && auxStm && auxNstm) {
    std::memcpy(a0 + 2 * HalfWide, auxStm, DualAuxPerPersp);
    std::memcpy(a0 + 2 * HalfWide + DualAuxPerPersp, auxNstm, DualAuxPerPersp);
    return scoreDualFromAct<HalfWide, 2 * DualAuxPerPersp>(*this, a0, psqtDiff, stackIdx);
  }
  return scoreDualFromAct<HalfWide, 0>(*this, a0, psqtDiff, stackIdx);
}
void State::refreshDual(DualAcc& dst, int persp) const {
  const Color c = Color(persp);
  const int b = dualKingBucket(pos, c, net->kingBuckets);
  dst.bucket[persp] = static_cast<uint8_t>(b);
  const int H = net->halfWidth;
  int16_t* accOut = dst.acc[persp].data();
  std::memcpy(accOut, net->ftBias.data(), size_t(H) * sizeof(int16_t));
  int32_t psqt = 0;
  auto addFeat = [&](int feat) {
    const int16_t* __restrict__ row = net->ftWeights.data() + size_t(feat) * H;
    psqt += net->ftPsqt[feat];
    if (H == NarrowWidth / 2) {
      for (int i = 0; i < NarrowWidth / 2; ++i) accOut[i] = int16_t(accOut[i] + row[i]);
    } else {
      for (int i = 0; i < HalfWide; ++i) accOut[i] = int16_t(accOut[i] + row[i]);
    }
  };
  for (int sq = 0; sq < kSquares; ++sq) {
    const uint8_t pc = pos.at(sq);
    if (pc) addFeat(dualPieceFeature(sq, pc, c, b));
  }
  if (pos.lastLionCapture >= 0) addFeat(dualFlagFeature(pos.lastLionCapture, c, b));
  dst.psqt[persp] = psqt;
}
State::State(const Position& p, const std::vector<uint64_t>& earlier,
             const Network* n, int bonus)
    : pos(p), net(n), advance(bonus), history(earlier) {
  if (net && net->dualNet) {
    for (int sq = 0; sq < kSquares; ++sq) undoScalarPiece(*this, sq, pos.at(sq), 1);
    key ^= flagKey(pos);
    refreshDual(dualAcc, Sente);
    refreshDual(dualAcc, Gote);
  } else {
    for (int sq = 0; sq < kSquares; ++sq) piece(sq, pos.at(sq), 1);
    flags(1);
  }
  for (auto h : history) context += mix(h);
  history.push_back(key);
  context += mix(key);
}
static void batchFlags(FeatureBatch& batch, State& s, int sign) {
  s.key ^= flagKey(s.pos);
  const bool gote = s.pos.sideToMove == Gote;
  const int senteSign = gote ? -sign : sign;
  batch.push(*s.net, Tempo, senteSign);
  if (s.pos.lastLionCapture >= 0)
    batch.push(*s.net, FlagBase + (gote ? flipSquare(s.pos.lastLionCapture) : s.pos.lastLionCapture), senteSign);
}
static void batchPiece(FeatureBatch& batch, State& s, int sq, uint8_t pc, int sign) {
  if (!pc) return;
  const auto c = colorOf(pc);
  const auto r = roleOf(pc);
  s.key ^= mix(pc * kSquares + sq);
  s.balance += sign * signedValue(pc, sq, s.advance);
  s.royals[c] += sign * isRoyal(r);
  s.live[c] += sign * !((r == Pawn || r == Lance) && sqY(sq) == backrankY(c));
  s.totalPieces += sign;
  const int fsq = c == Gote ? flipSquare(sq) : sq;
  const int fsign = c == Gote ? -sign : sign;
  batch.push(*s.net, r, fsign);
  batch.push(*s.net, SquareBase + r * kSquares + fsq, fsign);
}
Undo State::make(Move m) {
  Undo u{};
  u.historyStart = start;
  u.context = context;
  u.flag = pos.lastLionCapture;
  bool irreversible = m.promote;
  for (int sq : {int(m.from), int(m.mid), int(m.to)}) {
    if (sq < 0 || std::find(u.squares, u.squares + u.count, sq) != u.squares + u.count) continue;
    u.squares[u.count] = sq;
    u.old[u.count++] = pos.at(sq);
    irreversible |= sq != m.from && pos.at(sq) != 0;
  }
  if (net && net->dualNet) {
    const int oldFlag = pos.lastLionCapture;
    uint8_t oldBucket[2];
    if (dualStack) {
      oldBucket[0] = dualStack->frames[dualStack->top].state.bucket[0];
      oldBucket[1] = dualStack->frames[dualStack->top].state.bucket[1];
    } else {
      oldBucket[0] = dualAcc.bucket[0];
      oldBucket[1] = dualAcc.bucket[1];
    }
    key ^= flagKey(pos);
    pos.apply(m);
    bool royalTouched = false;
    for (int i = 0; i < u.count; ++i) {
      const int sq = u.squares[i];
      const uint8_t oldPc = u.old[i], newPc = pos.at(sq);
      if (oldPc == newPc) continue;
      if ((oldPc && isRoyal(roleOf(oldPc))) || (newPc && isRoyal(roleOf(newPc)))) royalTouched = true;
      undoScalarPiece(*this, sq, oldPc, -1);
      undoScalarPiece(*this, sq, newPc, 1);
    }
    key ^= flagKey(pos);
    const int newFlag = pos.lastLionCapture;
    DualAccFrame* frame = nullptr;
    if (dualStack) {
      if (dualStack->top + 1 >= int(dualStack->frames.size()))
        dualStack->frames.resize(dualStack->frames.size() * 2);
      frame = &dualStack->frames[++dualStack->top];
    }
    for (int p = 0; p < 2; ++p) {
      const Color c = Color(p);
      const uint8_t newB = (royalTouched && net->kingBuckets > 1)
                               ? static_cast<uint8_t>(dualKingBucket(pos, c, net->kingBuckets))
                               : oldBucket[p];
      if (newB != oldBucket[p]) {
        if (frame) {
          frame->state.bucket[p] = newB;
          frame->needsRefresh[p] = true;
          frame->computed[p] = false;
        } else {
          refreshDual(dualAcc, p);
        }
      } else {
        DualDelta d{};
        for (int i = 0; i < u.count; ++i) {
          const int sq = u.squares[i];
          const uint8_t oldPc = u.old[i], newPc = pos.at(sq);
          if (oldPc == newPc) continue;
          if (oldPc) pushDualDelta(d, dualPieceFeature(sq, oldPc, c, newB), -1);
          if (newPc) pushDualDelta(d, dualPieceFeature(sq, newPc, c, newB), 1);
        }
        if (oldFlag != newFlag) {
          if (oldFlag >= 0) pushDualDelta(d, dualFlagFeature(oldFlag, c, newB), -1);
          if (newFlag >= 0) pushDualDelta(d, dualFlagFeature(newFlag, c, newB), 1);
        }
        compactDualDelta(d);
        if (frame) {
          frame->state.bucket[p] = newB;
          frame->delta[p] = d;
          frame->needsRefresh[p] = false;
          frame->computed[p] = false;
        } else if (net->halfWidth == NarrowWidth / 2) {
          applyDualDeltaInPlace<NarrowWidth / 2>(*net, dualAcc.acc[p].data(), dualAcc.psqt[p], d);
        } else {
          applyDualDeltaInPlace<HalfWide>(*net, dualAcc.acc[p].data(), dualAcc.psqt[p], d);
        }
      }
    }
  } else if (net && !net->colorSeparated && !net->lionRoyalDistance) {
    FeatureBatch batch;
    batchFlags(batch, *this, -1);
    pos.apply(m);
    for (int i = 0; i < u.count; ++i) {
      const int sq = u.squares[i];
      const uint8_t newPc = pos.at(sq);
      if (u.old[i] == newPc) continue;
      batchPiece(batch, *this, sq, u.old[i], -1);
      batchPiece(batch, *this, sq, newPc, 1);
    }
    batchFlags(batch, *this, 1);
    if (accStack) {
      if (accStack->top + 1 >= int(accStack->frames.size()))
        accStack->frames.resize(accStack->frames.size() * 2);
      AccFrame& frame = accStack->frames[++accStack->top];
      batch.toDelta(frame.delta);
      frame.computed = false;
    } else if (net->width == NarrowWidth) {
      batch.apply<NarrowWidth>(acc);
    } else if (net->width == 64) {
      batch.apply<64>(acc);
    } else {
      batch.apply<WideWidth>(acc);
    }
  } else {
    flags(-1);
    pos.apply(m);
    for (int i = 0; i < u.count; ++i) {
      int sq = u.squares[i];
      if (u.old[i] == pos.at(sq)) continue;
      piece(sq, u.old[i], -1);
      piece(sq, pos.at(sq), 1);
    }
    flags(1);
  }
  if (irreversible) { start = history.size(); context = 0; }
  history.push_back(key);
  context += mix(key);
  return u;
}
void State::undo(const Undo& u) {
  if (net && net->dualNet) {
    const int curFlag = pos.lastLionCapture;
    key ^= flagKey(pos);
    bool royalTouched = false;
    uint8_t curPieces[3]{};
    for (int i = 0; i < u.count; ++i) {
      const int sq = u.squares[i];
      const uint8_t curPc = pos.at(sq);
      curPieces[i] = curPc;
      if (curPc == u.old[i]) continue;
      if ((curPc && isRoyal(roleOf(curPc))) || (u.old[i] && isRoyal(roleOf(u.old[i])))) royalTouched = true;
      undoScalarPiece(*this, sq, curPc, -1);
      pos.board[sq] = u.old[i];
      undoScalarPiece(*this, sq, u.old[i], 1);
    }
    pos.lastLionCapture = u.flag;
    pos.sideToMove = !pos.sideToMove;
    --pos.moveNumber;
    key ^= flagKey(pos);
    if (dualStack) {
      --dualStack->top;
    } else {
      for (int p = 0; p < 2; ++p) {
        const Color c = Color(p);
        const uint8_t newB = (royalTouched && net->kingBuckets > 1)
                                 ? static_cast<uint8_t>(dualKingBucket(pos, c, net->kingBuckets))
                                 : dualAcc.bucket[p];
        if (newB != dualAcc.bucket[p]) {
          refreshDual(dualAcc, p);
        } else {
          DualDelta d{};
          for (int i = 0; i < u.count; ++i) {
            const int sq = u.squares[i];
            if (curPieces[i] == u.old[i]) continue;
            if (curPieces[i]) pushDualDelta(d, dualPieceFeature(sq, curPieces[i], c, newB), -1);
            if (u.old[i]) pushDualDelta(d, dualPieceFeature(sq, u.old[i], c, newB), 1);
          }
          if (curFlag != u.flag) {
            if (curFlag >= 0) pushDualDelta(d, dualFlagFeature(curFlag, c, newB), -1);
            if (u.flag >= 0) pushDualDelta(d, dualFlagFeature(u.flag, c, newB), 1);
          }
          compactDualDelta(d);
          if (net->halfWidth == NarrowWidth / 2)
            applyDualDeltaInPlace<NarrowWidth / 2>(*net, dualAcc.acc[p].data(), dualAcc.psqt[p], d);
          else
            applyDualDeltaInPlace<HalfWide>(*net, dualAcc.acc[p].data(), dualAcc.psqt[p], d);
        }
      }
    }
  } else if (net && !net->colorSeparated && !net->lionRoyalDistance) {
    if (accStack) {
      key ^= flagKey(pos);
      for (int i = 0; i < u.count; ++i) {
        const int sq = u.squares[i];
        const uint8_t curPc = pos.at(sq);
        if (curPc == u.old[i]) continue;
        undoScalarPiece(*this, sq, curPc, -1);
        pos.board[sq] = u.old[i];
        undoScalarPiece(*this, sq, u.old[i], 1);
      }
      pos.lastLionCapture = u.flag;
      pos.sideToMove = !pos.sideToMove;
      --pos.moveNumber;
      key ^= flagKey(pos);
      --accStack->top;
    } else {
      FeatureBatch batch;
      batchFlags(batch, *this, -1);
      for (int i = 0; i < u.count; ++i) {
        const int sq = u.squares[i];
        const uint8_t curPc = pos.at(sq);
        if (curPc == u.old[i]) continue;
        batchPiece(batch, *this, sq, curPc, -1);
        pos.board[sq] = u.old[i];
        batchPiece(batch, *this, sq, u.old[i], 1);
      }
      pos.lastLionCapture = u.flag;
      pos.sideToMove = !pos.sideToMove;
      --pos.moveNumber;
      batchFlags(batch, *this, 1);
      if (net->width == NarrowWidth) batch.apply<NarrowWidth>(acc);
      else if (net->width == 64) batch.apply<64>(acc);
      else batch.apply<WideWidth>(acc);
    }
  } else {
    flags(-1);
    for (int i = 0; i < u.count; ++i) {
      int sq = u.squares[i];
      if (pos.at(sq) == u.old[i]) continue;
      piece(sq, pos.at(sq), -1);
      pos.board[sq] = u.old[i];
      piece(sq, pos.at(sq), 1);
    }
    pos.lastLionCapture = u.flag;
    pos.sideToMove = !pos.sideToMove;
    --pos.moveNumber;
    flags(1);
  }
  history.pop_back();
  context = u.context;
  start = u.historyStart;
}
NullUndo State::makeNull() {
  NullUndo u{};
  u.historyStart = start;
  u.context = context;
  if (net && !net->dualNet) {
    if (!net->colorSeparated && !net->lionRoyalDistance && accStack) {
      FeatureBatch batch;
      batchFlags(batch, *this, -1);
      pos.sideToMove = !pos.sideToMove;
      ++pos.moveNumber;
      batchFlags(batch, *this, 1);
      if (accStack->top + 1 >= int(accStack->frames.size()))
        accStack->frames.resize(accStack->frames.size() * 2);
      AccFrame& frame = accStack->frames[++accStack->top];
      batch.toDelta(frame.delta);
      frame.computed = false;
      u.pushedAcc = true;
    } else {
      flags(-1);
      pos.sideToMove = !pos.sideToMove;
      ++pos.moveNumber;
      flags(1);
    }
  } else {
    key ^= flagKey(pos);
    pos.sideToMove = !pos.sideToMove;
    ++pos.moveNumber;
    key ^= flagKey(pos);
  }
  start = history.size();
  history.push_back(key);
  context += mix(key);
  return u;
}
void State::undoNull(const NullUndo& u) {
  if (net && !net->dualNet) {
    if (u.pushedAcc) {
      key ^= flagKey(pos);
      pos.sideToMove = !pos.sideToMove;
      --pos.moveNumber;
      key ^= flagKey(pos);
      --accStack->top;
    } else {
      flags(-1);
      pos.sideToMove = !pos.sideToMove;
      --pos.moveNumber;
      flags(1);
    }
  } else {
    key ^= flagKey(pos);
    pos.sideToMove = !pos.sideToMove;
    --pos.moveNumber;
    key ^= flagKey(pos);
  }
  history.pop_back();
  context = u.context;
  start = u.historyStart;
}
StatusResult State::status(bool hasMoves) const {
  if (live[0] < 2 || live[1] < 2 || !royals[pos.sideToMove]) return evaluateStatus(pos);
  if (!hasMoves) return {GameEnd::Stalemate, !pos.sideToMove};
  return {};
}
bool State::drawnByHistory() const {
  return pos.moveNumber >= 1001 ||
         (history.size() - start >= 7 && std::count(history.begin() + start, history.end(), key) >= 4);
}
uint64_t State::ttKey() const {
  return key ^ mix(context) ^ mix(uint64_t(pos.moveNumber) + 30000);
}
int State::eval(bool leaf) const {
  if (!net) {
    const int perspective = pos.sideToMove == Sente ? 1 : -1;
    return perspective * std::clamp(balance, -24000, 24000);
  }
  if (net->dualNet) {
    const int stm = int(pos.sideToMove);
    const int stackIdx = (net->layerStacks <= 1)
                             ? 0
                             : std::clamp((totalPieces - 1) * net->layerStacks / 92, 0, net->layerStacks - 1);
    const bool hasAux = (net->auxPerPersp == DualAuxPerPersp);
    uint8_t auxBuf[2][DualAuxPerPersp];
    if (hasAux) computeDualAux(pos, auxBuf);
    if (!dualStack) {
      return net->scoreDual(dualAcc.acc[stm].data(), dualAcc.acc[1 - stm].data(),
                            dualAcc.psqt[stm] - dualAcc.psqt[1 - stm], stackIdx,
                            hasAux ? auxBuf[stm] : nullptr,
                            hasAux ? auxBuf[1 - stm] : nullptr);
    }
    const int top = dualStack->top;
    DualAccFrame& cur = dualStack->frames[top];
    const int H = net->halfWidth;
    alignas(64) uint8_t a0[2 * HalfWide + 2 * DualAuxPerPersp];
    int32_t psqtVal[2];
    for (int p = 0; p < 2; ++p) {
      uint8_t* outAct = a0 + (p == stm ? 0 : H);
      if (cur.computed[p]) {
        if (H == NarrowWidth / 2) dualSCRELU<NarrowWidth / 2>(cur.state.acc[p].data(), outAct);
        else dualSCRELU<HalfWide>(cur.state.acc[p].data(), outAct);
        psqtVal[p] = cur.state.psqt[p];
        continue;
      }
      int k = top;
      while (k > 0 && !dualStack->frames[k].computed[p] && !dualStack->frames[k].needsRefresh[p]) --k;
      if (!dualStack->frames[k].computed[p]) {
        refreshDual(cur.state, p);
        cur.computed[p] = true;
        if (H == NarrowWidth / 2) dualSCRELU<NarrowWidth / 2>(cur.state.acc[p].data(), outAct);
        else dualSCRELU<HalfWide>(cur.state.acc[p].data(), outAct);
        psqtVal[p] = cur.state.psqt[p];
      } else {
        for (int q = k + 1; q < top; ++q) {
          DualAccFrame& fq = dualStack->frames[q];
          const DualAccFrame& fp = dualStack->frames[q - 1];
          if (H == NarrowWidth / 2)
            applyDualFromParent<NarrowWidth / 2>(*net, fq.state.acc[p].data(), fq.state.psqt[p],
                                                 fp.state.acc[p].data(), fp.state.psqt[p], fq.delta[p]);
          else
            applyDualFromParent<HalfWide>(*net, fq.state.acc[p].data(), fq.state.psqt[p],
                                          fp.state.acc[p].data(), fp.state.psqt[p], fq.delta[p]);
          fq.computed[p] = true;
        }
        const DualAccFrame& parent = dualStack->frames[top - 1];
        if (leaf) {
          if (H == NarrowWidth / 2)
            psqtVal[p] = applyDualFromParentToSCRELU<NarrowWidth / 2>(
                *net, parent.state.acc[p].data(), parent.state.psqt[p], cur.delta[p], outAct);
          else
            psqtVal[p] = applyDualFromParentToSCRELU<HalfWide>(
                *net, parent.state.acc[p].data(), parent.state.psqt[p], cur.delta[p], outAct);
        } else {
          if (H == NarrowWidth / 2) {
            applyDualFromParent<NarrowWidth / 2>(*net, cur.state.acc[p].data(), cur.state.psqt[p],
                                                 parent.state.acc[p].data(), parent.state.psqt[p], cur.delta[p]);
            dualSCRELU<NarrowWidth / 2>(cur.state.acc[p].data(), outAct);
          } else {
            applyDualFromParent<HalfWide>(*net, cur.state.acc[p].data(), cur.state.psqt[p],
                                          parent.state.acc[p].data(), parent.state.psqt[p], cur.delta[p]);
            dualSCRELU<HalfWide>(cur.state.acc[p].data(), outAct);
          }
          cur.computed[p] = true;
          psqtVal[p] = cur.state.psqt[p];
        }
      }
    }
    const int32_t psqtDiff = psqtVal[stm] - psqtVal[1 - stm];
    if (hasAux) {
      std::memcpy(a0 + 2 * H, auxBuf[stm], DualAuxPerPersp);
      std::memcpy(a0 + 2 * H + DualAuxPerPersp, auxBuf[1 - stm], DualAuxPerPersp);
      return (H == NarrowWidth / 2)
                 ? scoreDualFromAct<NarrowWidth / 2, 2 * DualAuxPerPersp>(*net, a0, psqtDiff, stackIdx)
                 : scoreDualFromAct<HalfWide, 2 * DualAuxPerPersp>(*net, a0, psqtDiff, stackIdx);
    }
    return (H == NarrowWidth / 2) ? scoreDualFromAct<NarrowWidth / 2, 0>(*net, a0, psqtDiff, stackIdx)
                                  : scoreDualFromAct<HalfWide, 0>(*net, a0, psqtDiff, stackIdx);
  }
  if (net->colorSeparated && pos.sideToMove == Gote) return net->score(goteAcc);
  const int perspective = pos.sideToMove == Sente ? 1 : -1;
  if (accStack && !net->colorSeparated && !net->lionRoyalDistance) {
    const int top = accStack->top;
    AccFrame& cur = accStack->frames[top];
    if (!cur.computed) {
      int k = top - 1;
      while (k > 0 && !accStack->frames[k].computed) --k;
      const int16_t* w = net->weights.data();
      for (int p = k + 1; p < top; ++p) {
        AccFrame& fp = accStack->frames[p];
        if (net->width == NarrowWidth)
          applyFromParent<NarrowWidth>(w, fp.acc, accStack->frames[p - 1].acc, fp.delta);
        else if (net->width == 64)
          applyFromParent<64>(w, fp.acc, accStack->frames[p - 1].acc, fp.delta);
        else
          applyFromParent<WideWidth>(w, fp.acc, accStack->frames[p - 1].acc, fp.delta);
        fp.computed = true;
      }
      if (net->mixWeights.empty()) {
        int64_t sum;
        if (leaf) {
          sum = (net->width == NarrowWidth)
              ? applyFromParentAndDot<NarrowWidth, false>(w, nullptr, accStack->frames[top - 1].acc, cur.delta, net->output)
              : (net->width == 64)
              ? applyFromParentAndDot<64, false>(w, nullptr, accStack->frames[top - 1].acc, cur.delta, net->output)
              : applyFromParentAndDot<WideWidth, false>(w, nullptr, accStack->frames[top - 1].acc, cur.delta, net->output);
        } else {
          sum = (net->width == NarrowWidth)
              ? applyFromParentAndDot<NarrowWidth, true>(w, &cur.acc, accStack->frames[top - 1].acc, cur.delta, net->output)
              : (net->width == 64)
              ? applyFromParentAndDot<64, true>(w, &cur.acc, accStack->frames[top - 1].acc, cur.delta, net->output)
              : applyFromParentAndDot<WideWidth, true>(w, &cur.acc, accStack->frames[top - 1].acc, cur.delta, net->output);
          cur.computed = true;
        }
        const auto cp = net->fineReadout ? sum * 100 / (256 * 2048) : sum * 100 / (256 * 128);
        return perspective * int(std::clamp<int64_t>(cp, -24000, 24000));
      }
      if (net->width == NarrowWidth)
        applyFromParent<NarrowWidth>(w, cur.acc, accStack->frames[top - 1].acc, cur.delta);
      else if (net->width == 64)
        applyFromParent<64>(w, cur.acc, accStack->frames[top - 1].acc, cur.delta);
      else
        applyFromParent<WideWidth>(w, cur.acc, accStack->frames[top - 1].acc, cur.delta);
      cur.computed = true;
    }
    return net->score(cur.acc, perspective);
  }
  return net->score(acc, perspective);
}
}
