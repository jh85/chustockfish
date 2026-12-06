// Self-play training data generator and QDepth quiescence-leaf extractor for ChuStockfish.
//
// Modes:
//   chustockfish-datagen qleaf NET QDEPTH NODELIMIT < sfens.txt
//     NET can be "handcrafted" or a .nnue file path.
//     Output TSV per input SFEN:
//       qscore \t pv_len \t leaf_terminal \t leaf_incheck \t leaf_mat \t leaf_sfen
//
//   chustockfish-datagen selfplay NET GAMES SEED NODES QDEPTH RANDOM_PLIES [SAMPLE_MOD [SIBLING_MOD]]
//     Plays GAMES lishogi-rules self-play games and emits:
//       L \t game_id \t ply \t search_cp_leaf \t z_leaf \t pv_len \t leaf_mat \t leaf_sfen
//       S \t game_id \t root_sfen \t sign0,cp0,leaf0 \t sign1,cp1,leaf1 \t sign2,cp2,leaf2
//     (Sibling lines S are emitted when SIBLING_MOD > 0.)
#include "ab/search.h"
#include "attacks.h"
#include "movegen.h"
#include "sfen.h"
#include "usi.h"
#include "usi_engine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace chu;
using namespace chu::ab;

namespace {

constexpr int Inf = Win + 1;
constexpr int PlyCap = 1000;

int terminalScore(const StatusResult& r, Color turn, int ply) {
  if (r.winner < 0) return 0;
  return r.winner == turn ? Win - ply : ply - Win;
}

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

int pureMaterialStm(const Position& pos) {
  int pureMat = 0;
  for (int sq = 0; sq < kSquares; ++sq) {
    uint8_t pc = pos.at(sq);
    if (!pc) continue;
    pureMat += signedValue(pc, sq, 0);
  }
  return (pos.sideToMove == Sente ? 1 : -1) * pureMat;
}

struct Candidate {
  Move move;
  int rank;
};

// Quiescence search matching src/ab/search.cpp (depth <= 0), returning the PV.
int qsearchPV(State& s, int depth, int ply, int alpha, int beta, int qdepth,
              std::vector<Move>& pv, int64_t& nodes, int64_t nodeLimit) {
  pv.clear();
  ++nodes;
  if (nodeLimit > 0 && nodes > nodeLimit) return s.eval();
  const bool frontier = -depth >= qdepth;
  auto moves = generateLegal(s.pos);
  auto end = s.status(!moves.empty());
  if (end.end != GameEnd::Playing) return terminalScore(end, s.pos.sideToMove, ply);
  if (s.drawnByHistory()) return 0;

  const bool small = s.live[0] <= 2 || s.live[1] <= 2;
  const bool threatenedRoyal = !frontier && inCheck(s.pos, s.pos.sideToMove);

  std::vector<Candidate> ordered;
  for (Move m : moves) {
    int royals = 0;
    int gain = captureGain(s, m, royals);
    if (royals && royals == s.royals[!s.pos.sideToMove]) {
      pv.push_back(m);
      return Win - ply - 1;
    }
    if (frontier || (!threatenedRoyal && !small && !gain && !m.promote)) continue;
    int rank = gain ? 16 * gain - material(roleOf(s.pos.at(m.from))) : 0;
    if (m.promote) {
      rank += material(static_cast<Role>(promoteRole(roleOf(s.pos.at(m.from))))) -
              material(roleOf(s.pos.at(m.from)));
    }
    ordered.push_back({m, rank});
  }
  if (frontier) return s.eval();

  int best = -Inf;
  if (!threatenedRoyal && !small) {
    best = s.eval();
    alpha = std::max(alpha, best);
    if (alpha >= beta) return best;
  }
  std::stable_sort(ordered.begin(), ordered.end(),
                   [](const Candidate& a, const Candidate& b) { return a.rank > b.rank; });

  std::vector<Move> childPv;
  for (auto c : ordered) {
    Undo u = s.make(c.move);
    childPv.clear();
    int v = -qsearchPV(s, depth - 1, ply + 1, -beta, -alpha, qdepth, childPv, nodes, nodeLimit);
    s.undo(u);
    if (v > best) {
      best = v;
      pv.clear();
      pv.push_back(c.move);
      pv.insert(pv.end(), childPv.begin(), childPv.end());
    }
    alpha = std::max(alpha, best);
    if (alpha >= beta || best == Win - ply - 1) break;
  }
  return best;
}

struct QLeafResult {
  int qscore = 0;
  int pvLen = 0;
  bool terminal = false;
  bool inCheckStm = false;
  int leafMat = 0;
  Color leafStm = Sente;
  std::string leafSfen;
};

QLeafResult extractQLeaf(const Position& startPos, const Network* net, int qdepth, int64_t nodeLimit) {
  State s(startPos, {}, net, 2);
  std::vector<Move> pv;
  int64_t nodes = 0;
  int qscore = qsearchPV(s, 0, 0, -Inf, Inf, qdepth, pv, nodes, nodeLimit);

  Position leafPos = startPos;
  for (Move m : pv) leafPos.apply(m);
  State leafState(leafPos, {}, net, 2);
  auto leafMoves = generateLegal(leafPos);
  auto leafEnd = leafState.status(!leafMoves.empty());

  QLeafResult r;
  r.qscore = qscore;
  r.pvLen = int(pv.size());
  r.terminal = leafEnd.end != GameEnd::Playing;
  r.inCheckStm = inCheck(leafPos, leafPos.sideToMove);
  r.leafMat = pureMaterialStm(leafPos);
  r.leafStm = leafPos.sideToMove;
  r.leafSfen = toSfen(leafPos);
  return r;
}

struct BufferedLeaf {
  int ply = 0;
  int cpLeaf = 0;
  int pvLen = 0;
  int leafMat = 0;
  Color leafStm = Sente;
  std::string leafSfen;
};

bool sameMove(Move a, Move b) {
  return a.from == b.from && a.mid == b.mid && a.to == b.to && a.promote == b.promote;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc < 2) {
    throw std::runtime_error(
        "usage:\n"
        "  chustockfish-datagen qleaf NET QDEPTH NODELIMIT < sfens.txt\n"
        "  chustockfish-datagen selfplay NET GAMES SEED NODES QDEPTH RANDOM_PLIES [SAMPLE_MOD [SIBLING_MOD]]");
  }
  std::string mode = argv[1];

  auto loadNet = [](const std::string& arg) -> std::unique_ptr<Network> {
    if (arg == "handcrafted" || arg == "-" || arg.empty()) return nullptr;
    auto n = std::make_unique<Network>();
    n->load(arg);
    return n;
  };

  if (mode == "qleaf") {
    if (argc != 5) throw std::runtime_error("qleaf requires: NET QDEPTH NODELIMIT");
    auto net = loadNet(argv[2]);
    int qdepth = std::stoi(argv[3]);
    int64_t nodeLimit = std::stoll(argv[4]);
    for (std::string line; std::getline(std::cin, line);) {
      if (line.empty()) continue;
      std::string sfen = line.substr(0, line.find('\t'));
      Position pos;
      if (!parseSfen(sfen, pos)) throw std::runtime_error("invalid SFEN: " + sfen);
      auto r = extractQLeaf(pos, net.get(), qdepth, nodeLimit);
      std::cout << r.qscore << '\t' << r.pvLen << '\t' << int(r.terminal) << '\t'
                << int(r.inCheckStm) << '\t' << r.leafMat << '\t' << r.leafSfen << '\n';
    }
    return 0;
  }

  if (mode == "selfplay") {
    if (argc < 8 || argc > 10) {
      throw std::runtime_error(
          "selfplay requires: NET GAMES SEED NODES QDEPTH RANDOM_PLIES [SAMPLE_MOD [SIBLING_MOD]]");
    }
    auto net = loadNet(argv[2]);
    int games = std::stoi(argv[3]);
    uint64_t seed0 = std::stoull(argv[4]);
    int64_t nodesBudget = std::stoll(argv[5]);
    int qleafDepth = std::stoi(argv[6]);
    int randomPlies = std::stoi(argv[7]);
    int sampleMod = argc >= 9 ? std::max(1, std::stoi(argv[8])) : 3;
    int siblingMod = argc >= 10 ? std::max(0, std::stoi(argv[9])) : 0;

    std::atomic<bool> stop{false};
    Search search(stop);

    for (int g = 0; g < games; ++g) {
      uint64_t gameId = seed0 + uint64_t(g);
      std::mt19937_64 rng(gameId * 6364136223846793005ULL + 1442695040888963407ULL);

      Position pos;
      parseSfen(kStartSfen, pos);
      std::vector<uint64_t> history;
      std::unordered_map<uint64_t, int> seen;
      seen[positionKey(pos)] = 1;

      std::vector<BufferedLeaf> leaves;
      double outcomeSente = 0.5;
      int ply = 0;

      for (; ply < PlyCap; ++ply) {
        auto moves = generateLegal(pos);
        State st(pos, history, net.get(), 2);
        auto end = st.status(!moves.empty());
        if (end.end != GameEnd::Playing) {
          outcomeSente = end.winner < 0 ? 0.5 : (end.winner == Sente ? 1.0 : 0.0);
          break;
        }
        if (seen[positionKey(pos)] >= 4) {
          outcomeSente = 0.5;
          break;
        }

        Move chosen;
        if (ply < randomPlies) {
          chosen = moves[rng() % moves.size()];
        } else {
          Limits lim;
          lim.nodes = nodesBudget;
          lim.qdepth = 2;
          lim.rootGuardNodes = 500;
          lim.threads = 1;
          auto res = search.run(st, lim);
          chosen = res.move.from >= 0 ? res.move : moves.front();

          // Optional small exploration in the first 4 searched plies for trajectory variety
          if (ply < randomPlies + 4 && moves.size() > 1 && (rng() % 5 == 0)) {
            chosen = moves[rng() % moves.size()];
          }

          bool wantLeaf = ((ply - randomPlies) % sampleMod == 0);
          if (wantLeaf && std::abs(res.score) < 24000) {
            auto ql = extractQLeaf(pos, net.get(), qleafDepth, 30000);
            if (!ql.terminal && !ql.inCheckStm && std::abs(ql.qscore) < 24000) {
              int cpLeaf = (ql.leafStm == pos.sideToMove) ? res.score : -res.score;
              leaves.push_back({ply, cpLeaf, ql.pvLen, ql.leafMat, ql.leafStm, ql.leafSfen});
            }
          }

          // Optional 3-sibling ranking root extraction (PV + 2 sampled distinct candidates)
          if (siblingMod > 0 && ((ply - randomPlies) % siblingMod == 0) && moves.size() >= 3 &&
              std::abs(res.score) < 24000) {
            std::vector<Move> cands;
            cands.push_back(chosen);
            std::vector<Move> others;
            others.reserve(moves.size());
            for (Move m : moves) {
              if (!sameMove(m, chosen)) others.push_back(m);
            }
            std::shuffle(others.begin(), others.end(), rng);
            // Pick one capture/promotion if available, plus one random quiet move.
            Move noisy{};
            for (Move m : others) {
              int tr = 0;
              if (captureGain(st, m, tr) > 0 || m.promote) {
                noisy = m;
                break;
              }
            }
            if (noisy.from >= 0) cands.push_back(noisy);
            for (Move m : others) {
              if (cands.size() == 3) break;
              if (std::none_of(cands.begin(), cands.end(), [&](Move x) { return sameMove(x, m); })) {
                cands.push_back(m);
              }
            }
            if (cands.size() == 3) {
              Limits slim;
              slim.nodes = std::max<int64_t>(1000, nodesBudget / 2);
              slim.qdepth = 2;
              slim.rootGuardNodes = 250;
              slim.threads = 1;
              bool okAll = true;
              std::string outLine = "S\t" + std::to_string(gameId) + "\t" + toSfen(pos);
              for (Move cm : cands) {
                Position cpPos = pos;
                cpPos.apply(cm);
                std::vector<uint64_t> chist = history;
                chist.push_back(positionKey(pos));
                State cst(cpPos, chist, net.get(), 2);
                auto cres = search.run(cst, slim);
                if (std::abs(cres.score) >= 24000) {
                  okAll = false;
                  break;
                }
                auto cql = extractQLeaf(cpPos, net.get(), qleafDepth, 30000);
                if (cql.terminal || cql.inCheckStm || std::abs(cql.qscore) >= 24000) {
                  okAll = false;
                  break;
                }
                // backup_sign converts leaf_stm eval to root mover's perspective:
                // after mover plays cm (1 ply) + pvLen plies, leaf_stm == root_stm iff (1+pvLen) is even.
                int sign = ((1 + cql.pvLen) % 2 == 0) ? 1 : -1;
                int cpMover = -cres.score;  // cres.score is from child side-to-move's view
                outLine += "\t" + std::to_string(sign) + "," + std::to_string(cpMover) + "," + cql.leafSfen;
              }
              if (okAll) std::cout << outLine << '\n';
            }
          }
        }

        history.push_back(positionKey(pos));
        pos.apply(chosen);
        ++seen[positionKey(pos)];
      }

      for (const auto& lf : leaves) {
        double zLeaf = (lf.leafStm == Sente) ? outcomeSente : (1.0 - outcomeSente);
        std::cout << "L\t" << gameId << '\t' << lf.ply << '\t' << lf.cpLeaf << '\t'
                  << zLeaf << '\t' << lf.pvLen << '\t' << lf.leafMat << '\t' << lf.leafSfen << '\n';
      }
    }
    return 0;
  }

  throw std::runtime_error("unknown datagen mode: " + mode);
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
