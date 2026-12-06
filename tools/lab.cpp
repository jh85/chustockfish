// Fixed-work diagnostics and self-generated training trajectories.
#include "ab/search.h"
#include "ab/solve.h"
#include "usi_engine.h"
#include <chrono>
#include <iostream>
#include <random>
#include <sstream>
#include <iterator>
#include <stdexcept>

using namespace chu;
using namespace chu::ab;
int main(int argc, char** argv) try {
  if (argc < 2) throw std::runtime_error("usage: ab-lab bench DEPTH QDEPTH PVS [NET [THREADS [FAST_Q_LEAF]]] < sfens | game SEED | material | evalbench NET | solve DEPTH NODES SFEN | guard3 NODES < usi-positions");
  std::string mode = argv[1];
  std::atomic<bool> stop{false};
  Search search(stop);
  Limits limits;
  if (mode == "material") {
    for (int i = 0; i < RoleCount; ++i) std::cout << material(Role(i)) << '\n';
  } else if (mode == "evalbench" && argc == 3) {
    Network net;
    net.load(argv[2]);
    int64_t incrementalNs = 0, refreshNs = 0, samples = 0;
    int64_t incrementalSum = 0, refreshSum = 0;
    using Clock = std::chrono::steady_clock;
    for (std::string line; std::getline(std::cin, line);) {
      Position pos;
      if (!parseSfen(line.substr(0, line.find('\t')), pos)) throw std::runtime_error("invalid SFEN");
      State state(pos, {}, &net);
      auto moves = generateLegal(pos);
      auto start = Clock::now();
      for (auto m : moves) {
        auto u = state.make(m);
        incrementalSum += state.eval();
        state.undo(u);
      }
      auto mid = Clock::now();
      for (auto m : moves) {
        auto child = pos;
        child.apply(m);
        refreshSum += State(child, {}, &net).eval();
      }
      auto end = Clock::now();
      incrementalNs += std::chrono::duration_cast<std::chrono::nanoseconds>(mid-start).count();
      refreshNs += std::chrono::duration_cast<std::chrono::nanoseconds>(end-mid).count();
      samples += moves.size();
    }
    if (!samples || incrementalSum != refreshSum) throw std::runtime_error("refresh mismatch");
    std::cout << samples << " updates, make/eval/undo " << incrementalNs/samples
              << " ns, copy/apply/refresh/eval " << refreshNs/samples << " ns\n";
  } else if (mode == "guard3" && argc == 3) {
    const auto limit = std::stoll(argv[2]);
    if (limit < 1) throw std::runtime_error("guard3 requires a positive budget");
    for (std::string line; std::getline(std::cin, line);) {
      std::istringstream in(line);
      std::vector<std::string> tokens{std::istream_iterator<std::string>(in), {}};
      Position pos;
      std::string error;
      std::vector<uint64_t> history;
      if (tokens.empty() || tokens.front() != "position" ||
          !parseUsiPosition(tokens, RuleSet::Lishogi, pos, error, [&](auto& p, auto&) {
            history.push_back(positionKey(p));
          })) throw std::runtime_error("invalid guard3 position: " + error);
      State state(pos, history);
      int64_t nodes = 0;
      auto verdict = proveWinInThree(state, limit, [&]{ ++nodes; return true; });
      std::cout << (verdict == Proof::Yes ? "win" : verdict == Proof::Unknown ? "unknown" : "no-within-depth")
                << '\t' << nodes << '\n';
    }
  } else if (mode == "solve" && argc == 5) {
    Position pos;
    int depth = std::stoi(argv[2]);
    int64_t budget = std::stoll(argv[3]);
    if (!parseSfen(argv[4], pos) || depth < 0 || depth > 128 || budget < 0)
      throw std::runtime_error("expected solve DEPTH NODES 'SFEN'");
    State state(pos);
    auto answer = solve(state, pos.sideToMove, depth, budget);
    std::cout << (answer == Proof::Yes ? "win" : answer == Proof::Unknown ? "unknown" : "no-within-depth") << '\n';
  } else if (mode == "game" && argc == 3) {
    std::mt19937 rng(std::stoul(argv[2]));
    Position p;
    parseSfen(kStartSfen, p);
    State state(p);
    limits.depth = 1;
    limits.qdepth = 1;
    // Mix uniform play with sampled searched moves to reach different phases.
    for (int ply = 0; ply < 1000; ++ply) {
      auto moves = generateLegal(state.pos);
      if (state.status(!moves.empty()).end != GameEnd::Playing || state.drawnByHistory()) break;
      Move move = moves[rng() % moves.size()];
      if (ply % 7 == 5) {
        auto r = search.run(state, limits);
        std::cout << toSfen(state.pos) << '\t' << state.eval() << '\t' << r.score << '\n';
        move = r.move;
      }
      state.make(move);
    }
  } else if (mode == "bench" && (argc >= 5 && argc <= 8)) {
    limits.depth = std::stoi(argv[2]);
    limits.qdepth = std::stoi(argv[3]);
    limits.pvs = std::stoi(argv[4]);
    Network net;
    bool nnue = argc >= 6 && std::string(argv[5]) != "handcrafted";
    if (nnue) net.load(argv[5]);
    if (argc >= 7) limits.threads = std::clamp(std::stoi(argv[6]), 1, 16);
    if (argc == 8) limits.fastQLeaf = std::stoi(argv[7]) != 0;
    for (std::string line; std::getline(std::cin, line);) {
      Position pos;
      if (!parseSfen(line.substr(0, line.find('\t')), pos)) throw std::runtime_error("invalid SFEN");
      State state(pos, {}, nnue ? &net : nullptr);
      auto t = std::chrono::steady_clock::now();
      auto r = search.run(state, limits);
      auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t);
      std::cout << r.depth << '\t' << r.score << '\t' << r.nodes << '\t' << r.qnodes << '\t'
                << r.hits << '\t' << us.count() << '\t' << (r.move.from < 0 ? "-" : moveToUsi(r.move)) << '\n';
    }
  } else throw std::runtime_error("invalid lab arguments");
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
