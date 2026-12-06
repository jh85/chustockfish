#include "search.h"
#include "../usi_engine.h"
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <thread>

using namespace chu;
using namespace chu::ab;

namespace {
int64_t number(const std::vector<std::string>& t, const char* name, int64_t fallback) {
  auto i = std::find(t.begin(), t.end(), name);
  if (i == t.end() || ++i == t.end()) return fallback;
  return std::clamp<int64_t>(std::stoll(*i), 0, INT32_MAX);
}
}  // namespace

int main() {
  Position pos;
  std::vector<uint64_t> history;
  std::vector<std::string> previous;
  std::unique_ptr<Network> net;
  bool valid = false, ended = false, pvs = true, fastQLeaf = false;
  int qdepth = 6, advance = 2, threads = 1, rootGuardNodes = 0, moveTimeMs = 0, hashMb = 64;
  std::atomic<bool> stop{false};
  Search search(stop, size_t(hashMb));
  std::thread worker;
  auto join = [&] {
    if (worker.joinable()) {
      stop = true;
      worker.join();
    }
  };
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream input(line);
    std::vector<std::string> t{std::istream_iterator<std::string>(input), {}};
    if (t.empty()) continue;
    auto cmd = t.front();
    if (cmd != "go" && cmd != "position" && cmd != "stop" && cmd != "setoption" &&
        cmd != "quit" && cmd != "usi" && cmd != "isready" && cmd != "usinewgame" &&
        cmd != "gameover" && cmd != "eval") continue;
    join();
    try {
      if (cmd == "quit") break;
      if (cmd == "usi") {
        std::cout << "id name ChuStockfish\nid author ChuStockfish contributors\n"
                     "option name EvalFile type string default handcrafted\n"
                     "option name Hash type spin default 64 min 1 max 4096\n"
                     "option name QDepth type spin default 6 min 0 max 12\n"
                     "option name Advance type spin default 2 min 0 max 12\n"
                     "option name Threads type spin default 1 min 1 max 32\n"
                     "option name PVS type check default true\n"
                     "option name RootGuardNodes type spin default 0 min 0 max 1000000\n"
                     "option name FastQLeaf type check default false\n"
                     "option name MoveTimeMs type spin default 0 min 0 max 600000\nusiok\n";
      } else if (cmd == "isready") {
        std::cout << "readyok\n";
      } else if (cmd == "setoption") {
        std::string name, value;
        if (!parseSetOption(t, name, value)) throw std::runtime_error("invalid option");
        if (name == "EvalFile") {
          if (value == "handcrafted") net.reset();
          else {
            auto fresh = std::make_unique<Network>();
            fresh->load(value);
            net = std::move(fresh);
          }
        } else if (name == "Hash") {
          hashMb = std::clamp(std::stoi(value), 1, 4096);
          search.setHashMb(size_t(hashMb));
        } else if (name == "QDepth") qdepth = std::clamp(std::stoi(value), 0, 12);
        else if (name == "Advance") advance = std::clamp(std::stoi(value), 0, 12);
        else if (name == "Threads") threads = std::clamp(std::stoi(value), 1, 32);
        else if (name == "PVS") pvs = value == "true";
        else if (name == "RootGuardNodes") rootGuardNodes = std::clamp(std::stoi(value), 0, 1000000);
        else if (name == "FastQLeaf") fastQLeaf = value == "true";
        else if (name == "MoveTimeMs") moveTimeMs = std::clamp(std::stoi(value), 0, 600000);
      } else if (cmd == "usinewgame" || cmd == "gameover") {
        valid = false;
        ended = cmd == "gameover";
        previous.clear();
        history.clear();
        search.clear();
      } else if (cmd == "position") {
        if (ended) std::cout << "info string error position after gameover without usinewgame\n";
        ended = false;
        bool extend = valid && previous.size() <= t.size() &&
                      std::equal(previous.begin(), previous.end(), t.begin());
        valid = false;
        if (extend) {
          size_t i = previous.size();
          if (std::find(previous.begin(), previous.end(), "moves") == previous.end() && i < t.size()) {
            if (t[i++] != "moves") throw std::runtime_error("expected moves");
          }
          for (; i < t.size(); ++i) {
            Move m;
            if (!parseUsiMove(t[i], m) || !isLegal(pos, m)) throw std::runtime_error("illegal move");
            history.push_back(positionKey(pos));
            pos.apply(m);
          }
        } else {
          history.clear();
          std::string err;
          if (!parseUsiPosition(t, RuleSet::Lishogi, pos, err, [&](auto& p, auto&) {
                history.push_back(positionKey(p));
              })) throw std::runtime_error(err);
        }
        valid = true;
        previous = t;
      } else if (cmd == "eval" && valid) {
        std::cout << "eval " << State(pos, history, net.get(), advance).eval() << "\n";
      } else if (cmd == "go") {
        auto id = goId(t);
        std::string tail = id.empty() ? "" : " id " + id;
        if (!valid) {
          std::cout << "bestmove resign" << tail << std::endl;
          continue;
        }
        Limits l;
        l.threads = threads;
        l.pvs = pvs;
        l.fastQLeaf = fastQLeaf;
        l.rootGuardNodes = rootGuardNodes;
        l.qdepth = qdepth;
        l.depth = int(std::clamp<int64_t>(number(t, "depth", 64), 1, 128));
        l.nodes = number(t, "nodes", 0);
        l.ms = number(t, "movetime", -1);
        auto rest = number(t, pos.sideToMove == Sente ? "btime" : "wtime", -1);
        auto inc = number(t, pos.sideToMove == Sente ? "binc" : "winc", 0);
        auto byo = number(t, "byoyomi", 0);
        if (l.ms < 0 && (rest >= 0 || byo)) {
          rest = std::max<int64_t>(0, rest);
          if (moveTimeMs > 0) {
            int64_t cap = std::max<int64_t>(100, rest / 2 + byo * 9 / 10);
            l.ms = std::min<int64_t>(moveTimeMs, cap);
          } else {
            l.softMs = std::min(rest / 35 + inc * 7 / 10, rest / 4) + byo * 8 / 10;
            l.ms = std::min(rest / 12 + inc * 9 / 10, rest / 2) + byo * 9 / 10;
          }
        }
        stop = false;
        worker = std::thread([&, l, tail] {
          State state(pos, history, net.get(), advance);
          auto r = search.run(state, l);
          std::cout << "info depth " << r.depth << " nodes " << r.nodes << " qnodes " << r.qnodes
                    << " tthits " << r.hits << " score cp " << r.score;
          if (l.rootGuardNodes) {
            std::cout << " guardprobes " << r.guardProbes << " guardnodes " << r.guardNodes
                      << " guardunknown " << r.guardUnknown << " guardus " << r.guardUs
                      << " guardrejected " << r.guardRejected.size();
            for (Move m : r.guardRejected) std::cout << ' ' << moveToUsi(m);
          }
          std::cout << "\nbestmove " << (r.move.from < 0 ? "resign" : moveToUsi(r.move)) << tail << std::endl;
        });
      }
    } catch (const std::exception& e) {
      std::cout << "info string error " << e.what() << "\n";
    }
    std::cout.flush();
  }
  join();
}
