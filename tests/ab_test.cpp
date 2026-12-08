#include "ab/search.h"
#include "ab/solve.h"
#include "attacks.h"
#include "usi_engine.h"
#include <cassert>
#include <fstream>
#include <iostream>
#include <random>

using namespace chu;
using namespace chu::ab;
namespace {
Position parse(const std::string& text) {
  Position p;
  assert(parseSfen(text, p));
  return p;
}
void checkLeafPredicates(const Position& pos, const std::vector<Move>& moves) {
  assert(hasLegalMove(pos) == !moves.empty());
  const bool royalAttacked = inCheck(pos, !pos.sideToMove);
  std::vector<Move> expectedTac;
  for (Move m : moves) {
    bool isCap = false;
    for (int sq : {m.mid, m.to}) {
      if (sq != kNoSquare && sq != m.from && pos.at(sq)) {
        isCap = true;
        if (isRoyal(roleOf(pos.at(sq)))) assert(royalAttacked);
      }
    }
    if (isCap || m.promote) expectedTac.push_back(m);
  }
  std::vector<Move> gotTac;
  generateTacticalInto(pos, gotTac);
  assert(gotTac.size() == expectedTac.size());
  for (size_t i = 0; i < expectedTac.size(); ++i) {
    assert(gotTac[i].from == expectedTac[i].from &&
           gotTac[i].mid == expectedTac[i].mid &&
           gotTac[i].to == expectedTac[i].to &&
           gotTac[i].promote == expectedTac[i].promote);
  }
}
void check(const State& state, const Position& ref) {
  State full(ref, {}, state.net, state.advance);
  assert(toSfen(state.pos) == toSfen(ref) && state.pos.rules == ref.rules);
  assert(state.key == positionKey(ref) && state.history.back() == state.key);
  assert(state.balance == full.balance && state.acc == full.acc && state.eval() == full.eval());
  assert(state.goteAcc == full.goteAcc);
  if (state.net && state.net->dualNet) {
    for (int p : {0, 1}) {
      assert(state.dualAcc.acc[p] == full.dualAcc.acc[p]);
      assert(state.dualAcc.psqt[p] == full.dualAcc.psqt[p]);
      assert(state.dualAcc.bucket[p] == full.dualAcc.bucket[p]);
    }
  }
  for (int i : {0,1}) {
    assert(state.live[i] == full.live[i] && state.royals[i] == full.royals[i]);
  }
  auto a = state.status(!generateLegal(ref).empty()), b = evaluateStatus(ref);
  assert(a.end == b.end && a.winner == b.winner);
}
void roundTrip(State& state, const Move& m) {
  State before = state;
  Position ref = state.pos;
  ref.apply(m);
  auto u = state.make(m);
  check(state, ref);
  state.undo(u);
  check(state, before.pos);
  assert(state.ttKey() == before.ttKey() && state.history == before.history && state.start == before.start);
}
void checkLionDistances() {
  Network net;
  net.lionRoyalDistance = true;
  net.weights.resize((Features + LionDistanceRows) * NarrowWidth);
  for (int d = 1; d <= LionDistanceRows; ++d)
    net.weights[(Features+d-1)*NarrowWidth+d] = 1;
  // Each channel d counts Sente lions at distance d minus Gote lions at d.
  auto expect = [](const State& s, std::initializer_list<int> signedDistances) {
    Acc expected{};
    for (int d : signedDistances) expected[std::abs(d)] += d > 0 ? 1 : -1;
    assert(s.acc == expected);
  };
  auto example = [&](const char* sfen, const char* usi, std::initializer_list<int> before,
                     std::initializer_list<int> after) {
    State s(parse(sfen), {}, &net);
    Move m;
    assert(parseUsiMove(usi, m) && isLegal(s.pos, m));
    expect(s, before);
    auto undo = s.make(m);
    expect(s, after);
    check(s, s.pos);
    s.undo(undo);
    expect(s, before);
  };
  const char* dual = "p11/12/12/12/4+e7/5k6/6N5/12/12/12/12/11K b - 1";
  example(dual, "6g7f6g", {1}, {2});  // Igui removes the nearer king.
  example(dual, "6g7f8e", {1}, {});   // Both enemy royals disappear.
  example(dual, "6g5g6g", {1}, {1});  // Empty return.
  example("11k/12/12/12/6O5/12/12/12/12/12/12/K11 b - 1", "6e6c+", {}, {5});
  example("k11/12/6n5/12/6E5/12/12/12/12/12/12/K11 b - 1", "6e6d+", {-9}, {-1});
  expect(State(parse("k11/12/2N9/12/4+O7/12/12/12/12/9n2/12/11K b - 1"), {}, &net),
         {2, 4, -2});  // Signed cancellation and a promoted kirin.
}
void checkRootGuard(const Network& net) {
  // Game 1356164: the shallow material search prefers 6c5c. There is a
  // three-ply refutation; the alternative 6c5d survives all three plies.
  Position root = parse("+B3+O7/4+X1t5/6k5/5tg1s3/12/11+L/7P4/5P6/3P2M3P1/12/3ST1E1T3/2C1GK1GSC2 w - 246");
  auto after = [&](const char* text) {
    State s(root, {}, &net);
    Move m;
    assert(parseUsiMove(text,m) && isLegal(root,m));
    s.make(m);
    return s;
  };
  auto bad = after("6c5c"), good = after("6c5d");
  auto allow = [] { return true; };
  assert(proveWinInThree(bad,2000,allow)==Proof::Yes);
  assert(proveWinInThree(good,100000,allow)==Proof::NoWithinDepth);
  assert(proveWinInThree(bad,1,allow)==Proof::Unknown);
  for (auto* child : {&good,&bad}) {
    int64_t budget = 1000000;
    assert(solve(*child,child->pos.sideToMove,3,budget)==(child==&bad ? Proof::Yes : Proof::NoWithinDepth));
  }
  auto before = bad;
  int calls = 0;
  assert(proveWinInThree(bad,2000,[&] { return ++calls < 30; })==Proof::Unknown);
  check(bad,before.pos);
  assert(bad.context==before.context && bad.history==before.history && bad.start==before.start);
  auto nearCap = bad.pos;
  nearCap.moveNumber = 1000;
  State capped(nearCap);
  assert(proveWinInThree(capped,100000,allow)==Proof::NoWithinDepth);
  State secondRoyal(parse("p10+e/12/12/12/12/5k6/6N5/12/12/12/12/11K b - 1"));
  assert(proveWinInThree(secondRoyal,100000,allow)==Proof::NoWithinDepth);

  std::atomic<bool> stop{false};
  Search search(stop);
  Limits l;
  l.depth=1;
  l.qdepth=0;
  State s(root);
  auto off=search.run(s,l);
  assert(moveToUsi(off.move)=="6c5c" && !off.guardProbes);
  l.rootGuardNodes=1;
  auto unknown=search.run(s,l);
  assert(moveToUsi(unknown.move)=="6c5c" && unknown.guardUnknown==1 && unknown.guardRejected.empty());
  l.rootGuardNodes=2000;
  for (int threads : {1,2}) {
    l.threads=threads;
    for (bool pvs : {false,true}) {
      l.pvs=pvs;
      auto on=search.run(s,l);
      assert(on.guardRejected.size()==1 && moveToUsi(on.guardRejected[0])=="6c5c");
      assert(moveToUsi(on.move)=="6c5d" && on.guardNodes<=8000);
      assert(on.depth==1 && on.nodes>=on.guardNodes);
      check(s,root);
    }
  }
  l.threads=1;
  l.pvs=false;  // Match the node count of the unguarded reference above.
  l.nodes=off.nodes+1;
  auto cut=search.run(s,l);
  assert(cut.nodes==l.nodes && cut.guardUnknown==1 && cut.depth==1 && moveToUsi(cut.move)=="6c5c");
  // Interrupt the replacement search just after proving the first move loses.
  calls=0;
  assert(proveWinInThree(bad,2000,[&] { ++calls; return true; })==Proof::Yes);
  l.nodes=off.nodes+calls;
  auto retry=search.run(s,l);
  assert(retry.guardRejected.size()==1 && isLegal(root,retry.move) && moveToUsi(retry.move)!="6c5c");
  check(s,root);
  // When all moves lose the player must still return a legal move.
  State doomed(parse("lQ9+L/a8c2/f2c1N2sfv1/p2k4t1p1/2g1e7/12/A11/10P1/LP2PP3P2/5G+r2VM1/1V1CTO6/1F1SGKE1SCF1 w - 186"));
  l.nodes=0;
  auto all=search.run(doomed,l);
  assert(all.guardRejected.size()==generateLegal(doomed.pos).size() && isLegal(doomed.pos,all.move));
  assert(moveToUsi(all.move)==moveToUsi(all.guardRejected.front()));
}
int perft(State& state, int d) {
  auto moves = generateLegal(state.pos);
  if (!d || state.drawnByHistory() || state.status(!moves.empty()).end != GameEnd::Playing) return 1;
  int total = 0;
  for (auto m : moves) {
    auto u = state.make(m);
    total += perft(state, d-1);
    state.undo(u);
  }
  return total;
}
// Independent copy/apply full-width minimax. At the exact static horizon
// qdepth=0 still recognizes the capture of the last royal in one move.
int oracle(Position pos, int depth, int ply, const std::vector<uint64_t>& earlier) {
  auto end = evaluateStatus(pos);
  if (end.end != GameEnd::Playing)
    return end.winner < 0 ? 0 : end.winner == pos.sideToMove ? Win-ply : ply-Win;
  uint64_t key = positionKey(pos);
  if (pos.moveNumber >= 1001 || std::count(earlier.begin(), earlier.end(), key) >= 3) return 0;
  auto path = earlier;
  path.push_back(key);
  int best = -Win-1;
  for (auto m : generateLegal(pos)) {
    Position child = pos;
    child.apply(m);
    if (depth) best = std::max(best, -oracle(child, depth-1, ply+1, path));
    else if (std::none_of(child.board.begin(), child.board.end(), [&](uint8_t pc) {
      return pc && colorOf(pc)==child.sideToMove && isRoyal(roleOf(pc));
    })) return Win-ply-1;
  }
  return depth ? best : State(pos).eval();
}
}
int main(int argc, char** argv) {
  checkLionDistances();
  {
    Network fine;
    fine.fineReadout = true;
    Acc acc{};
    acc[1] = 256;
    fine.output[1] = -20;  // -0.9765625 cp truncates toward zero.
    assert(fine.score(acc) == 0);
    fine.output[1] = -21;
    assert(fine.score(acc) == -1);
    acc[0] = 32768;
    fine.output[0] = 10480;  // Material coefficient 655 expressed at scale 2048.
    assert(fine.score(acc) == 24000);
    acc[0] = -32768;
    assert(fine.score(acc) == -24000);
  }
  {
    Network mixer;
    mixer.width = WideWidth;
    mixer.mixWeights.resize(Network::MixUnits * WideWidth);
    mixer.mixWeights[1] = Network::MixScale;
    mixer.mixBias[0] = 64;
    mixer.output[1] = 2048;
    Acc acc{};
    acc[1] = 128;
    assert(mixer.score(acc, 1) == 50);
    assert(mixer.score(acc, -1) == -100);  // Flip inputs before applying the biased gate.
    acc[1] = 4096;
    assert(mixer.score(acc, 1) == 100);
    assert(mixer.score(acc, -1) == -100);
  }
  {
    // Verify CHUNN008 two-perspective SCReLU + PSQT + 16 King-bucket incremental,
    // refresh, color-swap symmetry, and lazy DualAccStack parity.
    Network dual;
    dual.dualNet = true;
    dual.halfWidth = HalfWide;
    dual.width = 2 * HalfWide;
    dual.kingBuckets = 16;
    dual.dualL1 = 16;
    dual.dualL2 = 16;
    const size_t rows = size_t(dual.kingBuckets) * size_t(DualBaseFeatures);
    dual.ftWeights.resize(rows * size_t(HalfWide));
    dual.ftPsqt.resize(rows);
    dual.dualL1Weights.resize(size_t(dual.dualL1) * size_t(2 * HalfWide));
    dual.dualL1Bias.resize(dual.dualL1);
    dual.dualL2Weights.resize(size_t(dual.dualL2) * size_t(dual.dualL1));
    dual.dualL2Bias.resize(dual.dualL2);
    dual.dualOutWeights.resize(dual.dualL2);
    std::mt19937 drng(202608);
    for (auto& w : dual.ftWeights) w = int16_t(int(drng() % 65) - 32);
    for (int i = 0; i < HalfWide; ++i) dual.ftBias[i] = int16_t(int(drng() % 65) - 32);
    for (auto& p : dual.ftPsqt) p = int32_t(int(drng() % 2001) - 1000);
    for (auto& w : dual.dualL1Weights) w = int8_t(int(drng() % 65) - 32);
    for (auto& b : dual.dualL1Bias) b = int32_t(int(drng() % 4001) - 2000);
    for (auto& w : dual.dualL2Weights) w = int8_t(int(drng() % 65) - 32);
    for (auto& b : dual.dualL2Bias) b = int32_t(int(drng() % 4001) - 2000);
    for (auto& w : dual.dualOutWeights) w = int16_t(int(drng() % 2001) - 1000);
    dual.dualOutBias = {12345};
    for (const char* sfen : {
           kStartSfen,
           "p11/12/12/12/4+e7/5k6/6N5/12/12/12/12/11K b - 1",
           "11k/12/12/12/6E5/12/12/12/12/12/12/K11 b - 1",
           "+B3+O7/4+X1t5/6k5/5tg1s3/12/11+L/7P4/5P6/3P2M3P1/12/3ST1E1T3/2C1GK1GSC2 w - 246"
         }) {
      Position pos = parse(sfen);
      State s(pos, {}, &dual);
      State sf(pos.flipped(), {}, &dual);
      assert(s.eval() == sf.eval());  // Exact color-swap symmetry.
      DualAccStack dstack;
      dstack.reset(s.dualAcc);
      State slazy(pos, {}, &dual);
      slazy.dualStack = &dstack;
      auto moves = generateLegal(pos);
      for (Move m : moves) {
        roundTrip(s, m);
        auto u1 = s.make(m);
        auto u2 = slazy.make(m);
        assert(slazy.eval(true) == s.eval());
        assert(slazy.eval(false) == s.eval());
        // Test 2-ply chain including bucket-crossing refreshes
        auto m2s = generateLegal(s.pos);
        for (size_t j = 0; j < std::min<size_t>(5, m2s.size()); ++j) {
          auto u1b = s.make(m2s[j]);
          auto u2b = slazy.make(m2s[j]);
          assert(slazy.eval(true) == s.eval());
          assert(slazy.eval(false) == s.eval());
          s.undo(u1b);
          slazy.undo(u2b);
        }
        s.undo(u1);
        slazy.undo(u2);
      }
    }
  }
  {
    // Verify CHUNN010: 18 horizontally-mirrored 2x2 King buckets + 32 tactical aux
    // features/persp + 8 layer stacks (incremental, lazy stack, color-swap & H-mirror symmetry).
    Network v10;
    v10.dualNet = true;
    v10.halfWidth = HalfWide;
    v10.width = 2 * HalfWide;
    v10.kingBuckets = 18;
    v10.auxPerPersp = DualAuxPerPersp;
    v10.dualL1 = 16;
    v10.dualL2 = 16;
    v10.layerStacks = 8;
    const size_t rows = size_t(v10.kingBuckets) * size_t(DualBaseFeatures);
    const size_t l1In = size_t(2 * HalfWide + 2 * DualAuxPerPersp);
    v10.ftWeights.resize(rows * size_t(HalfWide));
    v10.ftPsqt.resize(rows);
    v10.dualL1Weights.resize(size_t(v10.layerStacks) * size_t(v10.dualL1) * l1In);
    v10.dualL1Bias.resize(size_t(v10.layerStacks) * size_t(v10.dualL1));
    v10.dualL2Weights.resize(size_t(v10.layerStacks) * size_t(v10.dualL2) * size_t(v10.dualL1));
    v10.dualL2Bias.resize(size_t(v10.layerStacks) * size_t(v10.dualL2));
    v10.dualOutWeights.resize(size_t(v10.layerStacks) * size_t(v10.dualL2));
    v10.dualOutBias.resize(v10.layerStacks);
    std::mt19937 vrng(202610);
    for (auto& w : v10.ftWeights) w = int16_t(int(vrng() % 65) - 32);
    for (int i = 0; i < HalfWide; ++i) v10.ftBias[i] = int16_t(int(vrng() % 65) - 32);
    for (auto& p : v10.ftPsqt) p = int32_t(int(vrng() % 2001) - 1000);
    for (auto& w : v10.dualL1Weights) w = int8_t(int(vrng() % 65) - 32);
    for (auto& b : v10.dualL1Bias) b = int32_t(int(vrng() % 4001) - 2000);
    for (auto& w : v10.dualL2Weights) w = int8_t(int(vrng() % 65) - 32);
    for (auto& b : v10.dualL2Bias) b = int32_t(int(vrng() % 4001) - 2000);
    for (auto& w : v10.dualOutWeights) w = int16_t(int(vrng() % 2001) - 1000);
    for (auto& b : v10.dualOutBias) b = int32_t(int(vrng() % 20001) - 10000);

    auto mirrorPosH = [](const Position& src) {
      Position dst = src;
      dst.board.fill(0);
      for (int sq = 0; sq < kSquares; ++sq) {
        if (src.board[sq]) dst.board[makeSq(11 - sqX(sq), sqY(sq))] = src.board[sq];
      }
      if (src.lastLionCapture >= 0) {
        dst.lastLionCapture = makeSq(11 - sqX(src.lastLionCapture), sqY(src.lastLionCapture));
      }
      return dst;
    };

    for (const char* sfen : {
           kStartSfen,
           "p11/12/12/12/4+e7/5k6/6N5/12/12/12/12/5K6 b - 1",  // King on file 6/7 boundary (x=5/6)!
           "+B3+O7/4+X1t5/6k5/5tg1s3/12/11+L/7P4/5P6/3P2M3P1/12/3ST1E1T3/2C1GK1GSC2 w - 246"
         }) {
      Position pos = parse(sfen);
      State s(pos, {}, &v10);
      State sf(pos.flipped(), {}, &v10);
      State sh(mirrorPosH(pos), {}, &v10);
      assert(s.eval() == sf.eval());  // Exact color-swap symmetry.
      assert(s.eval() == sh.eval());  // Exact horizontal-mirror symmetry (HalfKAv2_hm + aux)!
      DualAccStack dstack;
      dstack.reset(s.dualAcc);
      State slazy(pos, {}, &v10);
      slazy.dualStack = &dstack;
      auto moves = generateLegal(pos);
      for (Move m : moves) {
        roundTrip(s, m);
        auto u1 = s.make(m);
        auto u2 = slazy.make(m);
        assert(slazy.eval(true) == s.eval());
        assert(slazy.eval(false) == s.eval());
        s.undo(u1);
        slazy.undo(u2);
      }
    }
  }
  Network net;
  net.load(argc > 1 ? argv[1] : "tests/fixtures/pilot.nnue");
  checkRootGuard(net);
  int edges = 0;
  std::ifstream fixtures("tests/perft_cases.tsv");
  assert(fixtures);
  for (std::string line; std::getline(fixtures,line);) {
    State state(parse(line.substr(0,line.find('\t'))), {}, &net);
    auto moves = generateLegal(state.pos);
    checkLeafPredicates(state.pos, moves);
    for (auto m : moves) { roundTrip(state, m); ++edges; }
    Position jcsa = state.pos;
    jcsa.rules = RuleSet::JCSA;
    checkLeafPredicates(jcsa, generateLegal(jcsa));
  }
  std::mt19937 rng(9185);
  for (int game=0; game<20; ++game) {
    State s(parse(kStartSfen), {}, &net);
    std::vector<Undo> stack;
    Position ref = s.pos;
    for (int ply=0; ply<250; ++ply) {
      auto moves = generateLegal(ref);
      checkLeafPredicates(ref, moves);
      if (s.status(!moves.empty()).end != GameEnd::Playing || s.drawnByHistory()) break;
      auto m = moves[rng()%moves.size()];
      ref.apply(m);
      stack.push_back(s.make(m));
      check(s,ref);
    }
    while (!stack.empty()) { s.undo(stack.back()); stack.pop_back(); }
    check(s,parse(kStartSfen));
    assert(s.history.size()==1 && s.context == mix(s.key));
  }
  std::atomic<bool> stop{false};
  Search search(stop);
  Limits l;
  l.qdepth=0;
  for (auto sfen : {kStartSfen, "k10p/12/12/12/12/12/12/12/12/12/P11/11K b - 1",
                    "12/12/12/12/6k5/4g7/4G7/6K5/12/12/12/12 b - 1"}) {
    State s(parse(sfen));
    for (int depth : {1,2}) {
      int expected = oracle(s.pos,depth,0,{});
      for (bool pvs : {false,true}) {
        l.depth=depth; l.pvs=pvs;
        for (int threads : {1,3}) {
          l.threads=threads;
          for (bool fast : {false,true}) {
            l.fastQLeaf=fast;
            auto r=search.run(s,l);
            assert(r.score==expected && isLegal(s.pos,r.move));
          }
        }
      }
    }
  }
  // Horizon tactic: the 4d bishop can recapture on 6f. A static leaf
  // overvalues the pawn, while one tactical reply saves the rook.
  State poisoned(parse("k11/12/12/8b3/12/6p5/12/6R5/12/11P/12/11K b - 1"));
  l.threads=1;
  l.depth=1;
  auto greedy=search.run(poisoned,l);
  assert(moveToUsi(greedy.move)=="6h6f");
  l.qdepth=1;
  assert(moveToUsi(search.run(poisoned,l).move)!="6h6f");
  State lion(parse("k11/1p10/12/12/12/5Npp4/12/12/12/11P/12/11K b - 1"));
  auto fork=search.run(lion,l);
  assert(moveToUsi(fork.move)=="7f6f5f");
  // Quiet promotion by a pawn bares a distant king. Another non-winning
  // checking gold move can be answered by capturing the undefended gold.
  State quiet(parse("11k/1P10/12/12/12/12/12/12/12/12/12/11K b - 1"));
  assert(proveWinInThree(quiet,100,[]{return true;})==Proof::Yes);
  auto won=search.run(quiet,l);
  assert(won.score==Win-1 && won.move.promote && !quiet.pos.at(won.move.to));
  int64_t budget=0;
  assert(solve(quiet,Sente,1,budget)==Proof::Unknown);
  budget=100;
  assert(solve(quiet,Sente,0,budget)==Proof::NoWithinDepth);
  budget=100;
  assert(solve(quiet,Sente,1,budget)==Proof::Yes);
  State adjacent(parse("12/12/12/12/6k5/5G6/12/12/12/12/12/K11 b - 1"));
  Move checking;
  assert(parseUsiMove("7f6f",checking) && isLegal(adjacent.pos,checking));
  adjacent.make(checking);
  assert(inCheck(adjacent.pos,Gote));
  Move takes;
  assert(parseUsiMove("6e6f",takes) && isLegal(adjacent.pos,takes));
  adjacent.make(takes);
  assert(evaluateStatus(adjacent.pos).end==GameEnd::Draw);
  // Two royals on adjacent lion steps can both be captured. Either single
  // capture alone leaves the defender with a royal and another live piece.
  State dual(parse("p11/12/12/12/4+e7/5k6/6N5/12/12/12/12/11K b - 1"));
  checkLeafPredicates(dual.pos, generateLegal(dual.pos));
  assert(proveWinInThree(dual,1,[]{return true;})==Proof::Yes);
  auto doubleWin = search.run(dual,l);
  assert(doubleWin.score == Win-1 && doubleWin.move.mid >= 0);
  dual.make(doubleWin.move);
  assert(dual.royals[Gote]==0);

  // Sente's corner king is walled in by its own pawns. The top-rank
  // pawn is dead and both other pawns have a friendly piece ahead.
  Position stuck = parse("KP10/PP10/12/12/12/12/12/12/12/12/11g/11k b - 1");
  for (auto rules : {RuleSet::Lishogi, RuleSet::JCSA}) {
    stuck.rules = rules;
    assert(!hasLegalMove(stuck) && evaluateStatus(stuck).end == GameEnd::Stalemate);
  }
  // Either a horned falcon or a soaring eagle can take the last royal
  // on the intermediate square and return to its origin.
  for (auto [sfen, igui] : {
        std::pair{"p11/12/12/12/5k6/5+H6/12/12/12/12/12/K11 b - 1", "7f7e7f"},
        std::pair{"p11/12/12/12/4k7/5+D6/12/12/12/12/12/K11 b - 1", "7f8e7f"}}) {
    Position pos = parse(sfen);
    Move m;
    assert(parseUsiMove(igui,m) && isLegal(pos,m) && inCheck(pos,Gote));
    checkLeafPredicates(pos, generateLegal(pos));
  }
  // Each initial move reaches the history cap at the static frontier.
  Position lastPly = parse(kStartSfen);
  lastPly.moveNumber = 1000;
  State cappedLeaf(lastPly);
  l.qdepth=0;
  assert(search.run(cappedLeaf,l).score == 0);
  // The corner king now has exactly one exit. Start on its destination
  // and play legal shuffles until that exit would repeat for the fourth time.
  Position corner = parse("KP10/P11/12/12/12/12/12/12/12/12/11g/11k b - 1");
  auto exits = generateLegal(corner);
  assert(exits.size()==1 && moveToUsi(exits.front())=="12a11b");
  corner.apply(exits.front());
  State repeatingLeaf(corner);
  for (int ply=0; ply<11; ++ply) {
    const char* cycle[] = {"1l2l", "11b12a", "2l1l", "12a11b"};
    Move m;
    assert(parseUsiMove(cycle[ply%4],m) && isLegal(repeatingLeaf.pos,m));
    repeatingLeaf.make(m);
    assert(!repeatingLeaf.drawnByHistory());
  }
  for (bool fast : {false,true}) {
    l.fastQLeaf=fast;
    auto r=search.run(repeatingLeaf,l);
    assert(r.score==0 && moveToUsi(r.move)=="12a11b");
  }
  
  State start(parse(kStartSfen));
  assert(perft(start,2)==1296);
  start.pos.moveNumber=1001;
  assert(perft(start,2)==1 && search.run(start,l).move.from<0);
  // A genuine jitto for each side restores board and turn every two plies.
  State passes(parse("k11/2n9/12/12/12/12/12/12/12/12/8N3/11K b - 1"), {}, &net);
  auto initialKey=passes.key;
  for (int i=0;i<6;++i) {
    auto moves=generateLegal(passes.pos);
    auto m=std::find_if(moves.begin(),moves.end(),[&](Move m) {
      return m.from==m.to && passes.pos.empty(m.mid);
    });
    assert(m!=moves.end() && !passes.drawnByHistory());
    passes.make(*m);
  }
  assert(passes.key==initialKey && passes.drawnByHistory() && perft(passes,2)==1);
  assert(State(passes.pos).ttKey()!=passes.ttKey());
  assert(proveWinInThree(passes,2000,[]{return true;})==Proof::NoWithinDepth);
  State fresh(parse(kStartSfen));
  stop=true;
  auto interrupted=search.run(fresh,l);
  assert(interrupted.depth==0 && isLegal(fresh.pos,interrupted.move));
  stop=false;
  l.threads=1;
  l.depth=1;
  auto completed=search.run(fresh,l);
  l.depth=5; l.nodes=completed.nodes+1;
  auto partial=search.run(fresh,l);
  assert(partial.depth==1 && moveToUsi(partial.move)==moveToUsi(completed.move));
  for (int threads : {2,4}) {
    l.threads=threads;
    l.nodes=147;
    auto capped=search.run(fresh,l);
    assert(capped.nodes==l.nodes && isLegal(fresh.pos,capped.move));
    check(fresh,parse(kStartSfen));
  }
  std::cout << edges << " fixture moves round-tripped; trajectory, perft, oracle and search checks passed\n";
}
