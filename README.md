# ChuStockfish

A standalone C++17 alpha-beta + NNUE engine and training suite for **Chu Shogi** (12×12 board, Lishogi rules).

## Architecture

- **NNUE (`CHUNN008`, `w1024`)**: Two-perspective (`2 × 512`) `int16` feature transformer with `SCReLU` activation, `16` spatial (`4 × 4`) primary-royal King-zone buckets (`16 × 11,376` base piece-square + lion-immunity features), learned `int32` PSQT bypass, and an `int8`-quantized `1024 → 16 → 16 → 1` MLP with AVX-512 VNNI (`_mm512_dpbusd_epi32`) acceleration and exact `0-cp` Python/C++ integer parity.
- **Fast incremental search**: Lazy no-store-leaf ply-stack accumulator (only materialized on evaluated nodes; leaves compute dot products directly from parent + move delta without copying), solver detach during mate/root-guard proofs, iterative deepening alpha-beta with quiescence search, 3-ply defensive `RootGuardNodes` proof, and multi-threaded `splitRoot` search.
- **Training**: Factorized role + square + `(king_bucket × role × piece_zone)` feature transformer folded cleanly into `CHUNN008` at export, safe PSQT/MLP calibration bounds (`T = 1250 cp`, `±150 cp` PSQT anchor, `±1000 cp` MLP cap), plus an optional joint global-BCE + sibling-ranking polish pass.

## Build & Test

Requires a C++17 compiler (`g++` or `clang++`). Python 3 + `numpy` + `torch` are only needed for training and export parity checks.

```bash
make -j
make test
```

This builds:
- `./chustockfish` — USI-Chu engine (`WideWidth=1024`, `-O3 -march=native`)
- `./chustockfish-gen` — Chu Shogi legal-move generator & referee CLI
- `./chustockfish-datagen` — self-play data generator & `QDepth` quiescence-leaf extractor
- `./chustockfish-lab` — search & NNUE micro-benchmarks (`bench`, `evalbench`, `solve`, `guard3`)

## Pretrained Network (`v0.1.0`)

Download `safe-b16-rank04-w1024.nnue` (~179 MB) from the [v0.1.0 GitHub Release](https://github.com/jh85/chustockfish/releases/tag/v0.1.0) into `models/`:

```bash
mkdir -p models
gh release download v0.1.0 -R jh85/chustockfish -p safe-b16-rank04-w1024.nnue -D models/
```

### Verified Equal-Time Strength (`250 ms/move`, 144 games each, Lishogi rules, 0 forfeits)

| Opponent (all on fast engine) | W–D–L | Score (95% CI) | Elo |
|---|---:|---:|---:|
| Matched `CHUNN008` `w16` (`safe-b16-w16`, pre-rank) | 117–10–17 | **84.72%** `[79.17%, 89.93%]` | **+298** |
| Fixed `CHUNN005` `w16` (`fixed1x-qleaf-w16`, pre-rank) | 85–13–46 | **63.54%** `[56.60%, 70.49%]` | **+97** |
| Archived `promoted642-w16` (post sibling-rank pass) | 87–9–48 | **63.54%** `[55.90%, 71.18%]` | **+97** |

## Playing

### USI-Chu CLI
```bash
./chustockfish <<'EOF'
usi
setoption name EvalFile value models/safe-b16-rank04-w1024.nnue
setoption name QDepth value 2
setoption name Advance value 2
setoption name RootGuardNodes value 2000
setoption name Threads value 8
setoption name MoveTimeMs value 10000
isready
position startpos
go movetime 1000
EOF
```

### On a `chu-server` (via `chu-bridge`)
```bash
BOT_NAME=chustockfish MOVETIME_MS=10000 THREADS=8 \
  ./tools/play_server.sh panda97:4081 models/safe-b16-rank04-w1024.nnue
```

## Training Your Own Network

Install Python dependencies:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Option A: Self-Play Data Generation (Standalone)

Generate `QDepth=6` quiet leaves + blended `(search score, game outcome)` targets directly from ChuStockfish self-play (starting from `handcrafted` or an existing `.nnue` network):

```bash
.venv/bin/python train/datagen_selfplay.py \
  --net models/safe-b16-rank04-w1024.nnue \
  --games 1000 --nodes 8000 --qdepth 6 --sample-mod 3 \
  --sibling-out data/selfplay_siblings.npz \
  --out data/selfplay_dataset.npz \
  --workers 16
```

### Option B: Optional AlphaZero Teacher Distillation

If you have SFEN game shards and a `ChuNet` AlphaZero `.pt` checkpoint, extract `QDepth=6` leaves and label them in parallel using the `bf16` value head:

```bash
.venv/bin/python train/distill_az.py \
  --checkpoint /path/to/iter_0842.pt \
  --sfen-glob '/path/to/shards/*.tsv' \
  --out data/az_dataset.npz \
  --workers 16
```

### Train & Export `CHUNN008` NNUE (with 0-cp C++ Parity Check)

```bash
.venv/bin/python train/train_nnue.py \
  --dataset data/selfplay_dataset.npz \
  --out models/my_w1024.nnue \
  --half-width 512 --king-buckets 16 --epochs 20 \
  --sibling-npz data/selfplay_siblings.npz --rank-epochs 3 --rank-weight 0.04 \
  --engine ./chustockfish
```

### Match Evaluation

Evaluate two networks in parallel color-reversed paired games under exact Lishogi rules (`chustockfish-gen` referee):

```bash
.venv/bin/python tools/match.py \
  --a ./chustockfish --net-a models/my_w1024.nnue \
  --b ./chustockfish --net-b models/safe-b16-rank04-w1024.nnue \
  --pairs 36 --movetime 250 --workers 8 --pin
```
