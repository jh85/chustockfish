# ChuStockfish

A standalone C++17 alpha-beta + NNUE engine and training suite for **Chu Shogi** (12×12 board, Lishogi rules).

## Architecture (`v0.2.0`)

- **NNUE (`CHUNN009`, `w1024`)**: Two-perspective (`2 × 512`) `int16` feature transformer with `SCReLU` activation, `16` spatial (`4 × 4`) primary-royal King-zone buckets (`16 × 11,376` base piece-square + lion-immunity features), **8 phase-bucketed output MLP layer stacks** (`1024 → 16 → 32 → 1` per stack, indexed by live piece count) with AVX-512 VNNI (`_mm512_dpbusd_epi32`) acceleration, **anti-Goodhart anchored PSQT** (role-only learned piece values + tightly bounded square residual), and exact `0-cp` Python/C++ integer parity.
- **Search v2**: Lock-free 4-way bucketed shared transposition table (`Hash` USI option, `depth >=` cutoffs, persistent across moves), **Lazy SMP** multi-threading, **PVS**, **Aspiration Windows**, **Killers + Countermove + Butterfly History** quiet ordering, **Late Move Reductions (LMR)**, Chu-Shogi-safe **Null-Move Pruning (NMP)** (guarded against check, bare-king zugzwang, and lion-capture immunity), **RFP / Futility / LMP**, **SEE + Delta Pruning** in `QDepth=6` quiescence search, lazy no-store-leaf ply-stack accumulator, 3-ply `RootGuardNodes` proof, and adaptive Fischer time management (plus optional `MoveTimeMs` fixed time/move).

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

## Pretrained Network (`v0.2.0`)

Download `chustockfish-v2-w1024.nnue` (~179 MB) from the [v0.2.0 GitHub Release](https://github.com/jh85/chustockfish/releases/tag/v0.2.0) into `models/`:

```bash
mkdir -p models
gh release download v0.2.0 -R jh85/chustockfish -p chustockfish-v2-w1024.nnue -D models/
```

### Verified Equal-Time Progression (`250 ms/move`, Lishogi rules, 0 forfeits)

| Matchup | Games | W–D–L | Score (95% CI) | Elo |
|---|---:|---:|---:|---:|
| **Search v2 vs. Search v1 (`v0.1.0`)** (same `v0.1.0` NNUE) | 72 | 64–2–6 | **90.28%** `[84.03%, 95.83%]` | **+387** |
| **NNUE v2 (`CHUNN009`) vs. NNUE v1** (both on Search v2, 10-ply) | 72 | 54–5–13 | **78.47%** `[68.06%, 87.50%]` | **+225** |
| **NNUE v2 (`CHUNN009`) vs. NNUE v1** (both on Search v2, 2-ply) | 36 | 27–3–6 | **79.17%** `[66.67%, 90.28%]` | **+232** |
| **Full `v0.2.0` vs. `v0.1.0`** | 72 | 70–2–0 | **98.61%** `[96.53%, 100.00%]` | **+741** |

## Playing

### USI-Chu CLI
```bash
./chustockfish <<'EOF'
usi
setoption name EvalFile value models/chustockfish-v2-w1024.nnue
setoption name Hash value 256
setoption name QDepth value 6
setoption name PVS value true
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
BOT_NAME=chustockfish MOVETIME_MS=10000 THREADS=8 HASH=256 \
  ./tools/play_server.sh panda97:4081 models/chustockfish-v2-w1024.nnue
```

*(Set `MOVETIME_MS=0` if you prefer adaptive Fischer clock management over fixed 10 s/move.)*

## Training Your Own Network

Install Python dependencies:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Option A: Self-Play Data Generation (Standalone)
```bash
.venv/bin/python train/datagen_selfplay.py \
  --net models/chustockfish-v2-w1024.nnue \
  --games 1000 --nodes 6000 --qdepth 6 --sample-mod 2 \
  --sibling-out data/selfplay_siblings.npz \
  --out data/selfplay_dataset.npz \
  --workers 12
```

### Option B: Optional AlphaZero Teacher Distillation
```bash
.venv/bin/python train/distill_az.py \
  --checkpoint /path/to/iter_0942.pt \
  --sfen-glob '/path/to/shards/*.tsv' \
  --out data/az_dataset.npz \
  --workers 12
```

### Train & Export `CHUNN009` NNUE (with 0-cp C++ Parity Check)
```bash
.venv/bin/python train/train_nnue.py \
  --dataset data/selfplay_dataset.npz \
  --out models/my_v2_w1024.nnue \
  --half-width 512 --king-buckets 16 --layer-stacks 8 --l1 16 --l2 32 --epochs 20 \
  --sibling-npz data/selfplay_siblings.npz --rank-epochs 3 --rank-weight 0.04 \
  --engine ./chustockfish
```

### Match Evaluation
```bash
.venv/bin/python tools/match.py \
  --a ./chustockfish --net-a models/my_v2_w1024.nnue --opt-a Hash=64 --opt-a QDepth=6 --opt-a PVS=true \
  --b ./chustockfish --net-b models/chustockfish-v2-w1024.nnue --opt-b Hash=64 --opt-b QDepth=6 --opt-b PVS=true \
  --pairs 36 --movetime 250 --workers 8 --pin
```
