# ChuStockfish

A standalone C++17 alpha-beta + NNUE engine and training suite for **Chu Shogi** (12×12 board, Lishogi rules).

## Architecture (`v0.3.0`)

- **NNUE (`CHUNN009` / `CHUNN010`, `w1024`)**:
  - `CHUNN009`: Two-perspective (`2 × 512`) `int16` feature transformer with `SCReLU`, `16` spatial (`4 × 4`) primary-royal King-zone buckets, **8 phase-bucketed output MLP layer stacks** with AVX-512 VNNI (`_mm512_dpbusd_epi32`), anti-Goodhart anchored PSQT, and exact `0-cp` Python/C++ integer parity.
  - `CHUNN010`: Adds **18 horizontally-mirrored `2 × 2` King-zone buckets (`HalfKAv2_hm`)** with translation-invariant `(role, dx_2x2, dy_2x2)` King-relative training factorization (folded at export, zero runtime cost), optional **64 symmetric tactical/positional auxiliary features** (`32 stm + 32 nstm`: king safety, enemy-king attack pressure, slider mobility, hanging majors; `1024 + 64 = 1088` AVX-512 VNNI aligned), and anti-Goodhart MLP regularization / over-optimism suppression.
- **Search v2.1** (**+137 Elo** over Search v2.0):
  - O(1) 40 KB `AttackTable` ray/jump lookup, zero-heap-allocation move/candidate pools, dedicated `generateTacticalInto()` for quiescence search with pre-movegen stand-pat and exact royal-check frontier exits (**+48.5% NPS**, **+1.0 ply** median depth).
  - Multi-capture iterative **Chu Shogi SEE**, **Capture History**, **Internal Iterative Reductions (IIR)**, **Improving-aware & Bad-Capture LMR**, **NMP mate-threat awareness**, conservative **Singular Extensions**, and **18 SPSA-tunable search USI options**.
  - Lock-free 4-way bucketed shared TT, **Lazy SMP**, **PVS**, **Aspiration Windows**, **Killers + Countermove + Butterfly History**, Chu-Shogi-guarded **NMP**, **RFP / Futility / LMP**, 3-ply `RootGuardNodes` proof, and adaptive Fischer time management (plus optional `MoveTimeMs` fixed time/move).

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

## Pretrained Network (`v0.3.0`)

Download `chustockfish-v3-w1024.nnue` (~201 MB, `CHUNN010`, trained on 926k `iter_0999`-labeled DAgger leaves + 40k 3-sibling roots) from the [v0.3.0 GitHub Release](https://github.com/jh85/chustockfish/releases/tag/v0.3.0) into `models/`:

```bash
mkdir -p models
gh release download v0.3.0 -R jh85/chustockfish -p chustockfish-v3-w1024.nnue -D models/
```

### Verified Equal-Time Progression (`200–250 ms/move`, Lishogi rules, 0 forfeits)

| Matchup | Games | W–D–L | Score (95% CI) | Elo |
|---|---:|---:|---:|---:|
| **Search v2 vs. Search v1 (`v0.1.0`)** (same `v0.1.0` NNUE) | 72 | 64–2–6 | **90.28%** `[84.03%, 95.83%]` | **+387** |
| **NNUE v2 (`CHUNN009`) vs. NNUE v1** (both on Search v2, 10-ply) | 72 | 54–5–13 | **78.47%** `[68.06%, 87.50%]` | **+225** |
| **NNUE v2 (`CHUNN009`) vs. NNUE v1** (both on Search v2, 2-ply) | 36 | 27–3–6 | **79.17%** `[66.67%, 90.28%]` | **+232** |
| **Full `v0.2.0` vs. `v0.1.0`** | 72 | 70–2–0 | **98.61%** `[96.53%, 100.00%]` | **+741** |
| **Search v2.1 vs. Search v2.0** (same `v0.2.0` NNUE, `200 ms/move`) | 72 | 45–9–18 | **68.75%** `[59.72%, 77.78%]` | **+137** |
| **NNUE v3 (`CHUNN010` `aux0`) vs. `aux32`** (`200 ms/move`, same `iter_0999` 926k pool) | 48 | 27–4–17 | **60.42%** `[50.00%, 70.83%]` | **+73** |
| **NNUE v3 post-rank (40k siblings) vs. pre-rank** (`200 ms/move`) | 48 | 28–6–14 | **64.58%** `[55.21%, 73.96%]` | **+104** |
| **NNUE v3 (`CHUNN010`) vs. NNUE v2 (`CHUNN009`)** (both Search v2.1, `200 ms/move`) | 72 | 45–6–21 | **66.67%** `[56.94%, 76.39%]` | **+120** |
| **Full `v0.3.0` vs. `v0.2.0`** (`200 ms/move`) | 72 | 61–0–11 | **84.72%** `[76.39%, 93.06%]` | **+298** |

## Playing

### USI-Chu CLI
```bash
./chustockfish <<'EOF'
usi
setoption name EvalFile value models/chustockfish-v3-w1024.nnue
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
  ./tools/play_server.sh panda97:4081 models/chustockfish-v3-w1024.nnue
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

### Option C: 2-Stage Iterative DAgger Harvest + Teacher Labeling (`CHUNN010`)
```bash
# Stage 1 (no checkpoint needed): pre-harvest 1M+ unlabeled Q-leaves, adversarial PV-leaves & siblings
.venv/bin/python train/harvest_dagger.py \
  --net models/chustockfish-v2-w1024.nnue \
  --server http://panda97.local:8080 --player nnue_w1024 \
  --out data/unlabeled_dagger_v3.npz \
  --sibling-out data/unlabeled_siblings_v3.npz \
  --workers 12

# Stage 2 (once your best ChuNet .pt checkpoint arrives): label & encode for CHUNN010
.venv/bin/python train/label_v3.py \
  --checkpoint /path/to/best_iter.pt \
  --unlabeled data/unlabeled_dagger_v3.npz \
  --unlabeled-siblings data/unlabeled_siblings_v3.npz \
  --out-dataset data/dataset_v3.npz \
  --out-siblings data/siblings_v3_kb18_a32.npz \
  --king-buckets 18 --aux-per-persp 32 --workers 12
```

### Train & Export `CHUNN010` NNUE (with 0-cp C++ Parity Check)
```bash
.venv/bin/python train/train_nnue.py \
  --dataset data/dataset_v3.npz \
  --out models/chustockfish-v3-w1024.nnue \
  --half-width 512 --king-buckets 18 --aux-per-persp 32 --layer-stacks 8 --l1 32 --l2 32 \
  --mlp-cap 750 --over-optimism-weight 0.35 --epochs 20 \
  --sibling-npz data/siblings_v3_kb18_a32.npz --rank-epochs 3 --rank-weight 0.04 \
  --engine ./chustockfish
```

### SPSA Search Parameter Tuning
```bash
.venv/bin/python train/spsa_tune.py \
  --engine ./chustockfish --net models/chustockfish-v3-w1024.nnue \
  --iters 80 --pairs-per-iter 6 --eval-every 20 --eval-pairs 24 \
  --movetime 120 --workers 12 --out spsa_v3.json
```

### Match Evaluation
```bash
.venv/bin/python tools/match.py \
  --a ./chustockfish --net-a models/my_v2_w1024.nnue --opt-a Hash=64 --opt-a QDepth=6 --opt-a PVS=true \
  --b ./chustockfish --net-b models/chustockfish-v2-w1024.nnue --opt-b Hash=64 --opt-b QDepth=6 --opt-b PVS=true \
  --pairs 36 --movetime 250 --workers 8 --pin
```
