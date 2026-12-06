#!/usr/bin/env python3
"""Generate standalone NNUE training data from ChuStockfish self-play.

Runs `./chustockfish-datagen selfplay` in parallel across CPU workers to play
lishogi-rules self-play games, resolves sampled positions to their QDepth=6
quiescence leaves, blends search scores with final game outcomes, deduplicates
with a strict game-disjoint train/dev split, and writes `dataset.npz` (plus an
optional `sibling_qleaf.npz` for sibling-ranking polish) directly consumable by
`train/train_nnue.py`.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_nnue as T


def board_key(sfen):
    return ' '.join(sfen.split()[:3])


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _run_worker(job):
    (binary, net, games, seed0, nodes, qdepth, random_plies, sample_mod, sibling_mod) = job
    cmd = [
        str(binary), 'selfplay', str(net), str(games), str(seed0),
        str(nodes), str(qdepth), str(random_plies), str(sample_mod), str(sibling_mod),
    ]
    out = subprocess.check_output(cmd, text=True)
    leaves, siblings = [], []
    for line in out.splitlines():
        parts = line.split('\t')
        if not parts:
            continue
        if parts[0] == 'L':
            # L \t game_id \t ply \t search_cp_leaf \t z_leaf \t pv_len \t leaf_mat \t leaf_sfen
            leaves.append((
                int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4]),
                int(parts[5]), int(parts[6]), parts[7],
            ))
        elif parts[0] == 'S' and len(parts) == 6:
            # S \t game_id \t root_sfen \t sign0,cp0,leaf0 \t sign1,cp1,leaf1 \t sign2,cp2,leaf2
            gid = int(parts[1])
            children = []
            for tok in parts[3:6]:
                s_str, cp_str, lsfen = tok.split(',', 2)
                children.append((int(s_str), int(cp_str), lsfen))
            siblings.append((gid, parts[2], children))
    return leaves, siblings


def _encode_siblings(sib_rows, temp):
    stm_f, stm_off, stm_b = [], [0], []
    nstm_f, nstm_off, nstm_b = [], [0], []
    signs, y_mover, active, root_weight = [], [], [], []
    for _gid, _rsfen, children in sib_rows:
        s_row, y_row, a_row = [], [], []
        for sgn, cp_mov, lsfen in children:
            fs, fn, bs, bn = T.encode_sfen_dual(lsfen)
            stm_f.extend(fs); stm_off.append(len(stm_f)); stm_b.append(bs)
            nstm_f.extend(fn); nstm_off.append(len(nstm_f)); nstm_b.append(bn)
            s_row.append(sgn)
            y_row.append(float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, cp_mov / temp))))))
            a_row.append(True)
        signs.append(s_row)
        y_mover.append(y_row)
        active.append(a_row)
        root_weight.append(1.0)
    return dict(
        stm_f=np.asarray(stm_f, dtype=np.int32),
        stm_off=np.asarray(stm_off, dtype=np.int64),
        stm_b=np.asarray(stm_b, dtype=np.uint8),
        nstm_f=np.asarray(nstm_f, dtype=np.int32),
        nstm_off=np.asarray(nstm_off, dtype=np.int64),
        nstm_b=np.asarray(nstm_b, dtype=np.uint8),
        signs=np.asarray(signs, dtype=np.int8),
        y_mover=np.asarray(y_mover, dtype=np.float32),
        active=np.asarray(active, dtype=np.bool_),
        root_weight=np.asarray(root_weight, dtype=np.float32),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datagen', type=Path, default=Path('./chustockfish-datagen'))
    p.add_argument('--net', default='handcrafted', help='starting .nnue file or "handcrafted"')
    p.add_argument('--out', type=Path, required=True, help='output dataset.npz path')
    p.add_argument('--sibling-out', type=Path, default=None, help='optional sibling_qleaf.npz output path')
    p.add_argument('--games', type=int, default=400, help='total self-play games to generate')
    p.add_argument('--seed', type=int, default=100000, help='starting game seed')
    p.add_argument('--nodes', type=int, default=8000, help='alpha-beta nodes per move during self-play')
    p.add_argument('--qdepth', type=int, default=6, help='quiescence leaf extraction depth')
    p.add_argument('--random-plies', type=int, default=10, help='random legal opening plies per game')
    p.add_argument('--sample-mod', type=int, default=3, help='sample one leaf every K plies')
    p.add_argument('--sibling-mod', type=int, default=0, help='extract 3-sibling root every K plies (0 = off)')
    p.add_argument('--wdl-weight', type=float, default=0.35, help='blend weight on game outcome vs sigmoid(cp/T)')
    p.add_argument('--temp', type=float, default=1250.0, help='centipawn sigmoid temperature')
    p.add_argument('--dev-frac', type=float, default=0.05, help='fraction of games reserved for dev split')
    p.add_argument('--workers', type=int, default=max(1, min(16, os.cpu_count() or 1)))
    args = p.parse_args()

    sib_mod = args.sibling_mod if args.sibling_mod > 0 else (15 if args.sibling_out else 0)
    t0 = time.monotonic()

    n_workers = min(args.workers, args.games)
    base, rem = divmod(args.games, n_workers)
    jobs = []
    cur_seed = args.seed
    datagen_bin = args.datagen.resolve()
    for w in range(n_workers):
        g = base + (1 if w < rem else 0)
        jobs.append((datagen_bin, args.net, g, cur_seed, args.nodes, args.qdepth,
                     args.random_plies, args.sample_mod, sib_mod))
        cur_seed += g

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_run_worker, jobs))

    raw_leaves = [row for leaves, _ in results for row in leaves]
    raw_sibs = [row for _, sibs in results for row in sibs]

    # Game-disjoint train/dev split (dev keys never leak into train).
    all_games = sorted({row[0] for row in raw_leaves})
    n_dev_games = max(1, int(round(len(all_games) * args.dev_frac))) if len(all_games) >= 2 else 0
    dev_games = set(all_games[:n_dev_games])

    dev_keep, train_keep = [], []
    seen_dev, blocked = set(), set()
    for row in raw_leaves:
        gid, _ply, cp_leaf, z_leaf, pv_len, leaf_mat, lsfen = row
        bk = board_key(lsfen)
        if gid in dev_games:
            if bk in seen_dev:
                continue
            seen_dev.add(bk)
            blocked.add(bk)
            dev_keep.append(row)
        else:
            if bk in blocked:
                continue
            blocked.add(bk)
            train_keep.append(row)

    combined = [(True, *r) for r in dev_keep] + [(False, *r) for r in train_keep]
    if not combined:
        raise RuntimeError('No clean leaves extracted; increase --games or check --datagen')

    is_dev = np.array([x[0] for x in combined], dtype=np.bool_)
    seeds = np.array([x[1] for x in combined], dtype=np.int32)
    cp_arr = np.array([x[3] for x in combined], dtype=np.float32)
    z_arr = np.array([x[4] for x in combined], dtype=np.float32)
    pv_len = np.array([x[5] for x in combined], dtype=np.int16)
    mat_stm = np.array([x[6] for x in combined], dtype=np.int32)
    sfens = np.array([x[7] for x in combined], dtype=object)

    search_p = sigmoid(cp_arr / args.temp).astype(np.float32)
    points_stm = ((1.0 - args.wdl_weight) * search_p + args.wdl_weight * z_arr).astype(np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        sfens=sfens, points_stm=points_stm, is_dev=is_dev,
        seeds=seeds, pv_len=pv_len, mat_stm=mat_stm,
        search_cp=cp_arr, game_z=z_arr,
    )

    sib_count = 0
    if args.sibling_out and raw_sibs:
        train_sibs = [r for r in raw_sibs if r[0] not in dev_games]
        if train_sibs:
            args.sibling_out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.sibling_out, **_encode_siblings(train_sibs, args.temp))
            sib_count = len(train_sibs)

    dt = time.monotonic() - t0
    meta = dict(
        games=args.games, net=str(args.net), nodes=args.nodes, qdepth=args.qdepth,
        wdl_weight=args.wdl_weight, temp=args.temp,
        n_train=int((~is_dev).sum()), n_dev=int(is_dev.sum()),
        n_sibling_roots=sib_count, elapsed_s=round(dt, 2),
    )
    print('SELFPLAY DATASET:', json.dumps(meta, indent=2), flush=True)


if __name__ == '__main__':
    main()
