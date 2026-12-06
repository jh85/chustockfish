#!/usr/bin/env python3
"""Parallel paired color-reversed USI-Chu match runner under lishogi rules.

Validates every move and adjudicates game end (royals lost, bare king,
stalemate, insufficient material, fourfold repetition, 1000-ply draw cap)
using chustockfish-gen. Reports W-D-L, paired 95% bootstrap CI, Elo delta,
NPS, and median search depth.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from usi import PLY_CAP, Referee, USI, random_opening


def play_one(job):
    (cpu, ref_bin, bin_a, net_a, opts_a, bin_b, net_b, opts_b, pair, side_a, open_seed,
     open_plies, nodes, movetime, grace, qdepth, advance, guard, threads) = job
    if cpu is not None and hasattr(os, 'sched_setaffinity'):
        try:
            os.sched_setaffinity(0, [cpu])
        except OSError:
            pass
    with ExitStack() as stack:
        ref = stack.enter_context(closing(Referee(ref_bin)))
        ref.cmd('rules lishogi', 'ok')
        moves, seen = random_opening(ref, open_plies, open_seed)
        players = []
        for binary, net, extra_opts in ((bin_a, net_a, opts_a), (bin_b, net_b, opts_b)):
            p = USI(binary)
            stack.callback(p.close)
            p.send('usi')
            p.read('usiok', time.monotonic() + 10)
            opts = dict(
                EvalFile=net, QDepth=qdepth, Advance=advance,
                FastQLeaf='false', RootGuardNodes=guard, Threads=threads,
            )
            for kv in extra_opts:
                k, v = kv.split('=', 1)
                opts[k] = v
            for k, v in opts.items():
                p.send(f'setoption name {k} value {v}')
            p.ready()
            p.send('usinewgame')
            players.append(p)

        node_stats, time_stats, depth_stats = [[], []], [[], []], [[], []]
        while True:
            stm = len(moves) % 2
            idx = int(stm != side_a)
            p = players[idx]
            p.send('position startpos' + (' moves ' + ' '.join(moves) if moves else ''))
            p.ready()
            t0 = time.monotonic()
            if movetime > 0:
                p.send(f'go movetime {movetime}')
                deadline = t0 + (movetime + grace) / 1000.0
            else:
                p.send(f'go nodes {nodes}')
                deadline = t0 + 120.0
            try:
                ans, diag = p.read('bestmove', deadline)
            except TimeoutError:
                reason, winner = 'time', 1 - stm
                break
            time_stats[idx].append((time.monotonic() - t0) * 1000.0)
            if 'nodes' in diag:
                node_stats[idx].append(diag['nodes'])
            if 'depth' in diag:
                depth_stats[idx].append(diag['depth'])
            mv = ans.split()[1]
            if mv == 'resign':
                winner, reason = 1 - stm, 'resign'
                break
            ref.cmd('move ' + mv, 'ok')
            moves.append(mv)
            status = ref.cmd('status', 'status').split()
            key = ' '.join(ref.cmd('sfen', 'sfen').split()[:3])
            seen[key] += 1
            if status[0] != 'playing':
                reason = status[0]
                winner = {'sente': 0, 'gote': 1}.get(status[-1])
                break
            if seen[key] >= 4 or len(moves) >= PLY_CAP:
                winner, reason = None, 'repetition' if seen[key] >= 4 else 'moveLimit'
                break

    score = 0.5 if winner is None else float(winner == side_a)
    return dict(
        pair=pair, side_a=side_a, open_seed=open_seed, score=score, reason=reason,
        plies=len(moves),
        a_sum_nodes=int(sum(node_stats[0])), b_sum_nodes=int(sum(node_stats[1])),
        a_sum_ms=float(sum(time_stats[0])), b_sum_ms=float(sum(time_stats[1])),
        a_med_depth=float(np.median(depth_stats[0])) if depth_stats[0] else 0.0,
        b_med_depth=float(np.median(depth_stats[1])) if depth_stats[1] else 0.0,
    )


def elo_from_score(s):
    s = min(max(s, 1e-4), 1.0 - 1e-4)
    return -400.0 * math.log10(1.0 / s - 1.0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--a', default='./chustockfish', help='engine A binary')
    p.add_argument('--net-a', default='handcrafted', help='EvalFile for engine A')
    p.add_argument('--opt-a', action='append', default=[], help='extra USI option K=V for A (repeatable)')
    p.add_argument('--b', default='./chustockfish', help='engine B binary')
    p.add_argument('--net-b', default='handcrafted', help='EvalFile for engine B')
    p.add_argument('--opt-b', action='append', default=[], help='extra USI option K=V for B (repeatable)')
    p.add_argument('--referee', default='./chustockfish-gen', help='referee binary')
    p.add_argument('--pairs', type=int, default=36, help='opening pairs (2 games/pair)')
    p.add_argument('--seed', type=int, default=2027000, help='base opening seed')
    p.add_argument('--opening-plies', type=int, default=10)
    p.add_argument('--movetime', type=int, default=250, help='ms/move (0 to use --nodes)')
    p.add_argument('--grace', type=int, default=50, help='extra deadline grace in ms')
    p.add_argument('--nodes', type=int, default=50000, help='nodes/move when --movetime 0')
    p.add_argument('--qdepth', type=int, default=6)
    p.add_argument('--advance', type=int, default=2)
    p.add_argument('--root-guard-nodes', type=int, default=2000)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--workers', type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    p.add_argument('--pin', action='store_true', help='pin each worker to its own logical CPU')
    p.add_argument('--out', type=Path, help='optional JSON output file')
    args = p.parse_args()

    t0 = time.monotonic()
    jobs = []
    idx = 0
    for pid in range(args.pairs):
        for side_a in (0, 1):
            cpu = (idx % args.workers) if args.pin else None
            jobs.append((
                cpu, args.referee, args.a, args.net_a, args.opt_a, args.b, args.net_b, args.opt_b,
                pid, side_a, args.seed + pid, args.opening_plies,
                args.nodes, args.movetime, args.grace, args.qdepth,
                args.advance, args.root_guard_nodes, args.threads,
            ))
            idx += 1

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        games = list(pool.map(play_one, jobs))

    by_pair = {}
    for g in games:
        by_pair.setdefault(g['pair'], []).append(g['score'])
    pair_means = np.array([np.mean(by_pair[k]) for k in sorted(by_pair)])
    rng = np.random.default_rng(args.seed + 99991)
    boot = pair_means[rng.integers(len(pair_means), size=(20000, len(pair_means)))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975]).tolist()

    w = sum(g['score'] == 1.0 for g in games)
    d = sum(g['score'] == 0.5 for g in games)
    l = sum(g['score'] == 0.0 for g in games)
    sc = (w + 0.5 * d) / len(games)
    a_nps = sum(g['a_sum_nodes'] for g in games) / max(1e-6, sum(g['a_sum_ms'] for g in games) / 1000.0)
    b_nps = sum(g['b_sum_nodes'] for g in games) / max(1e-6, sum(g['b_sum_ms'] for g in games) / 1000.0)
    a_d = float(np.median([g['a_med_depth'] for g in games]))
    b_d = float(np.median([g['b_med_depth'] for g in games]))
    reasons = dict(Counter(g['reason'] for g in games))
    dt = time.monotonic() - t0
    print(
        f'A vs B ({len(games)}g): {w}-{d}-{l} = {100*sc:.2f}% '
        f'[{100*lo:.2f}%, {100*hi:.2f}%] ({elo_from_score(sc):+.0f} Elo) | '
        f'nps A={a_nps/1e3:.1f}k B={b_nps/1e3:.1f}k | medD A={a_d:.1f} B={b_d:.1f} | '
        f'{dt:.1f}s | {reasons}'
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(
            wins=w, draws=d, losses=l, score=sc, ci95=[lo, hi], elo=elo_from_score(sc),
            a_nps=a_nps, b_nps=b_nps, a_med_depth=a_d, b_med_depth=b_d,
            reasons=reasons, elapsed_s=dt, games=games,
        ), indent=2))


if __name__ == '__main__':
    main()
