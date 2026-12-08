#!/usr/bin/env python3
"""Stockfish-style SPSA search parameter tuner for ChuStockfish.

Tunes SearchParams USI options via simultaneous perturbation stochastic
approximation (Spall 1998 / Fishtest schedule) using parallel color-reversed
paired matches under lishogi rules.

Example:
  python3 train/spsa_tune.py \\
    --engine ./chustockfish --net models/chustockfish-v2-w1024.nnue \\
    --iters 80 --pairs-per-iter 6 --movetime 120 --workers 12 \\
    --out spsa_run.json
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from match import elo_from_score, play_one


# (option_name, default, min, max, c_init)
DEFAULT_PARAMS = [
    ('RfpMargin',    85,   30,   200,  14.0),
    ('RfpImpMargin', 15,    0,    60,   6.0),
    ('RfpMaxDepth',   6,    2,     9,   1.0),
    ('NmpBase',       3,    2,     5,   0.6),
    ('NmpDepthDiv',   4,    2,    10,   1.0),
    ('NmpEvalDiv',  250,   80,   600,  45.0),
    ('LmrBase',      75,    0,   200,  18.0),
    ('LmrDiv',      225,  120,   400,  30.0),
    ('FutilityMul', 120,   40,   300,  22.0),
    ('FutilityBase',100,    0,   300,  25.0),
    ('LmpBase',       6,    2,    20,   2.0),
    ('LmpMul',        4,    1,    12,   1.0),
    ('QDeltaMargin',220,   60,   600,  40.0),
    ('QSeeMargin',    0, -180,   100,  30.0),
    ('AspDelta',     40,   15,   150,  12.0),
    ('IirMinDepth',   4,    2,    12,   1.0),
    ('SeMinDepth',    8,    4,    20,   1.5),
    ('HistLmrDiv', 4000, 1000, 12000, 800.0),
]


def to_usi_opts(specs, vec, base_opts):
    opts = list(base_opts)
    for (name, _d, lo, hi, _c), val in zip(specs, vec):
        iv = int(round(max(lo, min(hi, float(val)))))
        opts.append(f'{name}={iv}')
    return opts


def run_paired_match(pool, engine, net, ref_bin, opts_a, opts_b, pairs, seed0,
                     opening_plies, movetime, grace, qdepth, advance, guard, threads):
    jobs = []
    for pid in range(pairs):
        for side_a in (0, 1):
            jobs.append((
                None, str(ref_bin), str(engine), str(net), opts_a,
                str(engine), str(net), opts_b,
                pid, side_a, seed0 + pid, opening_plies,
                0, movetime, grace, qdepth, advance, guard, threads,
            ))
    games = list(pool.map(play_one, jobs))
    w = sum(g['score'] == 1.0 for g in games)
    d = sum(g['score'] == 0.5 for g in games)
    l = sum(g['score'] == 0.0 for g in games)
    return w, d, l, games


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, default=Path('./chustockfish'))
    p.add_argument('--referee', type=Path, default=Path('./chustockfish-gen'))
    p.add_argument('--net', default='handcrafted', help='EvalFile path or "handcrafted"')
    p.add_argument('--opt', action='append', default=[], help='fixed base USI option K=V')
    p.add_argument('--params', nargs='*', default=None, help='optional subset of parameter names to tune')
    p.add_argument('--iters', type=int, default=80, help='number of SPSA iterations')
    p.add_argument('--pairs-per-iter', type=int, default=6, help='opening pairs (2 games/pair) per SPSA step')
    p.add_argument('--eval-every', type=int, default=20, help='validate tuned vs default every K iters (0=off)')
    p.add_argument('--eval-pairs', type=int, default=24, help='opening pairs for validation match')
    p.add_argument('--movetime', type=int, default=120, help='ms/move for SPSA games')
    p.add_argument('--grace', type=int, default=120, help='extra timeout grace in ms')
    p.add_argument('--opening-plies', type=int, default=10)
    p.add_argument('--qdepth', type=int, default=6)
    p.add_argument('--advance', type=int, default=2)
    p.add_argument('--root-guard-nodes', type=int, default=500)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--workers', type=int, default=max(1, min(12, (os.cpu_count() or 2) // 2)))
    p.add_argument('--lr-frac', type=float, default=0.35, help='step-size fraction of c_init at iter 1')
    p.add_argument('--alpha', type=float, default=0.602)
    p.add_argument('--gamma', type=float, default=0.101)
    p.add_argument('--seed', type=int, default=20261207)
    p.add_argument('--resume', type=Path, default=None, help='optional JSON state file to resume from')
    p.add_argument('--out', type=Path, required=True, help='output JSON log and best params file')
    args = p.parse_args()

    if args.params:
        wanted = set(args.params)
        specs = [s for s in DEFAULT_PARAMS if s[0] in wanted]
        if len(specs) != len(wanted):
            known = {s[0] for s in DEFAULT_PARAMS}
            raise ValueError(f'Unknown params: {sorted(wanted - known)}')
    else:
        specs = list(DEFAULT_PARAMS)

    theta_init = np.array([float(s[1]) for s in specs], dtype=np.float64)
    lo = np.array([float(s[2]) for s in specs], dtype=np.float64)
    hi = np.array([float(s[3]) for s in specs], dtype=np.float64)
    c_init = np.array([float(s[4]) for s in specs], dtype=np.float64)

    start_iter = 1
    history = []
    if args.resume and args.resume.exists():
        saved = json.loads(args.resume.read_text())
        theta = np.array([float(saved['current'][s[0]]) for s in specs], dtype=np.float64)
        start_iter = int(saved.get('last_iter', 0)) + 1
        history = saved.get('history', [])
        print(f'Resumed from {args.resume} at iter {start_iter}', flush=True)
    else:
        theta = theta_init.copy()

    rng = np.random.default_rng(args.seed + start_iter * 7919)
    A = max(5.0, 0.1 * args.iters)
    engine_bin = args.engine.resolve()
    ref_bin = args.referee.resolve()
    net_arg = str(Path(args.net).resolve()) if args.net != 'handcrafted' else 'handcrafted'

    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k in range(start_iter, args.iters + 1):
            t_it = time.monotonic()
            ck = c_init / (float(k) ** args.gamma)
            lr_k = (args.lr_frac * c_init) * (((A + 1.0) / (A + float(k))) ** (args.alpha - args.gamma))
            delta = rng.choice([-1.0, 1.0], size=len(specs))

            th_plus = np.clip(np.rint(theta + ck * delta), lo, hi)
            th_minus = np.clip(np.rint(theta - ck * delta), lo, hi)
            # Ensure perturbed integer points differ when possible.
            same = (th_plus == th_minus)
            for idx in np.flatnonzero(same):
                if theta[idx] + delta[idx] <= hi[idx] and theta[idx] - delta[idx] >= lo[idx]:
                    th_plus[idx] = np.clip(round(theta[idx] + delta[idx]), lo[idx], hi[idx])
                    th_minus[idx] = np.clip(round(theta[idx] - delta[idx]), lo[idx], hi[idx])

            opts_plus = to_usi_opts(specs, th_plus, args.opt)
            opts_minus = to_usi_opts(specs, th_minus, args.opt)
            seed0 = args.seed + k * 1000
            w, d, l, _ = run_paired_match(
                pool, engine_bin, net_arg, ref_bin, opts_plus, opts_minus,
                args.pairs_per_iter, seed0, args.opening_plies, args.movetime,
                args.grace, args.qdepth, args.advance, args.root_guard_nodes, args.threads,
            )
            n_g = w + d + l
            g_hat = (w - l) / max(1.0, float(n_g))
            theta = np.clip(theta + lr_k * g_hat * delta, lo, hi)

            cur_dict = {s[0]: round(float(v), 3) for s, v in zip(specs, theta)}
            cur_int = {s[0]: int(round(float(v))) for s, v in zip(specs, theta)}
            rec = dict(iter=k, w=w, d=d, l=l, g_hat=round(g_hat, 4), elapsed_s=round(time.monotonic() - t_it, 1), params=cur_int)

            eval_str = ''
            if args.eval_every > 0 and (k % args.eval_every == 0 or k == args.iters):
                opts_cur = to_usi_opts(specs, theta, args.opt)
                opts_def = to_usi_opts(specs, theta_init, args.opt)
                ew, ed, el, _ = run_paired_match(
                    pool, engine_bin, net_arg, ref_bin, opts_cur, opts_def,
                    args.eval_pairs, args.seed + 900000 + k * 1000, args.opening_plies,
                    args.movetime, args.grace, args.qdepth, args.advance, args.root_guard_nodes, args.threads,
                )
                esc = (ew + 0.5 * ed) / max(1, ew + ed + el)
                eelo = elo_from_score(esc)
                rec['eval'] = dict(w=ew, d=ed, l=el, score=round(esc, 4), elo=round(eelo, 1))
                eval_str = f' | EVAL vs def: {ew}-{ed}-{el} = {100*esc:.1f}% ({eelo:+.0f} Elo)'

            history.append(rec)
            print(f'[SPSA {k:03d}/{args.iters:03d}] +vs-: {w}-{d}-{l} (g={g_hat:+.3f}) {rec["elapsed_s"]:.1f}s{eval_str}', flush=True)

            args.out.parent.mkdir(parents=True, exist_ok=True)
            payload = dict(
                last_iter=k,
                total_elapsed_s=round(time.monotonic() - t0, 1),
                current=cur_dict,
                current_int=cur_int,
                defaults={s[0]: s[1] for s in specs},
                history=history,
            )
            tmp = args.out.with_suffix('.tmp')
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(args.out)

    print('\nFinal tuned integer USI options:')
    for s, v in zip(specs, theta):
        print(f'  setoption name {s[0]} value {int(round(float(v)))}  (default {s[1]})')


if __name__ == '__main__':
    main()
