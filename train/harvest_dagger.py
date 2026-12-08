#!/usr/bin/env python3
"""Pre-harvest an unlabeled 1M+ DAgger dataset (Q-leaves, adversarial PV-leaves, and 3-sibling roots).

Requires NO teacher checkpoint: scrapes live floodgate games (e.g. nnue_w1024 vs dlchu),
extracts direct QDepth=6 leaves, adversarial Search-v2.1 PV leaves (the exact peaks alpha-beta
climbs to), and 3-sibling roots, merges optional prior SFEN corpora, and runs polite parallel
Search-v2.1 self-play to build an unlabeled pool ready for instant teacher labeling once a new
AlphaZero checkpoint arrives.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from usi import INITIAL, Referee


def board_key(sfen):
    return ' '.join(sfen.split()[:3])


def scrape_floodgate_games(server_url, player='nnue_w1024', max_games=60):
    """Fetch finished game records from a local floodgate server."""
    url = f'{server_url.rstrip("/")}/player/{player}'
    with urllib.request.urlopen(url, timeout=10) as r:
        html = r.read().decode('utf-8', 'ignore')
    gids = list(dict.fromkeys(re.findall(r'floodgate-[^\s"\'<>]+', html)))
    gids = [g for g in gids if '+' in g][:max_games]
    games = []
    for gid in gids:
        try:
            with urllib.request.urlopen(f'{server_url.rstrip("/")}/game/{gid}', timeout=10) as r:
                ghtml = r.read().decode('utf-8', 'ignore')
            m = re.search(r'href="([^"]+\.json[^"]*)"', ghtml)
            if not m:
                continue
            jurl = m.group(1)
            if not jurl.startswith('http'):
                jurl = server_url.rstrip('/') + jurl
            with urllib.request.urlopen(jurl, timeout=10) as r:
                g = json.loads(r.read())
            if g.get('moves_usi') and len(g['moves_usi']) >= 20:
                games.append(g)
        except Exception as e:
            print(f'  warn: failed to fetch {gid}: {e}', flush=True)
    return games


def replay_live_games(ref_bin, games, min_ply=6):
    """Replay live floodgate games into (game_id, ply, sfen, played_move, z_stm, is_v2) rows."""
    rows = []
    ref = Referee(str(Path(ref_bin).resolve()))
    try:
        ref.cmd('rules lishogi', 'ok')
        for g in games:
            gid = g['id']
            ts = gid.split('+')[-1] if '+' in gid else ''
            is_v2 = ts >= '20261206223000'
            winner = g.get('winner', '')
            z_sente = 1.0 if winner == 'sente' else (0.0 if winner == 'gote' else 0.5)
            ref.cmd(f'position sfen {INITIAL}', 'ok')
            moves = g['moves_usi']
            for ply, mv in enumerate(moves):
                if ply >= min_ply:
                    sfen = ref.cmd('sfen', 'sfen')
                    z_stm = z_sente if (ply % 2 == 0) else (1.0 - z_sente)
                    rows.append((gid, ply, sfen, mv, z_stm, is_v2))
                try:
                    ref.cmd('move ' + mv, 'ok')
                except Exception:
                    break
    finally:
        ref.close()
    return rows


def _qleaf_worker(job):
    binary, net, qdepth, qnodes, sfens = job
    out = subprocess.check_output(
        [str(binary), 'qleaf', str(net), str(qdepth), str(qnodes)],
        input='\n'.join(sfens) + '\n',
        text=True,
    )
    res = []
    for line in out.splitlines():
        f = line.split('\t')
        res.append((int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), f[5]))
    return res


def _pvleaf_worker(job):
    binary, net, pv_depth, qdepth, pv_nodes, sfens = job
    out = subprocess.check_output(
        [str(binary), 'pvleaf', str(net), str(pv_depth), str(qdepth), str(pv_nodes)],
        input='\n'.join(sfens) + '\n',
        text=True,
    )
    res = []
    for line in out.splitlines():
        f = line.split('\t')
        res.append((int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5]), f[6], f[7]))
    return res


def _selfplay_worker(job):
    binary, net, games, seed0, nodes, qdepth, random_plies, sample_mod, sibling_mod = job
    out = subprocess.check_output(
        [str(binary), 'selfplay', str(net), str(games), str(seed0),
         str(nodes), str(qdepth), str(random_plies), str(sample_mod), str(sibling_mod)],
        text=True,
    )
    leaves, sibs = [], []
    for line in out.splitlines():
        parts = line.split('\t')
        if not parts:
            continue
        if parts[0] == 'L' and len(parts) >= 8:
            # L \t game_id \t ply \t search_cp_leaf \t z_leaf \t pv_len \t leaf_mat \t leaf_sfen
            leaves.append((int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4]), parts[7]))
        elif parts[0] == 'S' and len(parts) == 6:
            gid = int(parts[1])
            children = []
            for tok in parts[3:6]:
                s_str, _cp_str, lsfen = tok.split(',', 2)
                children.append((int(s_str), lsfen))
            sibs.append((gid, parts[2], children))
    return leaves, sibs


def _parallel_chunks(pool, fn, items, make_job, workers):
    n_w = min(workers, max(1, len(items)))
    step = (len(items) + n_w - 1) // n_w
    jobs = [make_job(items[i * step:(i + 1) * step]) for i in range(n_w) if i * step < len(items)]
    parts = list(pool.map(fn, jobs))
    return [x for sub in parts for x in sub]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datagen', type=Path, default=ROOT / 'chustockfish-datagen')
    p.add_argument('--referee', type=Path, default=ROOT / 'chustockfish-gen')
    p.add_argument('--net', type=Path, required=True, help='current NNUE binary for DAgger search/qleaf/pvleaf')
    p.add_argument('--server', default='http://panda97.local:8080', help='floodgate server URL (empty to skip)')
    p.add_argument('--player', default='nnue_w1024')
    p.add_argument('--prior-dataset', type=Path, default=None, help='optional existing dataset .npz to carry SFENs & dev split')
    p.add_argument('--selfplay-games-fast', type=int, default=1800, help='fast self-play games (nodes=4000)')
    p.add_argument('--selfplay-games-deep', type=int, default=400, help='deeper self-play games (nodes=12000)')
    p.add_argument('--selfplay-pv-sample', type=int, default=40000, help='extra adversarial PV-leaves sampled from self-play')
    p.add_argument('--max-siblings', type=int, default=40000, help='cap total sibling roots saved (prioritizes deep/diverse)')
    p.add_argument('--qdepth', type=int, default=6)
    p.add_argument('--pv-depth', type=int, default=5)
    p.add_argument('--pv-nodes', type=int, default=10000)
    p.add_argument('--seed', type=int, default=300000)
    p.add_argument('--workers', type=int, default=12, help='CPU workers (keep <=16 if live bot is running)')
    p.add_argument('--out', type=Path, required=True, help='output unlabeled_dagger.npz path')
    p.add_argument('--sibling-out', type=Path, default=None, help='output unlabeled_siblings.npz path')
    args = p.parse_args()

    t0 = time.monotonic()
    datagen_bin = args.datagen.resolve()
    net_path = args.net.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Track unique leaves: (is_dev, sfen, weight, source_tag, game_z)
    dev_rows, train_rows = [], []
    seen_dev, blocked = set(), set()

    def add_leaf(sfen, is_dev, weight, src_tag, game_z=-1.0):
        bk = board_key(sfen)
        if is_dev:
            if bk in seen_dev:
                return False
            seen_dev.add(bk)
            blocked.add(bk)
            dev_rows.append((sfen, float(weight), int(src_tag), float(game_z)))
            return True
        if bk in blocked:
            return False
        blocked.add(bk)
        train_rows.append((sfen, float(weight), int(src_tag), float(game_z)))
        return True

    # 1. Carry prior dataset (preserves held-out dev split first so dev never leaks into train).
    n_prior_dev = n_prior_tr = 0
    if args.prior_dataset and args.prior_dataset.exists():
        d = np.load(args.prior_dataset, allow_pickle=True)
        p_sfens = d['sfens'].tolist()
        p_dev = d['is_dev'].astype(bool).tolist()
        p_w = d['sample_weight'].astype(np.float32).tolist() if 'sample_weight' in d.files else [1.0] * len(p_sfens)
        p_src = d['source_tag'].astype(np.int8).tolist() if 'source_tag' in d.files else [0] * len(p_sfens)
        p_z = d['game_z'].astype(np.float32).tolist() if 'game_z' in d.files else [-1.0] * len(p_sfens)
        for s, isd, w, st, gz in zip(p_sfens, p_dev, p_w, p_src, p_z):
            if isd and add_leaf(s, True, float(w), int(st), float(gz)):
                n_prior_dev += 1
        for s, isd, w, st, gz in zip(p_sfens, p_dev, p_w, p_src, p_z):
            if not isd and add_leaf(s, False, min(2.5, float(w)), int(st), float(gz)):
                n_prior_tr += 1
        print(f'[1/4] Prior dataset: +{n_prior_tr:,} train, +{n_prior_dev:,} dev ({time.monotonic()-t0:.1f}s)', flush=True)

    all_sibs = []  # (is_dev, root_sfen, [(sign, leaf_sfen) x 3], weight)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # 2. Live floodgate games (Q-leaves + adversarial PV-leaves + dlchu-vs-NNUE sibling roots)
        n_live_q = n_live_pv = n_live_sib = 0
        if args.server:
            live_games = scrape_floodgate_games(args.server, args.player)
            live_pos = replay_live_games(args.referee, live_games)
            print(f'[2/4] Scraped {len(live_games)} live games -> {len(live_pos):,} plies; extracting Q-leaves & PV-leaves...', flush=True)
            if live_pos:
                # Hold out 2 recent v2 games as live-game dev benchmark (never leaked to train!)
                v2_gids = sorted({r[0] for r in live_pos if r[5]})
                live_dev_gids = set(v2_gids[-2:]) if len(v2_gids) >= 6 else set()

                live_sfens = [r[2] for r in live_pos]
                q_res = _parallel_chunks(
                    pool, _qleaf_worker, live_sfens,
                    lambda sl: (datagen_bin, net_path, args.qdepth, 30000, sl),
                    args.workers,
                )
                for (gid, ply, _sf, _mv, z_stm, is_v2), (qsc, pv_len, term, inchk, _mat, lsfen) in zip(live_pos, q_res):
                    if term or inchk or abs(qsc) >= 24000:
                        continue
                    isd = gid in live_dev_gids
                    wt = 2.0 if is_v2 else 1.5
                    z_leaf = z_stm if (pv_len % 2 == 0) else (1.0 - z_stm)
                    if add_leaf(lsfen, isd, wt, 1, z_leaf):
                        n_live_q += 1

                # Adversarial PV-leaves on every 2nd ply of live games (the exact peaks NNUE v2 searched to!)
                pv_sub = live_pos[::2]
                pv_res = _parallel_chunks(
                    pool, _pvleaf_worker, [r[2] for r in pv_sub],
                    lambda sl: (datagen_bin, net_path, args.pv_depth, args.qdepth, args.pv_nodes, sl),
                    args.workers,
                )
                for (gid, ply, _sf, _mv, z_stm, is_v2), (rcp, pvd, qlen, term, inchk, _mat, _rmv, lsfen) in zip(pv_sub, pv_res):
                    if term or inchk or abs(rcp) >= 24000:
                        continue
                    isd = gid in live_dev_gids
                    wt = 2.5 if is_v2 else 1.8
                    if add_leaf(lsfen, isd, wt, 2, -1.0):
                        n_live_pv += 1
                print(f'      Live games added: +{n_live_q:,} Q-leaves, +{n_live_pv:,} adversarial PV-leaves ({time.monotonic()-t0:.1f}s)', flush=True)

        # 3. Search-v2.1 DAgger Self-Play (fast batch + deeper batch)
        sp_all_leaves = []
        sp_all_sibs = []
        for tag, n_games, nodes, rplies, smod, sibmod, seed_off in [
            ('fast', args.selfplay_games_fast, 4000, 12, 2, 16, 0),
            ('deep', args.selfplay_games_deep, 12000, 8, 2, 12, 50000),
        ]:
            if n_games <= 0:
                continue
            t_sp = time.monotonic()
            n_w = min(args.workers, n_games)
            base, rem = divmod(n_games, n_w)
            jobs = []
            cur = args.seed + seed_off
            for w in range(n_w):
                g = base + (1 if w < rem else 0)
                jobs.append((datagen_bin, net_path, g, cur, nodes, args.qdepth, rplies, smod, sibmod))
                cur += g
            res = list(pool.map(_selfplay_worker, jobs))
            lf = [x for a, _ in res for x in a]
            sb = [x for _, b in res for x in b]
            sp_all_leaves.extend((tag, x) for x in lf)
            sp_all_sibs.extend(sb)
            print(f'[3/4] Self-play ({tag}, {n_games}g @ {nodes}n): {len(lf):,} raw leaves, {len(sb):,} sibling roots in {time.monotonic()-t_sp:.1f}s', flush=True)

        sp_gids = sorted({x[0] for _, x in sp_all_leaves})
        n_sp_dev = max(1, int(round(len(sp_gids) * 0.03))) if len(sp_gids) >= 20 else 0
        sp_dev_gids = set(sp_gids[:n_sp_dev])

        n_sp_tr = n_sp_dev_added = 0
        pv_candidates = []
        for tag, (gid, ply, cp_leaf, z_leaf, lsfen) in sp_all_leaves:
            isd = gid in sp_dev_gids
            wt = 1.25 if tag == 'deep' else 1.0
            if add_leaf(lsfen, isd, wt, 3 if tag == 'fast' else 4, z_leaf):
                if isd:
                    n_sp_dev_added += 1
                else:
                    n_sp_tr += 1
                    pv_candidates.append(lsfen)

        for gid, rsfen, children in sp_all_sibs:
            if gid not in sp_dev_gids:
                all_sibs.append((rsfen, children, 1.0))

        if args.max_siblings > 0 and len(all_sibs) > args.max_siblings:
            rng_s = np.random.default_rng(args.seed + 54321)
            keep_idx = sorted(rng_s.choice(len(all_sibs), size=args.max_siblings, replace=False).tolist())
            all_sibs = [all_sibs[i] for i in keep_idx]

        # 4. Adversarial PV-leaves from Search-v2.1 self-play positions (suppresses off-dist MLP peaks!)
        n_sp_pv = 0
        if args.selfplay_pv_sample > 0 and pv_candidates:
            rng = np.random.default_rng(args.seed + 77777)
            k = min(args.selfplay_pv_sample, len(pv_candidates))
            pick = [pv_candidates[i] for i in rng.choice(len(pv_candidates), size=k, replace=False)]
            t_pv = time.monotonic()
            pv_res = _parallel_chunks(
                pool, _pvleaf_worker, pick,
                lambda sl: (datagen_bin, net_path, 4, args.qdepth, 6000, sl),
                args.workers,
            )
            for rcp, pvd, qlen, term, inchk, _mat, _rmv, lsfen in pv_res:
                if term or inchk or abs(rcp) >= 24000:
                    continue
                if add_leaf(lsfen, False, 1.5, 5, -1.0):
                    n_sp_pv += 1
            print(f'[4/4] Adversarial self-play PV-leaves: +{n_sp_pv:,} unique leaves in {time.monotonic()-t_pv:.1f}s', flush=True)

    combined = [(True, *r) for r in dev_rows] + [(False, *r) for r in train_rows]
    np.savez_compressed(
        args.out,
        sfens=np.array([x[1] for x in combined], dtype=object),
        is_dev=np.array([x[0] for x in combined], dtype=np.bool_),
        sample_weight=np.array([x[2] for x in combined], dtype=np.float32),
        source_tag=np.array([x[3] for x in combined], dtype=np.int8),
        game_z=np.array([x[4] for x in combined], dtype=np.float32),
    )

    if args.sibling_out and all_sibs:
        args.sibling_out.parent.mkdir(parents=True, exist_ok=True)
        root_sfens = np.array([x[0] for x in all_sibs], dtype=object)
        child_sfens = np.array([[c[1] for c in x[1]] for x in all_sibs], dtype=object)
        signs = np.array([[c[0] for c in x[1]] for x in all_sibs], dtype=np.int8)
        rweights = np.array([x[2] for x in all_sibs], dtype=np.float32)
        np.savez_compressed(
            args.sibling_out,
            root_sfens=root_sfens, child_sfens=child_sfens, signs=signs, root_weight=rweights,
        )

    summary = dict(
        total_leaves=len(combined),
        n_train=len(train_rows),
        n_dev=len(dev_rows),
        n_siblings=len(all_sibs),
        elapsed_s=round(time.monotonic() - t0, 1),
        out=str(args.out),
        sibling_out=str(args.sibling_out) if args.sibling_out else None,
    )
    print('UNLABELED DAGGER POOL READY:', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
