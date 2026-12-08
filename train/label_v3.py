#!/usr/bin/env python3
"""Label a pre-harvested unlabeled DAgger pool with any ChuNet .pt teacher checkpoint.

Takes `unlabeled_dagger.npz` (and optional `unlabeled_siblings.npz`) from
`train/harvest_dagger.py`, batch-labels every leaf with the AlphaZero ChuNet
checkpoint (CUDA GPU if available, otherwise parallel bf16 CPU workers), blends
optional game outcomes for self-play leaves, encodes `CHUNN010` CSR + aux caches
(for both `aux=32` and `aux=0` if requested), and writes training-ready `.npz`
files for `train/train_nnue.py`.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

TRAIN_DIR = Path(__file__).resolve().parent
ROOT = TRAIN_DIR.parent
sys.path.insert(0, str(TRAIN_DIR))
import distill_az as DAZ
import train_nnue as T


_WORKER_NET = None
_WORKER_BATCH = 64


def _init_bf16_worker(ckpt_path, d_model, blocks, heads, batch_size):
    global _WORKER_NET, _WORKER_BATCH
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[k] = '1'
    import torch
    sys.path.insert(0, str(TRAIN_DIR))
    from az_model import ChuNet
    torch.set_num_threads(1)
    blob = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = blob['model'] if isinstance(blob, dict) and 'model' in blob else blob
    net = ChuNet(d_model=d_model, blocks=blocks, heads=heads)
    net.load_state_dict(sd)
    net.eval().to(torch.bfloat16)
    _WORKER_NET = net
    _WORKER_BATCH = batch_size


def _run_bf16_chunk(sfens):
    import torch
    import torch.nn.functional as F
    import encode as enc
    from az_model import NUM_PLANES, BOARD
    net = _WORKER_NET
    bs = _WORKER_BATCH
    n = len(sfens)
    wdl = np.empty((n, 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n, bs):
            batch_s = sfens[i:i + bs]
            x = np.stack([enc.encode_position(enc.Position(s)) for s in batch_s])
            t = torch.from_numpy(x).to(torch.bfloat16)
            b = t.shape[0]
            h = net.embed(t.reshape(b, NUM_PLANES, BOARD).permute(0, 2, 1)) + net.pos
            for blk in net.trunk:
                h = blk(h)
            logits = net.vfc(net.vpool(net.norm(h)).reshape(b, 8 * BOARD)).float()
            wdl[i:i + b] = F.softmax(logits, dim=-1).numpy()
    return wdl


def label_sfens(sfens, checkpoint, d_model=256, blocks=6, heads=8, batch=64, workers=12, chunk_size=1024):
    import torch
    if torch.cuda.is_available():
        import torch.nn.functional as F
        import encode as enc
        from az_model import ChuNet, NUM_PLANES, BOARD
        blob = torch.load(checkpoint, map_location='cuda', weights_only=False)
        sd = blob['model'] if isinstance(blob, dict) and 'model' in blob else blob
        net = ChuNet(d_model=d_model, blocks=blocks, heads=heads).cuda()
        net.load_state_dict(sd)
        net.eval().to(torch.bfloat16)
        n = len(sfens)
        wdl = np.empty((n, 3), dtype=np.float32)
        gpu_bs = max(batch, 256)
        with torch.no_grad():
            for i in range(0, n, gpu_bs):
                batch_s = sfens[i:i + gpu_bs]
                x = np.stack([enc.encode_position(enc.Position(s)) for s in batch_s])
                t = torch.from_numpy(x).cuda(non_blocking=True).to(torch.bfloat16)
                b = t.shape[0]
                h = net.embed(t.reshape(b, NUM_PLANES, BOARD).permute(0, 2, 1)) + net.pos
                for blk in net.trunk:
                    h = blk(h)
                logits = net.vfc(net.vpool(net.norm(h)).reshape(b, 8 * BOARD)).float()
                wdl[i:i + b] = F.softmax(logits, dim=-1).cpu().numpy()
        return wdl

    t0 = time.monotonic()
    chunks = [sfens[i:i + chunk_size] for i in range(0, len(sfens), chunk_size)]
    out = []
    done = 0
    next_log = max(chunk_size * workers, 32768)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_bf16_worker,
        initargs=(str(checkpoint), d_model, blocks, heads, batch),
    ) as pool:
        for res in pool.map(_run_bf16_chunk, chunks):
            out.append(res)
            done += len(res)
            if done >= next_log or done == len(sfens):
                dt = time.monotonic() - t0
                rate = done / max(1e-6, dt)
                eta = (len(sfens) - done) / max(1e-6, rate)
                print(f'  labeled {done:,}/{len(sfens):,} ({100*done/len(sfens):5.1f}%) | {rate:.1f} pos/s | ETA {eta/60:.1f}m', flush=True)
                next_log = done + max(chunk_size * workers * 2, 40960)
    return np.concatenate(out, axis=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True, help='best ChuNet .pt teacher checkpoint')
    p.add_argument('--unlabeled', type=Path, required=True, help='unlabeled_dagger.npz from harvest_dagger.py')
    p.add_argument('--unlabeled-siblings', type=Path, default=None, help='optional unlabeled_siblings.npz')
    p.add_argument('--out-dataset', type=Path, required=True, help='labeled dataset.npz output')
    p.add_argument('--out-siblings', type=Path, default=None, help='labeled & encoded sibling_qleaf.npz output')
    p.add_argument('--datagen', type=Path, default=ROOT / 'chustockfish-datagen')
    p.add_argument('--king-buckets', type=int, choices=(1, 16, 18), default=18)
    p.add_argument('--aux-per-persp', type=int, choices=(0, 32), default=32)
    p.add_argument('--game-z-blend', type=float, default=0.12, help='game outcome blend weight when game_z >= 0')
    p.add_argument('--d-model', type=int, default=256)
    p.add_argument('--blocks', type=int, default=6)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args()

    t0 = time.monotonic()
    u = np.load(args.unlabeled, allow_pickle=True)
    sfens = u['sfens'].tolist()
    is_dev = u['is_dev'].astype(np.bool_)
    sample_w = u['sample_weight'].astype(np.float32)
    src_tag = u['source_tag'].astype(np.int8) if 'source_tag' in u.files else np.zeros(len(sfens), dtype=np.int8)
    game_z = u['game_z'].astype(np.float32) if 'game_z' in u.files else np.full(len(sfens), -1.0, dtype=np.float32)

    print(f'Labeling {len(sfens):,} leaves with {args.checkpoint} (workers={args.workers})...', flush=True)
    wdl = label_sfens(sfens, args.checkpoint, args.d_model, args.blocks, args.heads, args.batch, args.workers)
    az_pts = (wdl[:, 0] + 0.5 * wdl[:, 1]).astype(np.float32)

    # Blend game outcome gently on self-play / live game leaves that have valid game_z (never on dev split!).
    points_stm = az_pts.copy()
    has_z = (~is_dev) & (game_z >= 0.0) & (args.game_z_blend > 0.0)
    points_stm[has_z] = (1.0 - args.game_z_blend) * az_pts[has_z] + args.game_z_blend * game_z[has_z]

    args.out_dataset.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dataset,
        sfens=np.array(sfens, dtype=object),
        wdl=wdl.astype(np.float16),
        az_pts=az_pts,
        points_stm=points_stm,
        is_dev=is_dev,
        sample_weight=sample_w,
        source_tag=src_tag,
    )
    print(f'Saved labeled dataset {args.out_dataset} ({len(sfens):,} leaves) in {time.monotonic()-t0:.1f}s', flush=True)

    if args.unlabeled_siblings and args.unlabeled_siblings.exists() and args.out_siblings:
        ts = time.monotonic()
        su = np.load(args.unlabeled_siblings, allow_pickle=True)
        child_sfens = su['child_sfens']  # (N, 3)
        signs = su['signs'].astype(np.int8)
        rweights = su['root_weight'].astype(np.float32)
        flat_sfens = child_sfens.reshape(-1).tolist()
        print(f'Labeling {len(flat_sfens):,} sibling leaves ({len(rweights):,} roots)...', flush=True)
        swdl = label_sfens(flat_sfens, args.checkpoint, args.d_model, args.blocks, args.heads, args.batch, args.workers)
        spts = (swdl[:, 0] + 0.5 * swdl[:, 1]).astype(np.float32).reshape(len(rweights), 3)
        # Convert leaf-stm win probability to root mover's probability using backup sign.
        y_mover = np.where(signs > 0, spts, 1.0 - spts).astype(np.float32)

        # Encode CSR + optional aux for sibling ranking pass.
        n_w = min(args.workers, max(1, len(flat_sfens)))
        step = (len(flat_sfens) + n_w - 1) // n_w
        chunks = [(flat_sfens[i * step:(i + 1) * step], args.king_buckets, False)
                  for i in range(n_w) if i * step < len(flat_sfens)]
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            parts = list(pool.map(T._encode_chunk, chunks))
        stm_f = np.concatenate([x[0] for x in parts])
        nstm_f = np.concatenate([x[1] for x in parts])
        stm_len = np.concatenate([x[2] for x in parts])
        nstm_len = np.concatenate([x[3] for x in parts])
        stm_b = np.concatenate([x[4] for x in parts])
        nstm_b = np.concatenate([x[5] for x in parts])
        stm_off = np.zeros(len(stm_len) + 1, dtype=np.int64)
        np.cumsum(stm_len, out=stm_off[1:])
        nstm_off = np.zeros(len(nstm_len) + 1, dtype=np.int64)
        np.cumsum(nstm_len, out=nstm_off[1:])

        extra = dict(king_buckets=np.int32(args.king_buckets), aux_per_persp=np.int32(args.aux_per_persp))
        if args.aux_per_persp > 0:
            extra['aux'] = T._compute_aux_cpp(flat_sfens, args.datagen, args.out_siblings.with_suffix('.aux.tmp'))

        args.out_siblings.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.out_siblings,
            stm_f=stm_f, stm_off=stm_off, stm_b=stm_b,
            nstm_f=nstm_f, nstm_off=nstm_off, nstm_b=nstm_b,
            signs=signs, y_mover=y_mover,
            active=np.ones((len(rweights), 3), dtype=np.bool_),
            root_weight=rweights,
            **extra,
        )
        print(f'Saved labeled siblings {args.out_siblings} ({len(rweights):,} roots) in {time.monotonic()-ts:.1f}s', flush=True)


if __name__ == '__main__':
    main()
