#!/usr/bin/env python3
"""Optional AlphaZero teacher distillation pipeline for ChuStockfish.

Extracts clean QDepth=6 quiescence leaves from SFEN TSV files (one SFEN per
line, or tab-separated with SFEN in column 0) using `./chustockfish-datagen qleaf`,
labels them in parallel with an AlphaZero ChuNet `.pt` checkpoint's bf16 value
head, deduplicates with a file/source-disjoint train/dev split, and writes
`dataset.npz` ready for `train/train_nnue.py`.

Can also encode 3-child sibling-ranking roots (`--siblings-json`) into
`sibling_qleaf.npz` for `train/train_nnue.py --sibling-npz`.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

TRAIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAIN_DIR))


def board_key(sfen):
    return ' '.join(sfen.split()[:3])


def _qleaf_chunk(job):
    binary, qnet, qdepth, node_limit, sfens = job
    out = subprocess.check_output(
        [str(binary), 'qleaf', str(qnet), str(qdepth), str(node_limit)],
        input='\n'.join(sfens) + '\n',
        text=True,
    )
    rows = []
    for line in out.splitlines():
        f = line.split('\t')
        rows.append((int(f[0]), int(f[1]), int(f[2]), int(f[3]), int(f[4]), f[5]))
    assert len(rows) == len(sfens)
    return rows


def _label_chunk_bf16(job):
    ckpt_path, d_model, blocks, heads, batch_size, sfens = job
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[k] = '1'
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(TRAIN_DIR))
    import encode as enc
    from az_model import ChuNet, NUM_PLANES, BOARD

    torch.set_num_threads(1)
    blob = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = blob['model'] if isinstance(blob, dict) and 'model' in blob else blob
    net = ChuNet(d_model=d_model, blocks=blocks, heads=heads)
    net.load_state_dict(sd)
    net.eval().to(torch.bfloat16)

    n = len(sfens)
    wdl = np.empty((n, 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch_s = sfens[i:i + batch_size]
            x = np.stack([enc.encode_position(enc.Position(s)) for s in batch_s])
            t = torch.from_numpy(x).to(torch.bfloat16)
            b = t.shape[0]
            h = net.embed(t.reshape(b, NUM_PLANES, BOARD).permute(0, 2, 1)) + net.pos
            for blk in net.trunk:
                h = blk(h)
            logits = net.vfc(net.vpool(net.norm(h)).reshape(b, 8 * BOARD)).float()
            wdl[i:i + b] = F.softmax(logits, dim=-1).numpy()
    return wdl


def _parallel_map(fn, items, make_job, workers):
    n_w = min(workers, max(1, len(items)))
    if n_w == 1:
        return [fn(make_job(items))]
    step = (len(items) + n_w - 1) // n_w
    jobs = [make_job(items[i * step:(i + 1) * step]) for i in range(n_w) if i * step < len(items)]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        return list(pool.map(fn, jobs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True, help='AlphaZero ChuNet .pt teacher checkpoint')
    p.add_argument('--sfen-glob', required=True, help='glob pattern of TSV/text files containing SFENs in column 0')
    p.add_argument('--out', type=Path, required=True, help='output dataset.npz path')
    p.add_argument('--datagen', type=Path, default=Path('./chustockfish-datagen'))
    p.add_argument('--qleaf-net', default='handcrafted', help='evaluator used for QDepth leaf resolution')
    p.add_argument('--qdepth', type=int, default=6)
    p.add_argument('--qnodes', type=int, default=30000)
    p.add_argument('--dev-frac', type=float, default=0.05, help='fraction of input files reserved for dev')
    p.add_argument('--d-model', type=int, default=256)
    p.add_argument('--blocks', type=int, default=6)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--workers', type=int, default=max(1, min(16, os.cpu_count() or 1)))
    args = p.parse_args()

    t0 = time.monotonic()
    files = sorted(Path().glob(args.sfen_glob)) if not Path(args.sfen_glob).is_absolute() else sorted(
        Path(args.sfen_glob).parent.glob(Path(args.sfen_glob).name)
    )
    if not files:
        raise FileNotFoundError(f'No files matched --sfen-glob {args.sfen_glob!r}')

    n_dev_files = max(1, int(round(len(files) * args.dev_frac))) if len(files) >= 2 else 0
    dev_files = set(files[:n_dev_files])

    raw = []
    for fid, fp in enumerate(files):
        opener = gzip.open if fp.suffix == '.gz' else open
        with opener(fp, 'rt') as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                raw.append((fp in dev_files, fid, s.split('\t')[0]))

    print(f'Loaded {len(raw):,} SFENs from {len(files)} files ({n_dev_files} dev files)', flush=True)

    datagen_bin = args.datagen.resolve()
    q_parts = _parallel_map(
        _qleaf_chunk, [r[2] for r in raw],
        lambda sl: (datagen_bin, args.qleaf_net, args.qdepth, args.qnodes, sl),
        args.workers,
    )
    q_flat = [item for sub in q_parts for item in sub]

    dev_keep, train_keep = [], []
    seen_dev, blocked = set(), set()
    for (is_d, fid, _orig), (qscore, pv_len, term, incheck, leaf_mat, lsfen) in zip(raw, q_flat):
        if term or incheck or abs(qscore) >= 25000:
            continue
        bk = board_key(lsfen)
        if is_d:
            if bk in seen_dev:
                continue
            seen_dev.add(bk)
            blocked.add(bk)
            dev_keep.append((fid, pv_len, leaf_mat, lsfen))
        else:
            if bk in blocked:
                continue
            blocked.add(bk)
            train_keep.append((fid, pv_len, leaf_mat, lsfen))

    combined = [(True, *x) for x in dev_keep] + [(False, *x) for x in train_keep]
    leaf_sfens = [x[4] for x in combined]
    print(f'Clean unique leaves: train={len(train_keep):,}, dev={len(dev_keep):,}; labeling with {args.checkpoint.name}...', flush=True)

    wdl_parts = _parallel_map(
        _label_chunk_bf16, leaf_sfens,
        lambda sl: (args.checkpoint, args.d_model, args.blocks, args.heads, args.batch, sl),
        args.workers,
    )
    wdl = np.concatenate(wdl_parts, axis=0)
    points_stm = (wdl[:, 0] + 0.5 * wdl[:, 1]).astype(np.float32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        sfens=np.array(leaf_sfens, dtype=object),
        wdl=wdl.astype(np.float16),
        points_stm=points_stm,
        is_dev=np.array([x[0] for x in combined], dtype=np.bool_),
        seeds=np.array([x[1] for x in combined], dtype=np.int32),
        pv_len=np.array([x[2] for x in combined], dtype=np.int16),
        mat_stm=np.array([x[3] for x in combined], dtype=np.int32),
    )
    print(f'Saved {args.out} ({len(combined):,} leaves) in {time.monotonic() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
