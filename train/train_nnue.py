"""Train and export CHUNN008 two-perspective SCReLU + PSQT (+ optional 16 King buckets) NNUEs.

Supports:
  - Step B (king_buckets=1):  2*H -> 16 -> 16 -> 1 + learned PSQT bypass
  - Step C (king_buckets=16): 16 spatial 3x3 King-zone buckets trained with factorized
                              W_shared + W_bucket and folded cleanly at export.
  - Exact 0-cp integer parity with C++ Network::scoreDual in src/ab/state.cpp.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import encode as az_enc

ROLE_COUNT = 39
SQUARES = 144
BASE_FEATURES = 2 * ROLE_COUNT * SQUARES + SQUARES  # 11,376
QA = 256
QW = 64
PSQT_SCALE = 256
TEMP = 1703.4628355454809

MATERIAL = [
    100, 320, 140, 360, 520, 550, 240, 310, 310, 330, 400, 480, 630, 820, 860, 1020,
    480, 450, 3200, 2100, 1550, 400, 740, 450, 750, 950, 1050, 520, 550, 630, 650,
    820, 860, 1020, 1360, 1470, 2100, 1550, 3200,
]


def init_psqt_shared():
    """Initialize base PSQT (in centipawns) so psqt[stm] - psqt[nstm] == signedValue(advance=2)."""
    w = np.zeros(BASE_FEATURES, dtype=np.float32)
    for role in range(ROLE_COUNT):
        mat = MATERIAL[role]
        royal = role in (18, 38)
        for osq in range(SQUARES):
            y = osq // 12
            # Friendly piece (oriented so Sente pushes toward y=0)
            prog_f = 11 - y
            val_f = 0.0 if (role in (0, 1) and prog_f == 11) else float(mat + (0 if royal else 2 * prog_f))
            w[role * SQUARES + osq] = 0.5 * val_f
            # Enemy piece (pushes toward y=11 in our oriented frame)
            prog_e = y
            val_e = 0.0 if (role in (0, 1) and prog_e == 11) else float(mat + (0 if royal else 2 * prog_e))
            w[ROLE_COUNT * SQUARES + role * SQUARES + osq] = -0.5 * val_e
    return w


def encode_sfen_dual(sfen):
    """Return (stm_base_feats, nstm_base_feats, stm_bucket16, nstm_bucket16) matching C++ state.cpp."""
    pos = az_enc.Position(sfen)
    stm = pos.side_to_move
    feats_by_p = [[], []]
    buckets = [0, 0]
    for persp in (0, 1):
        rsq = -1
        for s, pc in enumerate(pos.board):
            if pc and pc[1] == persp and pc[0] == 18:
                rsq = s
                break
        if rsq < 0:
            for s, pc in enumerate(pos.board):
                if pc and pc[1] == persp and pc[0] == 38:
                    rsq = s
                    break
        if rsq >= 0:
            osq = az_enc.flip_square(rsq) if persp == 1 else rsq
            buckets[persp] = ((osq // 12) // 3) * 4 + ((osq % 12) // 3)
        fl = feats_by_p[persp]
        for s, pc in enumerate(pos.board):
            if pc:
                role, owner = pc
                osq = az_enc.flip_square(s) if persp == 1 else s
                side_off = 0 if owner == persp else ROLE_COUNT * SQUARES
                fl.append(side_off + role * SQUARES + osq)
        if pos.last_lion_capture is not None:
            osq = az_enc.flip_square(pos.last_lion_capture) if persp == 1 else pos.last_lion_capture
            fl.append(2 * ROLE_COUNT * SQUARES + osq)
    return feats_by_p[stm], feats_by_p[1 - stm], buckets[stm], buckets[1 - stm]


def _encode_chunk(sfens):
    stm_f, nstm_f = [], []
    stm_len, nstm_len = [], []
    stm_b, nstm_b = [], []
    for s in sfens:
        fs, fn, bs, bn = encode_sfen_dual(s)
        stm_f.extend(fs)
        nstm_f.extend(fn)
        stm_len.append(len(fs))
        nstm_len.append(len(fn))
        stm_b.append(bs)
        nstm_b.append(bn)
    return (
        np.asarray(stm_f, dtype=np.int32),
        np.asarray(nstm_f, dtype=np.int32),
        np.asarray(stm_len, dtype=np.int16),
        np.asarray(nstm_len, dtype=np.int16),
        np.asarray(stm_b, dtype=np.uint8),
        np.asarray(nstm_b, dtype=np.uint8),
    )


def build_or_load_encoded(dataset_npz, cache_npz, workers=16):
    cache_npz = Path(cache_npz)
    if cache_npz.exists():
        return np.load(cache_npz, allow_pickle=False)
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    d = np.load(dataset_npz, allow_pickle=True)
    sfens = d['sfens'].tolist()
    n_workers = 1 if len(sfens) < 1000 else min(workers, os.cpu_count() or 1)
    if n_workers == 1:
        parts = [_encode_chunk(sfens)]
    else:
        step = (len(sfens) + n_workers - 1) // n_workers
        chunks = [sfens[i * step:(i + 1) * step] for i in range(n_workers) if i * step < len(sfens)]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            parts = list(pool.map(_encode_chunk, chunks))
    stm_f = np.concatenate([p[0] for p in parts])
    nstm_f = np.concatenate([p[1] for p in parts])
    stm_len = np.concatenate([p[2] for p in parts])
    nstm_len = np.concatenate([p[3] for p in parts])
    stm_b = np.concatenate([p[4] for p in parts])
    nstm_b = np.concatenate([p[5] for p in parts])
    stm_off = np.zeros(len(stm_len) + 1, dtype=np.int64)
    np.cumsum(stm_len, out=stm_off[1:])
    nstm_off = np.zeros(len(nstm_len) + 1, dtype=np.int64)
    np.cumsum(nstm_len, out=nstm_off[1:])
    np.savez(
        cache_npz,
        stm_f=stm_f, nstm_f=nstm_f, stm_off=stm_off, nstm_off=nstm_off,
        stm_b=stm_b, nstm_b=nstm_b,
        points_stm=d['points_stm'].astype(np.float32),
        is_dev=d['is_dev'].astype(np.bool_),
    )
    print(f'Encoded {len(sfens):,} dual positions ({len(stm_f):,} active feats) in {time.monotonic()-t0:.1f}s', flush=True)
    return np.load(cache_npz, allow_pickle=False)


class DualNNUE(nn.Module):
    def __init__(self, half_width, king_buckets=1, l1_units=16, l2_units=16,
                 dropout=0.0, factor_role=False, psqt_anchor_cap=0.0, mlp_cap=0.0, seed=8428000):
        super().__init__()
        self.half_width = half_width
        self.king_buckets = king_buckets
        self.l1_units = l1_units
        self.l2_units = l2_units
        self.dropout = dropout
        self.factor_role = factor_role
        self.psqt_anchor_cap = psqt_anchor_cap
        self.mlp_cap = mlp_cap

        g = torch.Generator().manual_seed(seed)
        if factor_role or king_buckets > 1:
            # Precompute base_feat -> role_idx (0..78) and piece_zone (0..15)
            rmap = np.empty(BASE_FEATURES, dtype=np.int64)
            zmap = np.empty(BASE_FEATURES, dtype=np.int64)
            for side in (0, 1):
                for r in range(ROLE_COUNT):
                    off = side * ROLE_COUNT * SQUARES + r * SQUARES
                    rmap[off:off + SQUARES] = side * ROLE_COUNT + r
            rmap[2 * ROLE_COUNT * SQUARES:] = 2 * ROLE_COUNT
            sq_arr = np.arange(BASE_FEATURES, dtype=np.int64) % SQUARES
            zmap[:] = ((sq_arr // 12) // 3) * 4 + ((sq_arr % 12) // 3)
            self.register_buffer('role_map', torch.from_numpy(rmap))
            self.register_buffer('zone_map', torch.from_numpy(zmap))
        if factor_role:
            self.ft_role = nn.Parameter(torch.randn((2 * ROLE_COUNT + 1, half_width), generator=g) * 0.08)
            self.ft_shared = nn.Parameter(torch.randn((BASE_FEATURES, half_width), generator=g) * 0.02)
        else:
            self.ft_role = None
            self.ft_shared = nn.Parameter(torch.randn((BASE_FEATURES, half_width), generator=g) * 0.08)
        self.ft_bias = nn.Parameter(torch.zeros(half_width))
        psqt_init = torch.from_numpy(init_psqt_shared())
        self.register_buffer('psqt_init', psqt_init.clone())
        self.psqt_shared = nn.Parameter(psqt_init.clone())
        if king_buckets > 1:
            # Factorized (king_bucket x role_idx x piece_zone) = 16 * 79 * 16 = 20,224 rows;
            # folded cleanly into 16 * 11,376 flat CHUNN008 table at export time!
            kz_rows = king_buckets * (2 * ROLE_COUNT + 1) * 16
            self.ft_bucket = nn.Parameter(torch.zeros((kz_rows, half_width)))
            self.psqt_bucket = nn.Parameter(torch.zeros(kz_rows))
        else:
            self.ft_bucket = None
            self.psqt_bucket = None

        self.l1 = nn.Linear(2 * half_width, l1_units)
        self.l2 = nn.Linear(l1_units, l2_units)
        self.out = nn.Linear(l2_units, 1)
        with torch.no_grad():
            s1 = 1.0 / math.sqrt(2 * half_width)
            self.l1.weight.uniform_(-s1, s1, generator=g)
            self.l1.bias.fill_(0.05)
            s2 = 1.0 / math.sqrt(l1_units)
            self.l2.weight.uniform_(-s2, s2, generator=g)
            self.l2.bias.fill_(0.05)
            self.out.weight.normal_(0.0, 25.0, generator=g)
            self.out.bias.zero_()

    def forward_csr(self, stm_base, stm_bkt, stm_off, nstm_base, nstm_bkt, nstm_off):
        acc_s = F.embedding_bag(stm_base, self.ft_shared, stm_off, mode='sum') + self.ft_bias
        acc_n = F.embedding_bag(nstm_base, self.ft_shared, nstm_off, mode='sum') + self.ft_bias
        if self.factor_role:
            acc_s = acc_s + F.embedding_bag(self.role_map[stm_base], self.ft_role, stm_off, mode='sum')
            acc_n = acc_n + F.embedding_bag(self.role_map[nstm_base], self.ft_role, nstm_off, mode='sum')
        psqt_s = F.embedding_bag(stm_base, self.psqt_shared.unsqueeze(1), stm_off, mode='sum').squeeze(1)
        psqt_n = F.embedding_bag(nstm_base, self.psqt_shared.unsqueeze(1), nstm_off, mode='sum').squeeze(1)
        if self.king_buckets > 1:
            # stm_bkt holds king_bucket_id (0..15) per active feature; map to (b * 79 + role) * 16 + zone
            kz_s = (stm_bkt * (2 * ROLE_COUNT + 1) + self.role_map[stm_base]) * 16 + self.zone_map[stm_base]
            kz_n = (nstm_bkt * (2 * ROLE_COUNT + 1) + self.role_map[nstm_base]) * 16 + self.zone_map[nstm_base]
            acc_s = acc_s + F.embedding_bag(kz_s, self.ft_bucket, stm_off, mode='sum')
            acc_n = acc_n + F.embedding_bag(kz_n, self.ft_bucket, nstm_off, mode='sum')
            psqt_s = psqt_s + F.embedding_bag(kz_s, self.psqt_bucket.unsqueeze(1), stm_off, mode='sum').squeeze(1)
            psqt_n = psqt_n + F.embedding_bag(kz_n, self.psqt_bucket.unsqueeze(1), nstm_off, mode='sum').squeeze(1)
        a0 = torch.cat([acc_s.clamp(0.0, 1.0).square(), acc_n.clamp(0.0, 1.0).square()], dim=1)
        if self.dropout > 0.0 and self.training:
            a0 = F.dropout(a0, p=self.dropout, training=True)
        a1 = self.l1(a0).clamp(0.0, 1.0)
        a2 = self.l2(a1).clamp(0.0, 1.0)
        mlp_cp = self.out(a2).squeeze(1)
        return (psqt_s - psqt_n) + mlp_cp

    @torch.no_grad()
    def clamp_quant_bounds(self):
        if self.factor_role:
            self.ft_role.clamp_(-0.55, 0.55)
            if self.king_buckets > 1:
                self.ft_shared.clamp_(-0.40, 0.40)
                self.ft_bucket.clamp_(-0.30, 0.30)
            else:
                self.ft_shared.clamp_(-0.70, 0.70)
        elif self.king_buckets > 1:
            self.ft_shared.clamp_(-0.85, 0.85)
            self.ft_bucket.clamp_(-0.40, 0.40)
        else:
            self.ft_shared.clamp_(-1.25, 1.25)
        self.ft_bias.clamp_(-2.0, 2.0)
        self.l1.weight.clamp_(-127.0 / QW, 127.0 / QW)
        self.l2.weight.clamp_(-127.0 / QW, 127.0 / QW)
        self.out.weight.clamp_(-511.0, 511.0)
        if self.psqt_anchor_cap > 0.0:
            # Anchor piece-square values within +-psqt_anchor_cap/2 per perspective (+-cap combined)
            # of handcrafted material so tactical exchanges remain rock-solid.
            half_cap = 0.5 * self.psqt_anchor_cap
            delta = (self.psqt_shared - self.psqt_init).clamp(-half_cap, half_cap)
            self.psqt_shared.copy_(self.psqt_init + delta)
            if self.psqt_bucket is not None:
                self.psqt_bucket.clamp_(-0.25 * self.psqt_anchor_cap, 0.25 * self.psqt_anchor_cap)
        if self.mlp_cap > 0.0:
            # Since a2 in [0, 1]^U2, bounding positive and negative readout sums caps |mlp| <= mlp_cap.
            w = self.out.weight.view(-1)
            pos = w.clamp(min=0.0)
            neg = (-w).clamp(min=0.0)
            ps = float(pos.sum().item())
            ns = float(neg.sum().item())
            if ps > self.mlp_cap:
                pos.mul_(self.mlp_cap / ps)
            if ns > self.mlp_cap:
                neg.mul_(self.mlp_cap / ns)
            w.copy_(pos - neg)
            self.out.bias.clamp_(-0.15 * self.mlp_cap, 0.15 * self.mlp_cap)


@torch.no_grad()
def export_chunn008(model, path):
    """Fold factorized weights (role + shared + king_buckets) and export exact CHUNN008 binary."""
    path = Path(path)
    H = model.half_width
    B = model.king_buckets
    U1, U2 = model.l1_units, model.l2_units

    if model.factor_role:
        ft_sh = (model.ft_shared + model.ft_role[model.role_map]).detach().cpu().numpy()
    else:
        ft_sh = model.ft_shared.detach().cpu().numpy()
    ps_sh = model.psqt_shared.detach().cpu().numpy()
    if B > 1:
        rmap = model.role_map.detach().cpu().numpy()
        zmap = model.zone_map.detach().cpu().numpy()
        ft_kz = model.ft_bucket.detach().cpu().numpy()
        ps_kz = model.psqt_bucket.detach().cpu().numpy()
        ft_full = np.empty((B, BASE_FEATURES, H), dtype=np.float32)
        ps_full = np.empty((B, BASE_FEATURES), dtype=np.float32)
        for b in range(B):
            idx = (b * (2 * ROLE_COUNT + 1) + rmap) * 16 + zmap
            ft_full[b] = ft_sh + ft_kz[idx]
            ps_full[b] = ps_sh + ps_kz[idx]
        ft_full = ft_full.reshape(B * BASE_FEATURES, H)
        ps_full = ps_full.reshape(B * BASE_FEATURES)
    else:
        ft_full = ft_sh
        ps_full = ps_sh

    ft_w_q = np.clip(np.rint(ft_full * QA), -320, 320).astype('<i2')
    ft_b_q = np.clip(np.rint(model.ft_bias.detach().cpu().numpy() * QA), -512, 512).astype('<i2')
    ft_p_q = np.rint(ps_full * PSQT_SCALE).astype('<i4')

    l1_w_q = np.clip(np.rint(model.l1.weight.detach().cpu().numpy() * QW), -127, 127).astype('<i1')
    l1_b_q = np.rint(model.l1.bias.detach().cpu().numpy() * (128 * QW)).astype('<i4')
    l2_w_q = np.clip(np.rint(model.l2.weight.detach().cpu().numpy() * QW), -127, 127).astype('<i1')
    l2_b_q = np.rint(model.l2.bias.detach().cpu().numpy() * (128 * QW)).astype('<i4')
    out_w_q = np.clip(np.rint(model.out.weight.detach().cpu().numpy().reshape(-1) * QW), -32767, 32767).astype('<i2')
    out_b_q = np.rint(model.out.bias.detach().cpu().numpy().reshape(1) * (128 * QW)).astype('<i4')

    header = b'CHUNN008' + struct.pack('<8H', H, B, BASE_FEATURES, U1, U2, QA, QW, PSQT_SCALE)
    payload = (
        header
        + ft_w_q.tobytes()
        + ft_b_q.tobytes()
        + ft_p_q.tobytes()
        + l1_w_q.tobytes()
        + l1_b_q.tobytes()
        + l2_w_q.tobytes()
        + l2_b_q.tobytes()
        + out_w_q.tobytes()
        + out_b_q.tobytes()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(payload)
    tmp.replace(path)
    return len(payload)


def gather_batch_csr(feat_arr, off_arr, bkt_arr, idx, king_buckets):
    """Gather ragged CSR slices for indices `idx` into contiguous torch tensors."""
    starts = off_arr[idx]
    ends = off_arr[idx + 1]
    lens = ends - starts
    total = int(lens.sum())
    out_base = np.empty(total, dtype=np.int64)
    out_bkt = np.empty(total, dtype=np.int64) if king_buckets > 1 else None
    out_off = np.empty(len(idx), dtype=np.int64)
    cur = 0
    for i in range(len(idx)):
        out_off[i] = cur
        l = int(lens[i])
        s = int(starts[i])
        sl = feat_arr[s:s + l]
        out_base[cur:cur + l] = sl
        if king_buckets > 1:
            out_bkt[cur:cur + l] = int(bkt_arr[idx[i]])
        cur += l
    return (
        torch.from_numpy(out_base),
        torch.from_numpy(out_bkt) if king_buckets > 1 else None,
        torch.from_numpy(out_off),
    )


def eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, y, dev_idx, temp=TEMP, batch_size=2048):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(dev_idx), batch_size):
            bi = dev_idx[i:i + batch_size]
            sb, sk, so = gather_batch_csr(stm_f, stm_off, stm_b, bi, model.king_buckets)
            nb, nk, no = gather_batch_csr(nstm_f, nstm_off, nstm_b, bi, model.king_buckets)
            cp = model.forward_csr(sb, sk, so, nb, nk, no)
            preds.append(cp.numpy())
    cp_all = np.concatenate(preds)
    yt = y[dev_idx]
    prob = 1.0 / (1.0 + np.exp(-np.clip(cp_all / temp, -40, 40)))
    mae = float(np.abs(prob - yt).mean())
    bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(cp_all / temp), torch.from_numpy(yt)).item())
    return mae, bce, cp_all


def sibling_ranking_pass(model, enc_data, sib_data, seed, rank_epochs=3, rank_batch=128,
                         anchor_batch=512, rank_weight=0.04, rank_lr_scale=0.10, rank_scale=100.0,
                         temp=TEMP, lr=2e-3, lr_cp=0.8, wd=1e-4, wd_sq=3e-2, wd_l1=2e-2, wd_bucket=5e-2):
    """Fine-tune a trained DualNNUE jointly on sibling-ranking pairs + global BCE anchor leaves."""
    stm_f, stm_off, stm_b = enc_data['stm_f'], enc_data['stm_off'], enc_data['stm_b']
    nstm_f, nstm_off, nstm_b = enc_data['nstm_f'], enc_data['nstm_off'], enc_data['nstm_b']
    y_anc = enc_data['points_stm']
    is_dev = enc_data['is_dev']
    tr_idx = np.flatnonzero(~is_dev)
    dv_idx = np.flatnonzero(is_dev)

    s_stm_f, s_stm_off, s_stm_b = sib_data['stm_f'], sib_data['stm_off'], sib_data['stm_b']
    s_nstm_f, s_nstm_off, s_nstm_b = sib_data['nstm_f'], sib_data['nstm_off'], sib_data['nstm_b']
    s_signs = sib_data['signs'].astype(np.float32)       # (R, 3)
    s_ym = sib_data['y_mover'].astype(np.float32)        # (R, 3)
    s_act = sib_data['active'].astype(np.bool_)          # (R, 3)
    s_rw = sib_data['root_weight'].astype(np.float32)    # (R,)
    n_roots = len(s_rw)

    lr_r = lr * rank_lr_scale
    lr_cp_r = lr_cp * rank_lr_scale
    groups = [
        {'params': [model.ft_shared], 'lr': lr_r, 'weight_decay': wd_sq},
        {'params': [model.ft_bias, model.l1.bias, model.l2.weight, model.l2.bias], 'lr': lr_r, 'weight_decay': wd},
        {'params': [model.l1.weight], 'lr': lr_r, 'weight_decay': wd_l1},
        {'params': [model.psqt_shared, model.out.weight, model.out.bias], 'lr': lr_cp_r, 'weight_decay': 1e-5},
    ]
    if model.factor_role:
        groups.append({'params': [model.ft_role], 'lr': lr_r, 'weight_decay': wd})
    if model.king_buckets > 1:
        groups.append({'params': [model.ft_bucket], 'lr': lr_r * 0.7, 'weight_decay': wd_bucket})
        groups.append({'params': [model.psqt_bucket], 'lr': lr_cp_r * 0.3, 'weight_decay': wd_bucket})

    opt = torch.optim.AdamW(groups)
    steps_per_epoch = (n_roots + rank_batch - 1) // rank_batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rank_epochs * steps_per_epoch, eta_min=lr_r * 0.05)

    left = torch.tensor([0, 0, 1], dtype=torch.long)
    right = torch.tensor([1, 2, 2], dtype=torch.long)

    mae_pre, bce_pre, _ = eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, y_anc, dv_idx, temp=temp)
    print(f'[RANK-PASS s={seed}] pre | devMAE={100*mae_pre:.3f}pp devBCE={bce_pre:.5f} (roots={n_roots:,}, rw={rank_weight})', flush=True)

    for ep in range(1, rank_epochs + 1):
        model.train()
        rng = np.random.default_rng([seed, 9000 + ep])
        rperm = rng.permutation(n_roots)
        aperm = tr_idx[rng.permutation(len(tr_idx))]
        a_pos = 0
        sum_bce = sum_rank = 0.0
        n_b = 0
        t_ep = time.monotonic()
        for i in range(0, n_roots, rank_batch):
            rb = rperm[i:i + rank_batch]
            # 1) Global anchor batch (preserves calibration on 187k leaves)
            if a_pos + anchor_batch > len(aperm):
                aperm = tr_idx[rng.permutation(len(tr_idx))]
                a_pos = 0
            ab = aperm[a_pos:a_pos + anchor_batch]
            a_pos += anchor_batch
            sb, sk, so = gather_batch_csr(stm_f, stm_off, stm_b, ab, model.king_buckets)
            nb, nk, no = gather_batch_csr(nstm_f, nstm_off, nstm_b, ab, model.king_buckets)
            cp_a = model.forward_csr(sb, sk, so, nb, nk, no)
            loss_bce = F.binary_cross_entropy_with_logits(cp_a / temp, torch.from_numpy(y_anc[ab]))

            # 2) Sibling-ranking batch (3 children per root, backed up with exact sign (-1)^(1+pv_len))
            flat_idx = (rb[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
            ssb, ssk, sso = gather_batch_csr(s_stm_f, s_stm_off, s_stm_b, flat_idx, model.king_buckets)
            snb, snk, sno = gather_batch_csr(s_nstm_f, s_nstm_off, s_nstm_b, flat_idx, model.king_buckets)
            cp_s = model.forward_csr(ssb, ssk, sso, snb, snk, sno).reshape(len(rb), 3)
            cp_mov = torch.from_numpy(s_signs[rb]) * cp_s
            ym = torch.from_numpy(s_ym[rb])
            act = torch.from_numpy(s_act[rb])
            rw = torch.from_numpy(s_rw[rb]).unsqueeze(1)
            dy = ym[:, left] - ym[:, right]
            pw = (act[:, left] & act[:, right]).float() * (dy.abs() / 0.01).clamp(max=1.0) * (dy != 0).float() * rw
            rank = F.softplus(-dy.sign() * (cp_mov[:, left] - cp_mov[:, right]) / rank_scale)
            loss_rank = (rank * pw).sum() / pw.sum().clamp(min=1.0)

            loss = loss_bce + rank_weight * loss_rank
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.clamp_quant_bounds()
            sched.step()
            sum_bce += float(loss_bce.item())
            sum_rank += float(loss_rank.item())
            n_b += 1

        mae, bce, _ = eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, y_anc, dv_idx, temp=temp)
        print(f'[RANK-PASS s={seed}] ep {ep:02d} ({time.monotonic()-t_ep:.1f}s) '
              f'| trBCE={sum_bce/n_b:.5f} trRank={sum_rank/n_b:.4f} devMAE={100*mae:.3f}pp devBCE={bce:.5f}', flush=True)
    return 100.0 * mae, bce


def train_model(enc_data, half_width, king_buckets, seed, epochs=25, batch_size=1024,
                l1_units=16, l2_units=16, dropout=0.0, factor_role=False,
                temp=TEMP, psqt_anchor_cap=0.0, mlp_cap=0.0,
                lr=3e-3, lr_cp=1.5, wd=1e-4, wd_sq=None, wd_l1=None, wd_bucket=2e-3,
                sib_data=None, rank_epochs=0, rank_weight=0.04, rank_lr_scale=0.10, rank_scale=100.0,
                init_ckpt=None, save_ckpt=None, threads=16, out_path=None):
    torch.set_num_threads(threads)
    stm_f = enc_data['stm_f']
    stm_off = enc_data['stm_off']
    stm_b = enc_data['stm_b']
    nstm_f = enc_data['nstm_f']
    nstm_off = enc_data['nstm_off']
    nstm_b = enc_data['nstm_b']
    y = enc_data['points_stm']
    is_dev = enc_data['is_dev']

    tr_idx = np.flatnonzero(~is_dev)
    dv_idx = np.flatnonzero(is_dev)

    model = DualNNUE(
        half_width, king_buckets=king_buckets, l1_units=l1_units, l2_units=l2_units,
        dropout=dropout, factor_role=factor_role,
        psqt_anchor_cap=psqt_anchor_cap, mlp_cap=mlp_cap, seed=seed,
    )
    if init_ckpt:
        model.load_state_dict(torch.load(init_ckpt, map_location='cpu', weights_only=True))
    if wd_sq is None:
        wd_sq = wd
    if wd_l1 is None:
        wd_l1 = wd
    t0 = time.monotonic()
    best_mae = 1e9
    best_ep = 0

    if epochs > 0:
        groups = [
            {'params': [model.ft_shared], 'lr': lr, 'weight_decay': wd_sq},
            {'params': [model.ft_bias, model.l1.bias, model.l2.weight, model.l2.bias], 'lr': lr, 'weight_decay': wd},
            {'params': [model.l1.weight], 'lr': lr, 'weight_decay': wd_l1},
            {'params': [model.psqt_shared, model.out.weight, model.out.bias], 'lr': lr_cp, 'weight_decay': 1e-5},
        ]
        if factor_role:
            groups.append({'params': [model.ft_role], 'lr': lr, 'weight_decay': wd})
        if king_buckets > 1:
            groups.append({'params': [model.ft_bucket], 'lr': lr * 0.7, 'weight_decay': wd_bucket})
            groups.append({'params': [model.psqt_bucket], 'lr': lr_cp * 0.3, 'weight_decay': wd_bucket})

        opt = torch.optim.AdamW(groups)
        steps_per_epoch = (len(tr_idx) + batch_size - 1) // batch_size
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=lr * 0.03)

        best_state = None
        mae0, bce0, _ = eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, y, dv_idx, temp=temp)
        print(f'[H={half_width:3d} B={king_buckets:2d} s={seed}] ep 00 | devMAE={100*mae0:.3f}pp devBCE={bce0:.5f}', flush=True)

        for ep in range(1, epochs + 1):
            model.train()
            rng = np.random.default_rng([seed, ep])
            perm = tr_idx[rng.permutation(len(tr_idx))]
            ep_loss = 0.0
            n_b = 0
            t_ep = time.monotonic()
            for i in range(0, len(perm), batch_size):
                bi = perm[i:i + batch_size]
                sb, sk, so = gather_batch_csr(stm_f, stm_off, stm_b, bi, king_buckets)
                nb, nk, no = gather_batch_csr(nstm_f, nstm_off, nstm_b, bi, king_buckets)
                yt = torch.from_numpy(y[bi])
                cp = model.forward_csr(sb, sk, so, nb, nk, no)
                loss = F.binary_cross_entropy_with_logits(cp / temp, yt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                model.clamp_quant_bounds()
                sched.step()
                ep_loss += float(loss.item())
                n_b += 1
            mae, bce, _ = eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, y, dv_idx, temp=temp)
            if mae < best_mae:
                best_mae = mae
                best_ep = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep in (1, 2, 5, 10, 15, 20, epochs) or ep == best_ep:
                print(f'[H={half_width:3d} B={king_buckets:2d} s={seed}] ep {ep:02d} ({time.monotonic()-t_ep:.1f}s) '
                      f'| trBCE={ep_loss/n_b:.5f} devMAE={100*mae:.3f}pp devBCE={bce:.5f} {"*" if ep==best_ep else ""}', flush=True)
        model.load_state_dict(best_state)
        if save_ckpt:
            Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_ckpt)

    rank_mae_pp = None
    if sib_data is not None and rank_epochs > 0:
        rank_mae_pp, _ = sibling_ranking_pass(
            model, enc_data, sib_data, seed=seed, rank_epochs=rank_epochs,
            rank_weight=rank_weight, rank_lr_scale=rank_lr_scale, rank_scale=rank_scale,
            temp=temp, lr=lr, lr_cp=lr_cp, wd=wd, wd_sq=wd_sq, wd_l1=wd_l1, wd_bucket=wd_bucket,
        )

    nbytes = export_chunn008(model, out_path) if out_path else 0
    return dict(
        half_width=half_width, width=2 * half_width, king_buckets=king_buckets, seed=seed,
        best_epoch=best_ep, best_dev_mae_pp=100.0 * best_mae if epochs > 0 else None,
        post_rank_dev_mae_pp=rank_mae_pp,
        fit_seconds=time.monotonic() - t0, bytes=nbytes,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True, help='dataset.npz from datagen_selfplay.py or distill_az.py')
    p.add_argument('--cache', type=Path, default=None, help='dual CSR cache path (default: <dataset>_encoded.npz)')
    p.add_argument('--out', type=Path, required=True, help='output .nnue file path')
    p.add_argument('--half-width', type=int, choices=(8, 32, 128, 512), default=512)
    p.add_argument('--king-buckets', type=int, choices=(1, 16), default=16)
    p.add_argument('--seed', type=int, default=8428000)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--l1', type=int, default=16)
    p.add_argument('--l2', type=int, default=16)
    p.add_argument('--dropout', type=float, default=0.15)
    p.add_argument('--no-factor-role', action='store_true', help='disable shared role+square factorization')
    p.add_argument('--temp', type=float, default=1250.0)
    p.add_argument('--psqt-anchor-cap', type=float, default=150.0)
    p.add_argument('--mlp-cap', type=float, default=1000.0)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--lr-cp', type=float, default=0.8)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--wd-sq', type=float, default=3e-2)
    p.add_argument('--wd-l1', type=float, default=2e-2)
    p.add_argument('--wd-bucket', type=float, default=5e-2)
    p.add_argument('--sibling-npz', type=Path, help='optional pre-encoded QDepth=6 sibling npz for ranking pass')
    p.add_argument('--rank-epochs', type=int, default=0)
    p.add_argument('--rank-weight', type=float, default=0.04)
    p.add_argument('--rank-lr-scale', type=float, default=0.10)
    p.add_argument('--rank-scale', type=float, default=100.0)
    p.add_argument('--init-ckpt', type=Path)
    p.add_argument('--save-ckpt', type=Path)
    p.add_argument('--threads', type=int, default=min(16, os.cpu_count() or 4))
    p.add_argument('--engine', type=Path, help='optional C++ engine (e.g. ./chustockfish) to verify 0-cp parity')
    args = p.parse_args()

    cache_path = args.cache or args.dataset.with_name(args.dataset.stem + '_encoded.npz')
    enc = build_or_load_encoded(args.dataset, cache_path)
    sib = np.load(args.sibling_npz, allow_pickle=False) if args.sibling_npz else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    info = train_model(
        enc, half_width=args.half_width, king_buckets=args.king_buckets,
        seed=args.seed, epochs=args.epochs, batch_size=args.batch,
        l1_units=args.l1, l2_units=args.l2, dropout=args.dropout,
        factor_role=not args.no_factor_role, temp=args.temp,
        psqt_anchor_cap=args.psqt_anchor_cap, mlp_cap=args.mlp_cap,
        lr=args.lr, lr_cp=args.lr_cp,
        wd=args.wd, wd_sq=args.wd_sq, wd_l1=args.wd_l1, wd_bucket=args.wd_bucket,
        sib_data=sib, rank_epochs=args.rank_epochs, rank_weight=args.rank_weight,
        rank_lr_scale=args.rank_lr_scale, rank_scale=args.rank_scale,
        init_ckpt=args.init_ckpt, save_ckpt=args.save_ckpt,
        threads=args.threads, out_path=args.out,
    )
    if args.engine:
        subprocess.run([sys.executable, str(ROOT / 'tests/ab_export_test.py'), str(args.out), '--engine', str(args.engine.resolve())], check=True)
    print('EXPORTED:', json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    main()
