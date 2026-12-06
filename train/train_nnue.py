"""Train and export CHUNN008/CHUNN009 two-perspective SCReLU + Anti-Goodhart PSQT NNUEs.

Supports:
  - CHUNN008 (layer_stacks=1): 2*H -> L1 -> L2 -> 1 + anchored PSQT
  - CHUNN009 (layer_stacks=4|8): 4 or 8 phase-bucketed output MLP layer stacks
    indexed by total piece count: clamp((total_pieces - 1) * S // 92, 0, S - 1),
    trained factorized (shared + stack delta) and folded cleanly at export.
  - 16 spatial 3x3 King-zone buckets trained factorized (king_bucket x role x zone)
    and folded cleanly into flat 16 * 11,376 tables at export.
  - Anti-Goodhart PSQT: fixed material baseline + bounded role-only adjustments
    (psqt_role, zero square-shuffling exploit) + tiny strongly regularized square
    residuals (psqt_sq), preventing alpha-beta from farming fake PSQT bonuses.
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
PIECE_FEATURES = 2 * ROLE_COUNT * SQUARES           # 11,232
BASE_FEATURES = PIECE_FEATURES + SQUARES            # 11,376
QA = 256
QW = 64
PSQT_SCALE = 256
TEMP = 1250.0

MATERIAL = [
    100, 320, 140, 360, 520, 550, 240, 310, 310, 330, 400, 480, 630, 820, 860, 1020,
    480, 450, 3200, 2100, 1550, 400, 740, 450, 750, 950, 1050, 520, 550, 630, 650,
    820, 860, 1020, 1360, 1470, 2100, 1550, 3200,
]


def init_psqt_shared():
    """Initialize base PSQT (in half-cp) so psqt[stm] - psqt[nstm] == signedValue(advance=2)."""
    w = np.zeros(BASE_FEATURES, dtype=np.float32)
    for role in range(ROLE_COUNT):
        mat = MATERIAL[role]
        royal = role in (18, 38)
        for osq in range(SQUARES):
            y = osq // 12
            prog_f = 11 - y
            val_f = 0.0 if (role in (0, 1) and prog_f == 11) else float(mat + (0 if royal else 2 * prog_f))
            w[role * SQUARES + osq] = 0.5 * val_f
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
            fl.append(PIECE_FEATURES + osq)
    return feats_by_p[stm], feats_by_p[1 - stm], buckets[stm], buckets[1 - stm]


def piece_counts_from_csr(stm_f, stm_off):
    """Exact board piece count for each CSR row (handles optional trailing lion-flag feature)."""
    lens = (stm_off[1:] - stm_off[:-1]).astype(np.int32)
    ends = stm_off[1:] - 1
    has_flag = (lens > 0) & (stm_f[np.maximum(ends, 0)] >= PIECE_FEATURES)
    return (lens - has_flag.astype(np.int32)).astype(np.int32)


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
    sample_w = d['sample_weight'].astype(np.float32) if 'sample_weight' in d.files else np.ones(len(sfens), dtype=np.float32)
    np.savez(
        cache_npz,
        stm_f=stm_f, nstm_f=nstm_f, stm_off=stm_off, nstm_off=nstm_off,
        stm_b=stm_b, nstm_b=nstm_b,
        points_stm=d['points_stm'].astype(np.float32),
        is_dev=d['is_dev'].astype(np.bool_),
        sample_weight=sample_w,
    )
    print(f'Encoded {len(sfens):,} dual positions ({len(stm_f):,} active feats) in {time.monotonic()-t0:.1f}s', flush=True)
    return np.load(cache_npz, allow_pickle=False)


class DualNNUE(nn.Module):
    def __init__(self, half_width, king_buckets=16, layer_stacks=8, l1_units=32, l2_units=32,
                 dropout=0.15, factor_role=True, psqt_role_cap=40.0, psqt_sq_cap=8.0,
                 mlp_cap=950.0, seed=8428000):
        super().__init__()
        self.half_width = half_width
        self.king_buckets = king_buckets
        self.layer_stacks = layer_stacks
        self.l1_units = l1_units
        self.l2_units = l2_units
        self.dropout = dropout
        self.factor_role = factor_role
        self.psqt_role_cap = psqt_role_cap
        self.psqt_sq_cap = psqt_sq_cap
        self.mlp_cap = mlp_cap

        g = torch.Generator().manual_seed(seed)
        rmap = np.empty(BASE_FEATURES, dtype=np.int64)
        zmap = np.empty(BASE_FEATURES, dtype=np.int64)
        for side in (0, 1):
            for r in range(ROLE_COUNT):
                off = side * ROLE_COUNT * SQUARES + r * SQUARES
                rmap[off:off + SQUARES] = side * ROLE_COUNT + r
        rmap[PIECE_FEATURES:] = 2 * ROLE_COUNT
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

        # Anti-Goodhart PSQT: frozen material baseline + role-only adjustment + tiny regularized square delta.
        self.register_buffer('psqt_init', torch.from_numpy(init_psqt_shared()))
        self.psqt_role = nn.Parameter(torch.zeros(2 * ROLE_COUNT + 1))
        self.psqt_sq = nn.Parameter(torch.zeros(BASE_FEATURES))

        if king_buckets > 1:
            kz_rows = king_buckets * (2 * ROLE_COUNT + 1) * 16
            self.ft_bucket = nn.Parameter(torch.zeros((kz_rows, half_width)))
        else:
            self.ft_bucket = None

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
            self.out.weight.normal_(0.0, 20.0, generator=g)
            self.out.bias.zero_()

        if layer_stacks > 1:
            self.l1_stack_w = nn.Parameter(torch.zeros((layer_stacks, l1_units, 2 * half_width)))
            self.l1_stack_b = nn.Parameter(torch.zeros((layer_stacks, l1_units)))
            self.l2_stack_w = nn.Parameter(torch.zeros((layer_stacks, l2_units, l1_units)))
            self.l2_stack_b = nn.Parameter(torch.zeros((layer_stacks, l2_units)))
            self.out_stack_w = nn.Parameter(torch.zeros((layer_stacks, 1, l2_units)))
            self.out_stack_b = nn.Parameter(torch.zeros((layer_stacks, 1)))
        else:
            self.l1_stack_w = self.l1_stack_b = None
            self.l2_stack_w = self.l2_stack_b = None
            self.out_stack_w = self.out_stack_b = None

    def psqt_table_1d(self):
        return self.psqt_init + self.psqt_role[self.role_map] + self.psqt_sq

    def forward_csr(self, stm_base, stm_bkt, stm_off, nstm_base, nstm_bkt, nstm_off, stack_idx=None):
        acc_s = F.embedding_bag(stm_base, self.ft_shared, stm_off, mode='sum') + self.ft_bias
        acc_n = F.embedding_bag(nstm_base, self.ft_shared, nstm_off, mode='sum') + self.ft_bias
        if self.factor_role:
            acc_s = acc_s + F.embedding_bag(self.role_map[stm_base], self.ft_role, stm_off, mode='sum')
            acc_n = acc_n + F.embedding_bag(self.role_map[nstm_base], self.ft_role, nstm_off, mode='sum')

        psqt_w = self.psqt_table_1d().unsqueeze(1)
        psqt_s = F.embedding_bag(stm_base, psqt_w, stm_off, mode='sum').squeeze(1)
        psqt_n = F.embedding_bag(nstm_base, psqt_w, nstm_off, mode='sum').squeeze(1)

        if self.king_buckets > 1:
            kz_s = (stm_bkt * (2 * ROLE_COUNT + 1) + self.role_map[stm_base]) * 16 + self.zone_map[stm_base]
            kz_n = (nstm_bkt * (2 * ROLE_COUNT + 1) + self.role_map[nstm_base]) * 16 + self.zone_map[nstm_base]
            acc_s = acc_s + F.embedding_bag(kz_s, self.ft_bucket, stm_off, mode='sum')
            acc_n = acc_n + F.embedding_bag(kz_n, self.ft_bucket, nstm_off, mode='sum')

        a0 = torch.cat([acc_s.clamp(0.0, 1.0).square(), acc_n.clamp(0.0, 1.0).square()], dim=1)
        if self.dropout > 0.0 and self.training:
            a0 = F.dropout(a0, p=self.dropout, training=True)

        if self.layer_stacks <= 1:
            a1 = self.l1(a0).clamp(0.0, 1.0)
            a2 = self.l2(a1).clamp(0.0, 1.0)
            mlp_cp = self.out(a2).squeeze(1)
        else:
            assert stack_idx is not None
            z1 = self.l1(a0)
            for s_id in range(self.layer_stacks):
                mask = (stack_idx == s_id)
                if mask.any():
                    z1[mask] = z1[mask] + F.linear(a0[mask], self.l1_stack_w[s_id], self.l1_stack_b[s_id])
            a1 = z1.clamp(0.0, 1.0)
            z2 = self.l2(a1)
            for s_id in range(self.layer_stacks):
                mask = (stack_idx == s_id)
                if mask.any():
                    z2[mask] = z2[mask] + F.linear(a1[mask], self.l2_stack_w[s_id], self.l2_stack_b[s_id])
            a2 = z2.clamp(0.0, 1.0)
            out_v = self.out(a2).squeeze(1)
            for s_id in range(self.layer_stacks):
                mask = (stack_idx == s_id)
                if mask.any():
                    out_v[mask] = out_v[mask] + F.linear(a2[mask], self.out_stack_w[s_id], self.out_stack_b[s_id]).squeeze(1)
            mlp_cp = out_v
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

        # Anti-Goodhart PSQT bounds.
        if self.psqt_role_cap >= 0.0:
            self.psqt_role.clamp_(-self.psqt_role_cap, self.psqt_role_cap)
        if self.psqt_sq_cap >= 0.0:
            self.psqt_sq.clamp_(-self.psqt_sq_cap, self.psqt_sq_cap)

        def cap_vec(w, limit):
            pos = w.clamp(min=0.0)
            neg = (-w).clamp(min=0.0)
            ps, ns = float(pos.sum().item()), float(neg.sum().item())
            if ps > limit:
                pos.mul_(limit / ps)
            if ns > limit:
                neg.mul_(limit / ns)
            w.copy_(pos - neg)

        if self.layer_stacks <= 1:
            self.l1.weight.clamp_(-127.0 / QW, 127.0 / QW)
            self.l2.weight.clamp_(-127.0 / QW, 127.0 / QW)
            self.out.weight.clamp_(-511.0, 511.0)
            if self.mlp_cap > 0.0:
                cap_vec(self.out.weight.view(-1), self.mlp_cap)
                self.out.bias.clamp_(-0.15 * self.mlp_cap, 0.15 * self.mlp_cap)
        else:
            self.l1.weight.clamp_(-1.25, 1.25)
            self.l1_stack_w.clamp_(-0.73, 0.73)  # |sum| <= 1.98 < 127/64
            self.l2.weight.clamp_(-1.25, 1.25)
            self.l2_stack_w.clamp_(-0.73, 0.73)
            self.out.weight.clamp_(-340.0, 340.0)
            self.out_stack_w.clamp_(-170.0, 170.0)
            if self.mlp_cap > 0.0:
                cap_vec(self.out.weight.view(-1), 0.70 * self.mlp_cap)
                self.out.bias.clamp_(-0.10 * self.mlp_cap, 0.10 * self.mlp_cap)
                for s_id in range(self.layer_stacks):
                    cap_vec(self.out_stack_w[s_id].view(-1), 0.30 * self.mlp_cap)
                    self.out_stack_b[s_id].clamp_(-0.08 * self.mlp_cap, 0.08 * self.mlp_cap)


@torch.no_grad()
def export_chunn(model, path):
    """Fold factorized weights and export exact CHUNN008 (S=1) or CHUNN009 (S>1) binary."""
    path = Path(path)
    H = model.half_width
    B = model.king_buckets
    S = model.layer_stacks
    U1, U2 = model.l1_units, model.l2_units

    if model.factor_role:
        ft_sh = (model.ft_shared + model.ft_role[model.role_map]).detach().cpu().numpy()
    else:
        ft_sh = model.ft_shared.detach().cpu().numpy()
    ps_sh = model.psqt_table_1d().detach().cpu().numpy()

    if B > 1:
        rmap = model.role_map.detach().cpu().numpy()
        zmap = model.zone_map.detach().cpu().numpy()
        ft_kz = model.ft_bucket.detach().cpu().numpy()
        ft_full = np.empty((B, BASE_FEATURES, H), dtype=np.float32)
        ps_full = np.empty((B, BASE_FEATURES), dtype=np.float32)
        for b in range(B):
            idx = (b * (2 * ROLE_COUNT + 1) + rmap) * 16 + zmap
            ft_full[b] = ft_sh + ft_kz[idx]
            ps_full[b] = ps_sh
        ft_full = ft_full.reshape(B * BASE_FEATURES, H)
        ps_full = ps_full.reshape(B * BASE_FEATURES)
    else:
        ft_full = ft_sh
        ps_full = ps_sh

    ft_w_q = np.clip(np.rint(ft_full * QA), -320, 320).astype('<i2')
    ft_b_q = np.clip(np.rint(model.ft_bias.detach().cpu().numpy() * QA), -512, 512).astype('<i2')
    ft_p_q = np.rint(ps_full * PSQT_SCALE).astype('<i4')

    if S == 1:
        header = b'CHUNN008' + struct.pack('<8H', H, B, BASE_FEATURES, U1, U2, QA, QW, PSQT_SCALE)
    else:
        header = b'CHUNN009' + struct.pack('<9H', H, B, BASE_FEATURES, U1, U2, S, QA, QW, PSQT_SCALE)

    chunks = [header, ft_w_q.tobytes(), ft_b_q.tobytes(), ft_p_q.tobytes()]
    l1w_base = model.l1.weight.detach().cpu().numpy()
    l1b_base = model.l1.bias.detach().cpu().numpy()
    l2w_base = model.l2.weight.detach().cpu().numpy()
    l2b_base = model.l2.bias.detach().cpu().numpy()
    ow_base = model.out.weight.detach().cpu().numpy().reshape(-1)
    ob_base = model.out.bias.detach().cpu().numpy().reshape(1)

    for s_id in range(S):
        if S > 1:
            l1w = l1w_base + model.l1_stack_w[s_id].detach().cpu().numpy()
            l1b = l1b_base + model.l1_stack_b[s_id].detach().cpu().numpy()
            l2w = l2w_base + model.l2_stack_w[s_id].detach().cpu().numpy()
            l2b = l2b_base + model.l2_stack_b[s_id].detach().cpu().numpy()
            ow = ow_base + model.out_stack_w[s_id].detach().cpu().numpy().reshape(-1)
            ob = ob_base + model.out_stack_b[s_id].detach().cpu().numpy().reshape(1)
        else:
            l1w, l1b, l2w, l2b, ow, ob = l1w_base, l1b_base, l2w_base, l2b_base, ow_base, ob_base
        chunks.append(np.clip(np.rint(l1w * QW), -127, 127).astype('<i1').tobytes())
        chunks.append(np.rint(l1b * (128 * QW)).astype('<i4').tobytes())
        chunks.append(np.clip(np.rint(l2w * QW), -127, 127).astype('<i1').tobytes())
        chunks.append(np.rint(l2b * (128 * QW)).astype('<i4').tobytes())
        chunks.append(np.clip(np.rint(ow * QW), -32767, 32767).astype('<i2').tobytes())
        chunks.append(np.rint(ob * (128 * QW)).astype('<i4').tobytes())

    payload = b''.join(chunks)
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
        out_base[cur:cur + l] = feat_arr[s:s + l]
        if king_buckets > 1:
            out_bkt[cur:cur + l] = int(bkt_arr[idx[i]])
        cur += l
    return (
        torch.from_numpy(out_base),
        torch.from_numpy(out_bkt) if king_buckets > 1 else None,
        torch.from_numpy(out_off),
    )


def stacks_for_idx(pc_arr, idx, layer_stacks):
    if layer_stacks <= 1:
        return None
    st = np.clip((pc_arr[idx] - 1) * layer_stacks // 92, 0, layer_stacks - 1).astype(np.int64)
    return torch.from_numpy(st)


def eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, pc_arr, y, dev_idx, temp=TEMP, batch_size=2048):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(dev_idx), batch_size):
            bi = dev_idx[i:i + batch_size]
            sb, sk, so = gather_batch_csr(stm_f, stm_off, stm_b, bi, model.king_buckets)
            nb, nk, no = gather_batch_csr(nstm_f, nstm_off, nstm_b, bi, model.king_buckets)
            st = stacks_for_idx(pc_arr, bi, model.layer_stacks)
            cp = model.forward_csr(sb, sk, so, nb, nk, no, st)
            preds.append(cp.numpy())
    cp_all = np.concatenate(preds)
    yt = y[dev_idx]
    prob = 1.0 / (1.0 + np.exp(-np.clip(cp_all / temp, -40, 40)))
    mae = float(np.abs(prob - yt).mean())
    bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(cp_all / temp), torch.from_numpy(yt)).item())
    return mae, bce, cp_all


def make_param_groups(model, lr, lr_cp, wd, wd_sq, wd_l1, wd_bucket, wd_psqt_sq=0.25, wd_stack=5e-2):
    groups = [
        {'params': [model.ft_shared], 'lr': lr, 'weight_decay': wd_sq},
        {'params': [model.ft_bias, model.l1.bias, model.l2.weight, model.l2.bias], 'lr': lr, 'weight_decay': wd},
        {'params': [model.l1.weight], 'lr': lr, 'weight_decay': wd_l1},
        {'params': [model.out.weight, model.out.bias], 'lr': lr_cp, 'weight_decay': 1e-4},
        {'params': [model.psqt_role], 'lr': lr_cp * 0.5, 'weight_decay': 1e-2},
        {'params': [model.psqt_sq], 'lr': lr_cp * 0.15, 'weight_decay': wd_psqt_sq},
    ]
    if model.factor_role:
        groups.append({'params': [model.ft_role], 'lr': lr, 'weight_decay': wd})
    if model.king_buckets > 1:
        groups.append({'params': [model.ft_bucket], 'lr': lr * 0.7, 'weight_decay': wd_bucket})
    if model.layer_stacks > 1:
        groups.append({'params': [model.l1_stack_w, model.l2_stack_w], 'lr': lr * 0.6, 'weight_decay': wd_stack})
        groups.append({'params': [model.l1_stack_b, model.l2_stack_b], 'lr': lr * 0.6, 'weight_decay': wd})
        groups.append({'params': [model.out_stack_w, model.out_stack_b], 'lr': lr_cp * 0.4, 'weight_decay': 1e-2})
    return groups


def sibling_ranking_pass(model, enc_data, sib_data, seed, rank_epochs=3, rank_batch=128,
                         anchor_batch=512, rank_weight=0.04, rank_lr_scale=0.10, rank_scale=100.0,
                         temp=TEMP, lr=2e-3, lr_cp=0.8, wd=1e-4, wd_sq=3e-2, wd_l1=2e-2,
                         wd_bucket=5e-2, wd_psqt_sq=0.25, wd_stack=5e-2):
    """Fine-tune a trained DualNNUE jointly on sibling-ranking pairs + global BCE anchor leaves."""
    stm_f, stm_off, stm_b = enc_data['stm_f'], enc_data['stm_off'], enc_data['stm_b']
    nstm_f, nstm_off, nstm_b = enc_data['nstm_f'], enc_data['nstm_off'], enc_data['nstm_b']
    pc_anc = piece_counts_from_csr(stm_f, stm_off)
    y_anc = enc_data['points_stm']
    w_anc = enc_data['sample_weight'] if 'sample_weight' in enc_data.files else np.ones(len(y_anc), dtype=np.float32)
    is_dev = enc_data['is_dev']
    tr_idx = np.flatnonzero(~is_dev)
    dv_idx = np.flatnonzero(is_dev)

    s_stm_f, s_stm_off, s_stm_b = sib_data['stm_f'], sib_data['stm_off'], sib_data['stm_b']
    s_nstm_f, s_nstm_off, s_nstm_b = sib_data['nstm_f'], sib_data['nstm_off'], sib_data['nstm_b']
    s_pc = piece_counts_from_csr(s_stm_f, s_stm_off)
    s_signs = sib_data['signs'].astype(np.float32)
    s_ym = sib_data['y_mover'].astype(np.float32)
    s_act = sib_data['active'].astype(np.bool_)
    s_rw = sib_data['root_weight'].astype(np.float32)
    n_roots = len(s_rw)

    groups = make_param_groups(
        model, lr * rank_lr_scale, lr_cp * rank_lr_scale,
        wd, wd_sq, wd_l1, wd_bucket, wd_psqt_sq=wd_psqt_sq, wd_stack=wd_stack,
    )
    opt = torch.optim.AdamW(groups)
    steps_per_epoch = (n_roots + rank_batch - 1) // rank_batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rank_epochs * steps_per_epoch, eta_min=lr * rank_lr_scale * 0.05)

    left = torch.tensor([0, 0, 1], dtype=torch.long)
    right = torch.tensor([1, 2, 2], dtype=torch.long)

    mae_pre, bce_pre, _ = eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, pc_anc, y_anc, dv_idx, temp=temp)
    print(f'[RANK-PASS s={seed}] pre | devMAE={100*mae_pre:.3f}pp devBCE={bce_pre:.5f} (roots={n_roots:,}, rw={rank_weight})', flush=True)

    mae, bce = mae_pre, bce_pre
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
            if a_pos + anchor_batch > len(aperm):
                aperm = tr_idx[rng.permutation(len(tr_idx))]
                a_pos = 0
            ab = aperm[a_pos:a_pos + anchor_batch]
            a_pos += anchor_batch
            sb, sk, so = gather_batch_csr(stm_f, stm_off, stm_b, ab, model.king_buckets)
            nb, nk, no = gather_batch_csr(nstm_f, nstm_off, nstm_b, ab, model.king_buckets)
            st_a = stacks_for_idx(pc_anc, ab, model.layer_stacks)
            cp_a = model.forward_csr(sb, sk, so, nb, nk, no, st_a)
            wt_a = torch.from_numpy(w_anc[ab])
            loss_bce_vec = F.binary_cross_entropy_with_logits(cp_a / temp, torch.from_numpy(y_anc[ab]), reduction='none')
            loss_bce = (loss_bce_vec * wt_a).sum() / wt_a.sum().clamp(min=1e-6)

            flat_idx = (rb[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
            ssb, ssk, sso = gather_batch_csr(s_stm_f, s_stm_off, s_stm_b, flat_idx, model.king_buckets)
            snb, snk, sno = gather_batch_csr(s_nstm_f, s_nstm_off, s_nstm_b, flat_idx, model.king_buckets)
            st_s = stacks_for_idx(s_pc, flat_idx, model.layer_stacks)
            cp_s = model.forward_csr(ssb, ssk, sso, snb, snk, sno, st_s).reshape(len(rb), 3)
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

        mae, bce, _ = eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, pc_anc, y_anc, dv_idx, temp=temp)
        print(f'[RANK-PASS s={seed}] ep {ep:02d} ({time.monotonic()-t_ep:.1f}s) '
              f'| trBCE={sum_bce/n_b:.5f} trRank={sum_rank/n_b:.4f} devMAE={100*mae:.3f}pp devBCE={bce:.5f}', flush=True)
    return 100.0 * mae, bce


def train_model(enc_data, half_width, king_buckets, layer_stacks, seed, epochs=20, batch_size=1024,
                l1_units=32, l2_units=32, dropout=0.15, factor_role=True,
                temp=TEMP, psqt_role_cap=40.0, psqt_sq_cap=8.0, mlp_cap=950.0,
                lr=2e-3, lr_cp=0.8, wd=1e-4, wd_sq=3e-2, wd_l1=2e-2, wd_bucket=5e-2,
                wd_psqt_sq=0.25, wd_stack=5e-2,
                sib_data=None, rank_epochs=0, rank_weight=0.04, rank_lr_scale=0.10, rank_scale=100.0,
                init_ckpt=None, save_ckpt=None, threads=16, out_path=None):
    torch.set_num_threads(threads)
    stm_f, stm_off, stm_b = enc_data['stm_f'], enc_data['stm_off'], enc_data['stm_b']
    nstm_f, nstm_off, nstm_b = enc_data['nstm_f'], enc_data['nstm_off'], enc_data['nstm_b']
    pc_arr = piece_counts_from_csr(stm_f, stm_off)
    y = enc_data['points_stm']
    w_all = enc_data['sample_weight'] if 'sample_weight' in enc_data.files else np.ones(len(y), dtype=np.float32)
    is_dev = enc_data['is_dev']

    tr_idx = np.flatnonzero(~is_dev)
    dv_idx = np.flatnonzero(is_dev)

    model = DualNNUE(
        half_width, king_buckets=king_buckets, layer_stacks=layer_stacks,
        l1_units=l1_units, l2_units=l2_units, dropout=dropout, factor_role=factor_role,
        psqt_role_cap=psqt_role_cap, psqt_sq_cap=psqt_sq_cap, mlp_cap=mlp_cap, seed=seed,
    )
    if init_ckpt:
        model.load_state_dict(torch.load(init_ckpt, map_location='cpu', weights_only=True))

    t0 = time.monotonic()
    best_mae = 1e9
    best_ep = 0

    if epochs > 0:
        groups = make_param_groups(model, lr, lr_cp, wd, wd_sq, wd_l1, wd_bucket,
                                   wd_psqt_sq=wd_psqt_sq, wd_stack=wd_stack)
        opt = torch.optim.AdamW(groups)
        steps_per_epoch = (len(tr_idx) + batch_size - 1) // batch_size
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=lr * 0.03)

        best_state = None
        mae0, bce0, _ = eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, pc_arr, y, dv_idx, temp=temp)
        print(f'[H={half_width:3d} B={king_buckets:2d} S={layer_stacks} L={l1_units}x{l2_units} s={seed}] ep 00 | devMAE={100*mae0:.3f}pp devBCE={bce0:.5f}', flush=True)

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
                st = stacks_for_idx(pc_arr, bi, layer_stacks)
                yt = torch.from_numpy(y[bi])
                wt = torch.from_numpy(w_all[bi])
                cp = model.forward_csr(sb, sk, so, nb, nk, no, st)
                loss_vec = F.binary_cross_entropy_with_logits(cp / temp, yt, reduction='none')
                loss = (loss_vec * wt).sum() / wt.sum().clamp(min=1e-6)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                model.clamp_quant_bounds()
                sched.step()
                ep_loss += float(loss.item())
                n_b += 1
            mae, bce, _ = eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, pc_arr, y, dv_idx, temp=temp)
            if mae < best_mae:
                best_mae = mae
                best_ep = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep in (1, 2, 5, 10, 15, 20, epochs) or ep == best_ep:
                p_role_max = float(model.psqt_role.abs().max().item()) * 2.0
                p_sq_max = float(model.psqt_sq.abs().max().item()) * 2.0
                print(f'[H={half_width:3d} B={king_buckets:2d} S={layer_stacks} s={seed}] ep {ep:02d} ({time.monotonic()-t_ep:.1f}s) '
                      f'| trBCE={ep_loss/n_b:.5f} devMAE={100*mae:.3f}pp devBCE={bce:.5f} '
                      f'| psqt_max(role={p_role_max:.0f} sq={p_sq_max:.1f}cp) {"*" if ep==best_ep else ""}', flush=True)
        model.load_state_dict(best_state)
        if save_ckpt:
            Path(save_ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_ckpt)

    rank_mae_pp = None
    if sib_data is not None and rank_epochs > 0:
        rank_mae_pp, _ = sibling_ranking_pass(
            model, enc_data, sib_data, seed=seed, rank_epochs=rank_epochs,
            rank_weight=rank_weight, rank_lr_scale=rank_lr_scale, rank_scale=rank_scale,
            temp=temp, lr=lr, lr_cp=lr_cp, wd=wd, wd_sq=wd_sq, wd_l1=wd_l1,
            wd_bucket=wd_bucket, wd_psqt_sq=wd_psqt_sq, wd_stack=wd_stack,
        )

    nbytes = export_chunn(model, out_path) if out_path else 0
    return dict(
        format='CHUNN009' if layer_stacks > 1 else 'CHUNN008',
        half_width=half_width, width=2 * half_width, king_buckets=king_buckets,
        layer_stacks=layer_stacks, l1=l1_units, l2=l2_units, seed=seed,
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
    p.add_argument('--layer-stacks', type=int, choices=(1, 4, 8), default=8)
    p.add_argument('--seed', type=int, default=9428000)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--l1', type=int, default=32)
    p.add_argument('--l2', type=int, default=32)
    p.add_argument('--dropout', type=float, default=0.15)
    p.add_argument('--no-factor-role', action='store_true')
    p.add_argument('--temp', type=float, default=1250.0)
    p.add_argument('--psqt-role-cap', type=float, default=40.0, help='max role material shift in half-cp (x2 = full cp)')
    p.add_argument('--psqt-sq-cap', type=float, default=8.0, help='max square residual in half-cp (x2 = full cp)')
    p.add_argument('--mlp-cap', type=float, default=950.0)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--lr-cp', type=float, default=0.8)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--wd-sq', type=float, default=3e-2)
    p.add_argument('--wd-l1', type=float, default=2e-2)
    p.add_argument('--wd-bucket', type=float, default=5e-2)
    p.add_argument('--wd-psqt-sq', type=float, default=0.25)
    p.add_argument('--wd-stack', type=float, default=5e-2)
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
        layer_stacks=args.layer_stacks, seed=args.seed, epochs=args.epochs, batch_size=args.batch,
        l1_units=args.l1, l2_units=args.l2, dropout=args.dropout,
        factor_role=not args.no_factor_role, temp=args.temp,
        psqt_role_cap=args.psqt_role_cap, psqt_sq_cap=args.psqt_sq_cap, mlp_cap=args.mlp_cap,
        lr=args.lr, lr_cp=args.lr_cp,
        wd=args.wd, wd_sq=args.wd_sq, wd_l1=args.wd_l1, wd_bucket=args.wd_bucket,
        wd_psqt_sq=args.wd_psqt_sq, wd_stack=args.wd_stack,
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
