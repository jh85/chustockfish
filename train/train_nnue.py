"""Train and export CHUNN008/009/010 two-perspective SCReLU + Anti-Goodhart PSQT NNUEs.

Supports:
  - CHUNN008 (layer_stacks=1): 2*H -> L1 -> L2 -> 1 + anchored PSQT
  - CHUNN009 (layer_stacks=4|8): 4 or 8 phase-bucketed output MLP layer stacks
    indexed by total piece count: clamp((total_pieces - 1) * S // 92, 0, S - 1),
    trained factorized (shared + stack delta) and folded cleanly at export.
  - CHUNN010 (king_buckets=18 HalfKAv2_hm and/or aux_per_persp=32):
    * 18 horizontally-mirrored 2x2 King-zone buckets with translation-invariant
      relative (dx_2x2, dy_2x2) King-offset factorization folded at export.
    * 64 symmetric tactical/positional auxiliary features (32 stm + 32 nstm:
      king safety, enemy-king attack pressure, slider mobility, hanging majors)
      fed directly into L1 (1024 + 64 = 1088, AVX-512 VNNI aligned).
  - Anti-Goodhart PSQT + optional over-optimism penalty & strong MLP weight decay.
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
DUAL_AUX_PER_PERSP = 32
QA = 256
QW = 64
PSQT_SCALE = 256
TEMP = 1250.0

MATERIAL = [
    100, 320, 140, 360, 520, 550, 240, 310, 310, 330, 400, 480, 630, 820, 860, 1020,
    480, 450, 3200, 2100, 1550, 400, 740, 450, 750, 950, 1050, 520, 550, 630, 650,
    820, 860, 1020, 1360, 1470, 2100, 1550, 3200,
]

# Exact Python mirror of src/types.cpp movement tables & promoteRole for CHUNN010 aux parity.
_KU, _KD, _KL, _KR = (0, -1), (0, 1), (1, 0), (-1, 0)
_KUL, _KUR, _KDL, _KDR = (1, -1), (-1, -1), (1, 1), (-1, 1)
_ORTH = (_KU, _KD, _KL, _KR)
_DIAG = (_KUL, _KUR, _KDL, _KDR)
_ALL8 = _ORTH + _DIAG
_LION_DIRECT = _ALL8 + tuple(
    (dx, dy) for dx in range(-2, 3) for dy in range(-2, 3) if max(abs(dx), abs(dy)) == 2
)

_ROLE_DIRECT = [()] * ROLE_COUNT
_ROLE_PROJ = [()] * ROLE_COUNT
_ROLE_DIRECT[0] = (_KU,)
_ROLE_DIRECT[2] = (_KU, _KD)
_ROLE_PROJ[1] = (_KU,)
_ROLE_PROJ[3] = (_KU, _KD)
_ROLE_DIRECT[4], _ROLE_PROJ[4] = (_KU, _KD), (_KL, _KR)
_ROLE_DIRECT[5], _ROLE_PROJ[5] = (_KL, _KR), (_KU, _KD)
_ROLE_DIRECT[6] = (_KU, _KUL, _KUR, _KD)
_ROLE_DIRECT[7] = (_KU, _KUL, _KUR, _KDL, _KDR)
_ROLE_DIRECT[8] = (_KU, _KUL, _KUR, _KD, _KDL, _KDR)
_ROLE_DIRECT[9] = (_KD, _KDL, _KDR, _KL, _KR, _KUR, _KUL)
_ROLE_DIRECT[10] = (_KU, _KD, _KL, _KR, _KUL, _KUR)
_ROLE_DIRECT[11] = (_KU, _KUL, _KUR, _KL, _KR, _KDL, _KDR)
_ROLE_PROJ[12] = _DIAG
_ROLE_PROJ[13] = _ORTH
_ROLE_DIRECT[14], _ROLE_PROJ[14] = _ORTH, _DIAG
_ROLE_DIRECT[15], _ROLE_PROJ[15] = _DIAG, _ORTH
_ROLE_DIRECT[16] = (_KUL, _KUR, _KDL, _KDR, (0, -2), (0, 2), (2, 0), (-2, 0))
_ROLE_DIRECT[17] = (_KU, _KD, _KL, _KR, (2, -2), (2, 2), (-2, -2), (-2, 2))
_ROLE_DIRECT[18] = _ALL8
_ROLE_PROJ[20] = _ALL8
_ROLE_DIRECT[19] = _LION_DIRECT
_ROLE_DIRECT[21], _ROLE_PROJ[21] = _ROLE_DIRECT[10], _ROLE_PROJ[10]
_ROLE_PROJ[22] = (_KU, _KUL, _KUR, _KD)
_ROLE_DIRECT[23], _ROLE_PROJ[23] = _ROLE_DIRECT[11], _ROLE_PROJ[11]
_ROLE_PROJ[24] = (_KU, _KD, _KDL, _KDR)
_ROLE_PROJ[25] = (_KL, _KR, _KUL, _KUR, _KDL, _KDR)
_ROLE_PROJ[26] = (_KU, _KD, _KUL, _KUR, _KDL, _KDR)
_ROLE_DIRECT[27], _ROLE_PROJ[27] = _ROLE_DIRECT[4], _ROLE_PROJ[4]
_ROLE_DIRECT[28], _ROLE_PROJ[28] = _ROLE_DIRECT[5], _ROLE_PROJ[5]
_ROLE_DIRECT[29], _ROLE_PROJ[29] = _ROLE_DIRECT[12], _ROLE_PROJ[12]
_ROLE_DIRECT[30], _ROLE_PROJ[30] = (_KUL, _KUR, _KL, _KR, _KDL, _KDR), (_KU, _KD)
_ROLE_DIRECT[31], _ROLE_PROJ[31] = _ROLE_DIRECT[13], _ROLE_PROJ[13]
_ROLE_DIRECT[32], _ROLE_PROJ[32] = _ROLE_DIRECT[14], _ROLE_PROJ[14]
_ROLE_DIRECT[33], _ROLE_PROJ[33] = _ROLE_DIRECT[15], _ROLE_PROJ[15]
_ROLE_DIRECT[34], _ROLE_PROJ[34] = (_KU, (0, -2)), (_KUR, _KR, _KDR, _KD, _KDL, _KL, _KUL)
_ROLE_DIRECT[35], _ROLE_PROJ[35] = (_KUR, _KUL, (-2, -2), (2, -2)), (_KU, _KR, _KDR, _KD, _KDL, _KL)
_ROLE_DIRECT[36], _ROLE_PROJ[36] = _ROLE_DIRECT[19], _ROLE_PROJ[19]
_ROLE_DIRECT[37], _ROLE_PROJ[37] = _ROLE_DIRECT[20], _ROLE_PROJ[20]
_ROLE_DIRECT[38], _ROLE_PROJ[38] = _ROLE_DIRECT[18], _ROLE_PROJ[18]

_CAN_PROMOTE = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}


def _in_check_py(board, color):
    by = 1 - color
    y_sign = 1 if by == 0 else -1
    royals = [s for s, pc in enumerate(board) if pc and pc[1] == color and pc[0] in (18, 38)]
    if not royals:
        return False
    for target in royals:
        tx, ty = target % 12, target // 12
        for f, pc in enumerate(board):
            if not pc or pc[1] != by:
                continue
            r = pc[0]
            fx, fy = f % 12, f // 12
            dx, dy = tx - fx, ty - fy
            for ddx, ddy in _ROLE_DIRECT[r]:
                if dx == ddx and dy == ddy * y_sign:
                    return True
            for udx, udy in _ROLE_PROJ[r]:
                pdy = udy * y_sign
                if dx * pdy != dy * udx or dx * udx + dy * pdy <= 0:
                    continue
                cx, cy = fx + udx, fy + pdy
                blocked = False
                while cx != tx or cy != ty:
                    if board[cy * 12 + cx] is not None:
                        blocked = True
                        break
                    cx += udx
                    cy += pdy
                if not blocked:
                    return True
    return False


def compute_dual_aux(pos):
    """Exact Python reference mirror of C++ computeDualAux -> uint8 shape (2, 32) [Sente, Gote]."""
    board = pos.board
    royal_sq = [-1, -1]
    found_king = [False, False]
    royal_cnt = [0, 0]
    piece_cnt = [0, 0]
    live_pawn = [0, 0]
    prom_cnt = [0, 0]
    non_royal_mat = [0, 0]
    heavy_in_zone = [0, 0]
    prom_near_zone = [0, 0]

    mob_q = [0, 0]
    mob_dh = [0, 0]
    mob_fe = [0, 0]
    mob_rb = [0, 0]
    mob_min = [0, 0]
    heavy_atk = [[0] * 144, [0] * 144]

    for sq, pc in enumerate(board):
        if pc is None:
            continue
        r, c = pc
        x, y = sq % 12, sq // 12
        y_sign = 1 if c == 0 else -1
        piece_cnt[c] += 1
        if r == 18:
            royal_cnt[c] += 1
            if not found_king[c]:
                royal_sq[c] = sq
                found_king[c] = True
        elif r == 38:
            royal_cnt[c] += 1
            if royal_sq[c] < 0:
                royal_sq[c] = sq
        else:
            mv = MATERIAL[r]
            non_royal_mat[c] += mv
            if mv >= 630 and ((c == 0 and y <= 3) or (c == 1 and y >= 8)):
                heavy_in_zone[c] += 1
        if r == 0 and y != (0 if c == 0 else 11):
            live_pawn[c] += 1
        if r >= 21:
            prom_cnt[c] += 1
        if r in _CAN_PROMOTE and ((c == 0 and y <= 4) or (c == 1 and y >= 7)):
            prom_near_zone[c] += 1

        if r in (19, 36):
            for ty in range(max(0, y - 2), min(11, y + 2) + 1):
                for tx in range(max(0, x - 2), min(11, x + 2) + 1):
                    if tx != x or ty != y:
                        heavy_atk[c][ty * 12 + tx] += 1
        else:
            if r in (34, 35):
                for ddx, ddy in _ROLE_DIRECT[r]:
                    nx, ny = x + ddx, y + ddy * y_sign
                    if 0 <= nx < 12 and 0 <= ny < 12:
                        heavy_atk[c][ny * 12 + nx] += 1
            proj = _ROLE_PROJ[r]
            if proj:
                if r in (20, 37):
                    mob_arr = mob_q
                elif r in (15, 33, 14, 32):
                    mob_arr = mob_dh
                elif r in (34, 35):
                    mob_arr = mob_fe
                elif r in (13, 31, 12, 29):
                    mob_arr = mob_rb
                else:
                    mob_arr = mob_min
                for udx, udy in proj:
                    pdy = udy * y_sign
                    nx, ny = x + udx, y + pdy
                    while 0 <= nx < 12 and 0 <= ny < 12:
                        t = ny * 12 + nx
                        heavy_atk[c][t] += 1
                        occ = board[t]
                        if occ is None:
                            mob_arr[c] += 1
                        else:
                            if occ[1] != c:
                                mob_arr[c] += 1
                            break
                        nx += udx
                        ny += pdy

    min_lion = [12, 12]
    min_q = [12, 12]
    min_fe = [12, 12]
    min_dh = [12, 12]
    min_rb = [12, 12]
    ring_shields = [0, 0]
    ring_enemies = [0, 0]
    att_near_enk = [0, 0]
    lion_atk = [0, 0]
    queen_atk = [0, 0]
    maj_atk = [0, 0]
    undef_maj_atk = [0, 0]
    targets_atk = [0, 0]

    for sq, pc in enumerate(board):
        if pc is None:
            continue
        r, c = pc
        e = 1 - c
        my_k, en_k = royal_sq[c], royal_sq[e]
        x, y = sq % 12, sq // 12
        if my_k >= 0 and sq != my_k:
            if max(abs(x - my_k % 12), abs(y - my_k // 12)) == 1:
                ring_shields[c] += 1
        if en_k >= 0:
            d_en = max(abs(x - en_k % 12), abs(y - en_k // 12))
            if d_en <= 2:
                ring_enemies[e] += 1
            if d_en <= 3 and r not in (0, 2):
                att_near_enk[c] += 1
            if r in (19, 36):
                min_lion[c] = min(min_lion[c], d_en)
            elif r in (20, 37):
                min_q[c] = min(min_q[c], d_en)
            elif r in (34, 35):
                min_fe[c] = min(min_fe[c], d_en)
            elif r in (15, 33, 14, 32):
                min_dh[c] = min(min_dh[c], d_en)
            elif r in (13, 31, 12, 29):
                min_rb[c] = min(min_rb[c], d_en)
        if heavy_atk[e][sq] > 0:
            if r in (19, 36):
                lion_atk[c] = 1
            elif r in (20, 37):
                queen_atk[c] = 1
            if r not in (18, 38):
                mv = MATERIAL[r]
                if mv >= 820:
                    maj_atk[c] += 1
                    if heavy_atk[c][sq] == 0:
                        undef_maj_atk[c] += 1
                if mv >= 450:
                    targets_atk[e] += 1

    def ring_hatk(attacker, center):
        if center < 0:
            return 0
        cx, cy = center % 12, center // 12
        s = 0
        for dy in (-1, 0, 1):
            ny = cy + dy
            if 0 <= ny < 12:
                for dx in (-1, 0, 1):
                    nx = cx + dx
                    if 0 <= nx < 12:
                        s += heavy_atk[attacker][ny * 12 + nx]
        return s

    def king_open_rays(center, diag):
        if center < 0:
            return 0
        dirs = _DIAG if diag else _ORTH
        cx, cy = center % 12, center // 12
        cnt = 0
        for dx, dy in dirs:
            nx, ny = cx + dx, cy + dy
            while 0 <= nx < 12 and 0 <= ny < 12 and board[ny * 12 + nx] is None:
                cnt += 1
                nx += dx
                ny += dy
        return cnt

    def cl(v):
        return 0 if v < 0 else (128 if v > 128 else int(v))

    out = np.zeros((2, DUAL_AUX_PER_PERSP), dtype=np.uint8)
    for c in (0, 1):
        e = 1 - c
        my_k, en_k = royal_sq[c], royal_sq[e]
        f = out[c]
        f[0] = 128 if royal_cnt[c] >= 2 else 0
        f[1] = 128 if _in_check_py(board, c) else 0
        f[2] = cl(min(8, ring_shields[c]) * 16)
        f[3] = cl(min(8, ring_enemies[c]) * 16)
        f[4] = cl(min(8, ring_hatk(e, my_k)) * 16)
        f[5] = cl(min(8, king_open_rays(my_k, False)) * 16)
        f[6] = cl(min(8, king_open_rays(my_k, True)) * 16)
        f[7] = cl(((11 - my_k // 12) if c == 0 else (my_k // 12)) * 11) if my_k >= 0 else 0

        f[8] = cl((12 - min_lion[c]) * 10) if min_lion[c] <= 11 else 0
        f[9] = cl((12 - min_q[c]) * 10) if min_q[c] <= 11 else 0
        f[10] = cl((12 - min_fe[c]) * 10) if min_fe[c] <= 11 else 0
        f[11] = cl((12 - min_dh[c]) * 10) if min_dh[c] <= 11 else 0
        f[12] = cl((12 - min_rb[c]) * 10) if min_rb[c] <= 11 else 0
        f[13] = cl(min(8, att_near_enk[c]) * 16)
        f[14] = cl(min(8, ring_hatk(c, en_k)) * 16)
        f[15] = 128 if (en_k >= 0 and heavy_atk[c][en_k] > 0) else 0

        f[16] = cl(min(32, mob_q[c]) * 4)
        f[17] = cl(min(32, mob_dh[c]) * 4)
        f[18] = cl(min(32, mob_fe[c]) * 4)
        f[19] = cl(min(32, mob_rb[c]) * 4)
        f[20] = cl(min(32, mob_min[c]) * 4)
        f[21] = cl(min(8, heavy_in_zone[c]) * 16)
        f[22] = cl(min(8, prom_near_zone[c]) * 16)
        f[23] = cl(min(16, prom_cnt[c]) * 8)

        f[24] = 128 if lion_atk[c] else 0
        f[25] = 128 if queen_atk[c] else 0
        f[26] = cl(min(8, maj_atk[c]) * 16)
        f[27] = cl(min(8, undef_maj_atk[c]) * 16)
        f[28] = cl(min(8, targets_atk[c]) * 16)
        f[29] = cl(min(12, live_pawn[c]) * 10)
        f[30] = cl(non_royal_mat[c] // 180)
        f[31] = cl(piece_cnt[c] * 2)
    return out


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


def encode_sfen_dual(sfen, king_buckets=16, compute_aux=False):
    """Return (stm_base_feats, nstm_base_feats, stm_bucket, nstm_bucket[, aux64]) matching C++ state.cpp."""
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
        mx = False
        if rsq >= 0:
            osq = az_enc.flip_square(rsq) if persp == 1 else rsq
            if king_buckets == 18:
                kx, ky = osq % 12, osq // 12
                mx = kx >= 6
                mkx = (11 - kx) if mx else kx
                buckets[persp] = (ky // 2) * 3 + (mkx // 2)
            elif king_buckets == 16:
                buckets[persp] = ((osq // 12) // 3) * 4 + ((osq % 12) // 3)
        fl = feats_by_p[persp]
        for s, pc in enumerate(pos.board):
            if pc:
                role, owner = pc
                osq = az_enc.flip_square(s) if persp == 1 else s
                if mx:
                    osq = (osq // 12) * 12 + (11 - (osq % 12))
                side_off = 0 if owner == persp else ROLE_COUNT * SQUARES
                fl.append(side_off + role * SQUARES + osq)
        if pos.last_lion_capture is not None:
            osq = az_enc.flip_square(pos.last_lion_capture) if persp == 1 else pos.last_lion_capture
            if mx:
                osq = (osq // 12) * 12 + (11 - (osq % 12))
            fl.append(PIECE_FEATURES + osq)
    if compute_aux:
        aux2 = compute_dual_aux(pos)
        aux64 = np.concatenate([aux2[stm], aux2[1 - stm]])
        return feats_by_p[stm], feats_by_p[1 - stm], buckets[stm], buckets[1 - stm], aux64
    return feats_by_p[stm], feats_by_p[1 - stm], buckets[stm], buckets[1 - stm]


def piece_counts_from_csr(stm_f, stm_off):
    """Exact board piece count for each CSR row (handles optional trailing lion-flag feature)."""
    lens = (stm_off[1:] - stm_off[:-1]).astype(np.int32)
    ends = stm_off[1:] - 1
    has_flag = (lens > 0) & (stm_f[np.maximum(ends, 0)] >= PIECE_FEATURES)
    return (lens - has_flag.astype(np.int32)).astype(np.int32)


def _encode_chunk(job):
    sfens, king_buckets, want_aux = job
    stm_f, nstm_f = [], []
    stm_len, nstm_len = [], []
    stm_b, nstm_b = [], []
    aux_rows = [] if want_aux else None
    for s in sfens:
        res = encode_sfen_dual(s, king_buckets=king_buckets, compute_aux=want_aux)
        fs, fn, bs, bn = res[:4]
        stm_f.extend(fs)
        nstm_f.extend(fn)
        stm_len.append(len(fs))
        nstm_len.append(len(fn))
        stm_b.append(bs)
        nstm_b.append(bn)
        if want_aux:
            aux_rows.append(res[4])
    return (
        np.asarray(stm_f, dtype=np.int32),
        np.asarray(nstm_f, dtype=np.int32),
        np.asarray(stm_len, dtype=np.int16),
        np.asarray(nstm_len, dtype=np.int16),
        np.asarray(stm_b, dtype=np.uint8),
        np.asarray(nstm_b, dtype=np.uint8),
        np.stack(aux_rows, axis=0) if want_aux else None,
    )


def _compute_aux_cpp(sfens, datagen_bin, tmp_path):
    """Use C++ chustockfish-datagen aux for fast bulk encoding (~500k SFENs/sec)."""
    tmp_path = Path(tmp_path)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(Path(datagen_bin).resolve()), 'aux', str(tmp_path)],
        input='\n'.join(sfens) + '\n',
        text=True, check=True,
    )
    arr = np.frombuffer(tmp_path.read_bytes(), dtype=np.uint8).reshape(len(sfens), 2 * DUAL_AUX_PER_PERSP).copy()
    tmp_path.unlink(missing_ok=True)
    return arr


def build_or_load_encoded(dataset_npz, cache_npz, king_buckets=16, aux_per_persp=0,
                          datagen_bin=None, workers=16):
    cache_npz = Path(cache_npz)
    if cache_npz.exists():
        z = np.load(cache_npz, allow_pickle=False)
        cached_kb = int(z['king_buckets']) if 'king_buckets' in z.files else 16
        cached_aux = int(z['aux_per_persp']) if 'aux_per_persp' in z.files else 0
        if cached_kb == king_buckets and cached_aux == aux_per_persp:
            return z
        print(f'Cache {cache_npz} format mismatch (kb={cached_kb}, aux={cached_aux}); rebuilding for kb={king_buckets}, aux={aux_per_persp}...', flush=True)
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    d = np.load(dataset_npz, allow_pickle=True)
    sfens = d['sfens'].tolist()
    use_cpp_aux = aux_per_persp > 0 and datagen_bin is not None and Path(datagen_bin).exists()
    want_py_aux = aux_per_persp > 0 and not use_cpp_aux
    n_workers = 1 if len(sfens) < 1000 else min(workers, os.cpu_count() or 1)
    if n_workers == 1:
        parts = [_encode_chunk((sfens, king_buckets, want_py_aux))]
    else:
        step = (len(sfens) + n_workers - 1) // n_workers
        chunks = [(sfens[i * step:(i + 1) * step], king_buckets, want_py_aux)
                  for i in range(n_workers) if i * step < len(sfens)]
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
    extra = dict(king_buckets=np.int32(king_buckets), aux_per_persp=np.int32(aux_per_persp))
    if aux_per_persp > 0:
        if use_cpp_aux:
            extra['aux'] = _compute_aux_cpp(sfens, datagen_bin, cache_npz.with_suffix('.aux.tmp'))
        else:
            extra['aux'] = np.concatenate([p[6] for p in parts], axis=0)
    np.savez(
        cache_npz,
        stm_f=stm_f, nstm_f=nstm_f, stm_off=stm_off, nstm_off=nstm_off,
        stm_b=stm_b, nstm_b=nstm_b,
        points_stm=d['points_stm'].astype(np.float32),
        is_dev=d['is_dev'].astype(np.bool_),
        sample_weight=sample_w,
        **extra,
    )
    print(f'Encoded {len(sfens):,} dual positions (kb={king_buckets}, aux={aux_per_persp}, {len(stm_f):,} active feats) in {time.monotonic()-t0:.1f}s', flush=True)
    return np.load(cache_npz, allow_pickle=False)


class DualNNUE(nn.Module):
    def __init__(self, half_width, king_buckets=16, layer_stacks=8, aux_per_persp=0,
                 l1_units=32, l2_units=32, dropout=0.15, factor_role=True,
                 psqt_role_cap=40.0, psqt_sq_cap=8.0, mlp_cap=750.0, seed=8428000):
        super().__init__()
        self.half_width = half_width
        self.king_buckets = king_buckets
        self.layer_stacks = layer_stacks
        self.aux_per_persp = aux_per_persp
        self.l1_units = l1_units
        self.l2_units = l2_units
        self.dropout = dropout
        self.factor_role = factor_role
        self.psqt_role_cap = psqt_role_cap
        self.psqt_sq_cap = psqt_sq_cap
        self.mlp_cap = mlp_cap
        self.l1_in = 2 * half_width + 2 * aux_per_persp

        g = torch.Generator().manual_seed(seed)
        rmap = np.empty(BASE_FEATURES, dtype=np.int64)
        zmap = np.empty(BASE_FEATURES, dtype=np.int64)
        px2_map = np.empty(BASE_FEATURES, dtype=np.int64)
        py2_map = np.empty(BASE_FEATURES, dtype=np.int64)
        for side in (0, 1):
            for r in range(ROLE_COUNT):
                off = side * ROLE_COUNT * SQUARES + r * SQUARES
                rmap[off:off + SQUARES] = side * ROLE_COUNT + r
        rmap[PIECE_FEATURES:] = 2 * ROLE_COUNT
        sq_arr = np.arange(BASE_FEATURES, dtype=np.int64) % SQUARES
        zmap[:] = ((sq_arr // 12) // 3) * 4 + ((sq_arr % 12) // 3)
        px2_map[:] = (sq_arr % 12) // 2
        py2_map[:] = (sq_arr // 12) // 2
        self.register_buffer('role_map', torch.from_numpy(rmap))
        self.register_buffer('zone_map', torch.from_numpy(zmap))
        self.register_buffer('px2_map', torch.from_numpy(px2_map))
        self.register_buffer('py2_map', torch.from_numpy(py2_map))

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

        # For HalfKAv2_hm (18 buckets), add translation-invariant (role, dx_2x2, dy_2x2) King-relative table
        # folded cleanly into flat 18 * BASE_FEATURES weights at export (0 runtime overhead).
        if king_buckets == 18:
            self.ft_krel = nn.Parameter(torch.zeros(((2 * ROLE_COUNT + 1) * 8 * 11, half_width)))
        else:
            self.ft_krel = None

        self.l1 = nn.Linear(self.l1_in, l1_units)
        self.l2 = nn.Linear(l1_units, l2_units)
        self.out = nn.Linear(l2_units, 1)
        with torch.no_grad():
            s1 = 1.0 / math.sqrt(self.l1_in)
            self.l1.weight.uniform_(-s1, s1, generator=g)
            self.l1.bias.fill_(0.05)
            s2 = 1.0 / math.sqrt(l1_units)
            self.l2.weight.uniform_(-s2, s2, generator=g)
            self.l2.bias.fill_(0.05)
            self.out.weight.normal_(0.0, 20.0, generator=g)
            self.out.bias.zero_()

        if layer_stacks > 1:
            self.l1_stack_w = nn.Parameter(torch.zeros((layer_stacks, l1_units, self.l1_in)))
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

    def _krel_indices(self, base_idx, bkt_idx):
        # bkt in 0..17 -> kb_y = bkt // 3 in 0..5, kb_x = bkt % 3 in 0..2
        rel_dx = self.px2_map[base_idx] - (bkt_idx % 3) + 2    # 0..7
        rel_dy = self.py2_map[base_idx] - (bkt_idx // 3) + 5   # 0..10
        return (self.role_map[base_idx] * 8 + rel_dx) * 11 + rel_dy

    def forward_csr(self, stm_base, stm_bkt, stm_off, nstm_base, nstm_bkt, nstm_off,
                    stack_idx=None, aux_feat=None):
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
        if self.ft_krel is not None:
            acc_s = acc_s + F.embedding_bag(self._krel_indices(stm_base, stm_bkt), self.ft_krel, stm_off, mode='sum')
            acc_n = acc_n + F.embedding_bag(self._krel_indices(nstm_base, nstm_bkt), self.ft_krel, nstm_off, mode='sum')

        a0_parts = [acc_s.clamp(0.0, 1.0).square(), acc_n.clamp(0.0, 1.0).square()]
        if self.dropout > 0.0 and self.training:
            a0_parts = [F.dropout(torch.cat(a0_parts, dim=1), p=self.dropout, training=True)]
        if self.aux_per_persp > 0:
            assert aux_feat is not None
            a0_parts.append(aux_feat)
        a0 = torch.cat(a0_parts, dim=1) if len(a0_parts) > 1 else a0_parts[0]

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
            if self.ft_krel is not None:
                self.ft_role.clamp_(-0.50, 0.50)
                self.ft_shared.clamp_(-0.35, 0.35)
                self.ft_bucket.clamp_(-0.20, 0.20)
                self.ft_krel.clamp_(-0.20, 0.20)
            elif self.king_buckets > 1:
                self.ft_role.clamp_(-0.55, 0.55)
                self.ft_shared.clamp_(-0.40, 0.40)
                self.ft_bucket.clamp_(-0.30, 0.30)
            else:
                self.ft_role.clamp_(-0.55, 0.55)
                self.ft_shared.clamp_(-0.70, 0.70)
        elif self.ft_krel is not None:
            self.ft_shared.clamp_(-0.75, 0.75)
            self.ft_bucket.clamp_(-0.25, 0.25)
            self.ft_krel.clamp_(-0.25, 0.25)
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
    """Fold factorized weights and export exact CHUNN008 / CHUNN009 / CHUNN010 binary."""
    path = Path(path)
    H = model.half_width
    B = model.king_buckets
    S = model.layer_stacks
    AUX = model.aux_per_persp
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
        ft_krel = model.ft_krel.detach().cpu().numpy() if model.ft_krel is not None else None
        px2 = model.px2_map.detach().cpu().numpy()
        py2 = model.py2_map.detach().cpu().numpy()
        ft_full = np.empty((B, BASE_FEATURES, H), dtype=np.float32)
        ps_full = np.empty((B, BASE_FEATURES), dtype=np.float32)
        for b in range(B):
            idx = (b * (2 * ROLE_COUNT + 1) + rmap) * 16 + zmap
            row = ft_sh + ft_kz[idx]
            if ft_krel is not None:
                krel_idx = (rmap * 8 + (px2 - (b % 3) + 2)) * 11 + (py2 - (b // 3) + 5)
                row = row + ft_krel[krel_idx]
            ft_full[b] = row
            ps_full[b] = ps_sh
        ft_full = ft_full.reshape(B * BASE_FEATURES, H)
        ps_full = ps_full.reshape(B * BASE_FEATURES)
    else:
        ft_full = ft_sh
        ps_full = ps_sh

    ft_w_q = np.clip(np.rint(ft_full * QA), -320, 320).astype('<i2')
    ft_b_q = np.clip(np.rint(model.ft_bias.detach().cpu().numpy() * QA), -512, 512).astype('<i2')
    ft_p_q = np.rint(ps_full * PSQT_SCALE).astype('<i4')

    if B == 18 or AUX > 0:
        header = b'CHUNN010' + struct.pack('<10H', H, B, BASE_FEATURES, AUX, U1, U2, S, QA, QW, PSQT_SCALE)
    elif S == 1:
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


def aux_for_idx(aux_arr, idx):
    if aux_arr is None:
        return None
    return torch.from_numpy(aux_arr[idx].astype(np.float32) * (1.0 / 128.0))


def eval_dev(model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, pc_arr, y, dev_idx,
             aux_arr=None, temp=TEMP, batch_size=2048):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(dev_idx), batch_size):
            bi = dev_idx[i:i + batch_size]
            sb, sk, so = gather_batch_csr(stm_f, stm_off, stm_b, bi, model.king_buckets)
            nb, nk, no = gather_batch_csr(nstm_f, nstm_off, nstm_b, bi, model.king_buckets)
            st = stacks_for_idx(pc_arr, bi, model.layer_stacks)
            af = aux_for_idx(aux_arr, bi) if model.aux_per_persp > 0 else None
            cp = model.forward_csr(sb, sk, so, nb, nk, no, st, af)
            preds.append(cp.numpy())
    cp_all = np.concatenate(preds)
    yt = y[dev_idx]
    prob = 1.0 / (1.0 + np.exp(-np.clip(cp_all / temp, -40, 40)))
    mae = float(np.abs(prob - yt).mean())
    bias = float((prob - yt).mean())
    bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(cp_all / temp), torch.from_numpy(yt)).item())
    return mae, bce, bias, cp_all


def make_param_groups(model, lr, lr_cp, wd, wd_sq, wd_l1, wd_bucket,
                      wd_psqt_sq=0.25, wd_stack=5e-2, wd_l2=1e-2, wd_out=5e-3):
    groups = [
        {'params': [model.ft_shared], 'lr': lr, 'weight_decay': wd_sq},
        {'params': [model.ft_bias, model.l1.bias, model.l2.bias], 'lr': lr, 'weight_decay': wd},
        {'params': [model.l1.weight], 'lr': lr, 'weight_decay': wd_l1},
        {'params': [model.l2.weight], 'lr': lr, 'weight_decay': wd_l2},
        {'params': [model.out.weight, model.out.bias], 'lr': lr_cp, 'weight_decay': wd_out},
        {'params': [model.psqt_role], 'lr': lr_cp * 0.5, 'weight_decay': 1e-2},
        {'params': [model.psqt_sq], 'lr': lr_cp * 0.15, 'weight_decay': wd_psqt_sq},
    ]
    if model.factor_role:
        groups.append({'params': [model.ft_role], 'lr': lr, 'weight_decay': wd})
    if model.king_buckets > 1:
        groups.append({'params': [model.ft_bucket], 'lr': lr * 0.7, 'weight_decay': wd_bucket})
    if model.ft_krel is not None:
        groups.append({'params': [model.ft_krel], 'lr': lr * 0.8, 'weight_decay': wd_bucket * 0.5})
    if model.layer_stacks > 1:
        groups.append({'params': [model.l1_stack_w, model.l2_stack_w], 'lr': lr * 0.6, 'weight_decay': wd_stack})
        groups.append({'params': [model.l1_stack_b, model.l2_stack_b], 'lr': lr * 0.6, 'weight_decay': wd})
        groups.append({'params': [model.out_stack_w, model.out_stack_b], 'lr': lr_cp * 0.4, 'weight_decay': max(1e-2, wd_out)})
    return groups


def sibling_ranking_pass(model, enc_data, sib_data, seed, rank_epochs=3, rank_batch=128,
                         anchor_batch=512, rank_weight=0.04, rank_lr_scale=0.10, rank_scale=100.0,
                         temp=TEMP, lr=2e-3, lr_cp=0.8, wd=1e-4, wd_sq=3e-2, wd_l1=2e-2,
                         wd_bucket=5e-2, wd_psqt_sq=0.25, wd_stack=5e-2, wd_l2=1e-2, wd_out=5e-3,
                         over_optimism_weight=0.0):
    """Fine-tune a trained DualNNUE jointly on sibling-ranking pairs + global BCE anchor leaves."""
    stm_f, stm_off, stm_b = enc_data['stm_f'], enc_data['stm_off'], enc_data['stm_b']
    nstm_f, nstm_off, nstm_b = enc_data['nstm_f'], enc_data['nstm_off'], enc_data['nstm_b']
    aux_anc = enc_data['aux'] if (model.aux_per_persp > 0 and 'aux' in enc_data.files) else None
    pc_anc = piece_counts_from_csr(stm_f, stm_off)
    y_anc = enc_data['points_stm']
    w_anc = enc_data['sample_weight'] if 'sample_weight' in enc_data.files else np.ones(len(y_anc), dtype=np.float32)
    is_dev = enc_data['is_dev']
    tr_idx = np.flatnonzero(~is_dev)
    dv_idx = np.flatnonzero(is_dev)

    s_stm_f, s_stm_off, s_stm_b = sib_data['stm_f'], sib_data['stm_off'], sib_data['stm_b']
    s_nstm_f, s_nstm_off, s_nstm_b = sib_data['nstm_f'], sib_data['nstm_off'], sib_data['nstm_b']
    s_aux = sib_data['aux'] if (model.aux_per_persp > 0 and 'aux' in sib_data.files) else None
    s_pc = piece_counts_from_csr(s_stm_f, s_stm_off)
    s_signs = sib_data['signs'].astype(np.float32)
    s_ym = sib_data['y_mover'].astype(np.float32)
    s_act = sib_data['active'].astype(np.bool_)
    s_rw = sib_data['root_weight'].astype(np.float32)
    n_roots = len(s_rw)

    groups = make_param_groups(
        model, lr * rank_lr_scale, lr_cp * rank_lr_scale,
        wd, wd_sq, wd_l1, wd_bucket, wd_psqt_sq=wd_psqt_sq, wd_stack=wd_stack,
        wd_l2=wd_l2, wd_out=wd_out,
    )
    opt = torch.optim.AdamW(groups)
    steps_per_epoch = (n_roots + rank_batch - 1) // rank_batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rank_epochs * steps_per_epoch, eta_min=lr * rank_lr_scale * 0.05)

    left = torch.tensor([0, 0, 1], dtype=torch.long)
    right = torch.tensor([1, 2, 2], dtype=torch.long)

    mae_pre, bce_pre, bias_pre, _ = eval_dev(
        model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, pc_anc, y_anc, dv_idx,
        aux_arr=aux_anc, temp=temp,
    )
    print(f'[RANK-PASS s={seed}] pre | devMAE={100*mae_pre:.3f}pp bias={100*bias_pre:+.3f}pp devBCE={bce_pre:.5f} (roots={n_roots:,}, rw={rank_weight})', flush=True)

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
            af_a = aux_for_idx(aux_anc, ab)
            cp_a = model.forward_csr(sb, sk, so, nb, nk, no, st_a, af_a)
            yt_a = torch.from_numpy(y_anc[ab])
            wt_a = torch.from_numpy(w_anc[ab])
            loss_bce_vec = F.binary_cross_entropy_with_logits(cp_a / temp, yt_a, reduction='none')
            if over_optimism_weight > 0.0:
                loss_bce_vec = loss_bce_vec + over_optimism_weight * F.relu(torch.sigmoid(cp_a / temp) - yt_a).square()
            loss_bce = (loss_bce_vec * wt_a).sum() / wt_a.sum().clamp(min=1e-6)

            flat_idx = (rb[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
            ssb, ssk, sso = gather_batch_csr(s_stm_f, s_stm_off, s_stm_b, flat_idx, model.king_buckets)
            snb, snk, sno = gather_batch_csr(s_nstm_f, s_nstm_off, s_nstm_b, flat_idx, model.king_buckets)
            st_s = stacks_for_idx(s_pc, flat_idx, model.layer_stacks)
            af_s = aux_for_idx(s_aux, flat_idx)
            cp_s = model.forward_csr(ssb, ssk, sso, snb, snk, sno, st_s, af_s).reshape(len(rb), 3)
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

        mae, bce, bias, _ = eval_dev(
            model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, pc_anc, y_anc, dv_idx,
            aux_arr=aux_anc, temp=temp,
        )
        print(f'[RANK-PASS s={seed}] ep {ep:02d} ({time.monotonic()-t_ep:.1f}s) '
              f'| trBCE={sum_bce/n_b:.5f} trRank={sum_rank/n_b:.4f} devMAE={100*mae:.3f}pp bias={100*bias:+.3f}pp devBCE={bce:.5f}', flush=True)
    return 100.0 * mae, bce


def train_model(enc_data, half_width, king_buckets, layer_stacks, seed, epochs=20, batch_size=1024,
                aux_per_persp=0, l1_units=32, l2_units=32, dropout=0.15, factor_role=True,
                temp=TEMP, psqt_role_cap=40.0, psqt_sq_cap=8.0, mlp_cap=750.0,
                lr=2e-3, lr_cp=0.8, wd=1e-4, wd_sq=3e-2, wd_l1=2e-2, wd_bucket=5e-2,
                wd_psqt_sq=0.25, wd_stack=5e-2, wd_l2=1e-2, wd_out=5e-3, over_optimism_weight=0.0,
                sib_data=None, rank_epochs=0, rank_weight=0.04, rank_lr_scale=0.10, rank_scale=100.0,
                init_ckpt=None, save_ckpt=None, threads=16, out_path=None):
    torch.set_num_threads(threads)
    stm_f, stm_off, stm_b = enc_data['stm_f'], enc_data['stm_off'], enc_data['stm_b']
    nstm_f, nstm_off, nstm_b = enc_data['nstm_f'], enc_data['nstm_off'], enc_data['nstm_b']
    aux_all = enc_data['aux'] if (aux_per_persp > 0 and 'aux' in enc_data.files) else None
    pc_arr = piece_counts_from_csr(stm_f, stm_off)
    y = enc_data['points_stm']
    w_all = enc_data['sample_weight'] if 'sample_weight' in enc_data.files else np.ones(len(y), dtype=np.float32)
    is_dev = enc_data['is_dev']

    tr_idx = np.flatnonzero(~is_dev)
    dv_idx = np.flatnonzero(is_dev)

    model = DualNNUE(
        half_width, king_buckets=king_buckets, layer_stacks=layer_stacks, aux_per_persp=aux_per_persp,
        l1_units=l1_units, l2_units=l2_units, dropout=dropout, factor_role=factor_role,
        psqt_role_cap=psqt_role_cap, psqt_sq_cap=psqt_sq_cap, mlp_cap=mlp_cap, seed=seed,
    )
    if init_ckpt:
        model.load_state_dict(torch.load(init_ckpt, map_location='cpu', weights_only=True))

    t0 = time.monotonic()
    best_mae = 1e9
    best_ep = 0

    if epochs > 0:
        groups = make_param_groups(
            model, lr, lr_cp, wd, wd_sq, wd_l1, wd_bucket,
            wd_psqt_sq=wd_psqt_sq, wd_stack=wd_stack, wd_l2=wd_l2, wd_out=wd_out,
        )
        opt = torch.optim.AdamW(groups)
        steps_per_epoch = (len(tr_idx) + batch_size - 1) // batch_size
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=lr * 0.03)

        best_state = None
        mae0, bce0, bias0, _ = eval_dev(
            model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, pc_arr, y, dv_idx,
            aux_arr=aux_all, temp=temp,
        )
        print(f'[H={half_width:3d} B={king_buckets:2d} A={aux_per_persp:2d} S={layer_stacks} L={l1_units}x{l2_units} s={seed}] ep 00 | devMAE={100*mae0:.3f}pp bias={100*bias0:+.3f}pp devBCE={bce0:.5f}', flush=True)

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
                af = aux_for_idx(aux_all, bi)
                yt = torch.from_numpy(y[bi])
                wt = torch.from_numpy(w_all[bi])
                cp = model.forward_csr(sb, sk, so, nb, nk, no, st, af)
                loss_vec = F.binary_cross_entropy_with_logits(cp / temp, yt, reduction='none')
                if over_optimism_weight > 0.0:
                    loss_vec = loss_vec + over_optimism_weight * F.relu(torch.sigmoid(cp / temp) - yt).square()
                loss = (loss_vec * wt).sum() / wt.sum().clamp(min=1e-6)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                model.clamp_quant_bounds()
                sched.step()
                ep_loss += float(loss.item())
                n_b += 1
            mae, bce, bias, _ = eval_dev(
                model, stm_f, stm_off, stm_b, nstm_f, nstm_off, nstm_b, pc_arr, y, dv_idx,
                aux_arr=aux_all, temp=temp,
            )
            if mae < best_mae:
                best_mae = mae
                best_ep = ep
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ep in (1, 2, 5, 10, 15, 20, epochs) or ep == best_ep:
                p_role_max = float(model.psqt_role.abs().max().item()) * 2.0
                p_sq_max = float(model.psqt_sq.abs().max().item()) * 2.0
                print(f'[H={half_width:3d} B={king_buckets:2d} A={aux_per_persp:2d} S={layer_stacks} s={seed}] ep {ep:02d} ({time.monotonic()-t_ep:.1f}s) '
                      f'| trBCE={ep_loss/n_b:.5f} devMAE={100*mae:.3f}pp bias={100*bias:+.3f}pp devBCE={bce:.5f} '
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
            wd_l2=wd_l2, wd_out=wd_out, over_optimism_weight=over_optimism_weight,
        )

    nbytes = export_chunn(model, out_path) if out_path else 0
    fmt = 'CHUNN010' if (king_buckets == 18 or aux_per_persp > 0) else ('CHUNN009' if layer_stacks > 1 else 'CHUNN008')
    return dict(
        format=fmt,
        half_width=half_width, width=2 * half_width, king_buckets=king_buckets,
        aux_per_persp=aux_per_persp, layer_stacks=layer_stacks, l1=l1_units, l2=l2_units, seed=seed,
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
    p.add_argument('--king-buckets', type=int, choices=(1, 16, 18), default=18)
    p.add_argument('--aux-per-persp', type=int, choices=(0, 32), default=32, help='32 enables CHUNN010 tactical aux features')
    p.add_argument('--layer-stacks', type=int, choices=(1, 4, 8), default=8)
    p.add_argument('--datagen', type=Path, default=ROOT / 'chustockfish-datagen', help='optional C++ datagen binary for fast aux encoding')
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
    p.add_argument('--mlp-cap', type=float, default=750.0, help='max positive/negative MLP output cp sum')
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--lr-cp', type=float, default=0.8)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--wd-sq', type=float, default=3e-2)
    p.add_argument('--wd-l1', type=float, default=3e-2)
    p.add_argument('--wd-l2', type=float, default=2e-2)
    p.add_argument('--wd-out', type=float, default=1e-2)
    p.add_argument('--wd-bucket', type=float, default=5e-2)
    p.add_argument('--wd-psqt-sq', type=float, default=0.25)
    p.add_argument('--wd-stack', type=float, default=5e-2)
    p.add_argument('--over-optimism-weight', type=float, default=0.0, help='extra asymmetric penalty on positive prob overestimate')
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

    cache_path = args.cache or args.dataset.with_name(f'{args.dataset.stem}_kb{args.king_buckets}_a{args.aux_per_persp}.npz')
    enc = build_or_load_encoded(
        args.dataset, cache_path, king_buckets=args.king_buckets,
        aux_per_persp=args.aux_per_persp, datagen_bin=args.datagen,
    )
    sib = np.load(args.sibling_npz, allow_pickle=False) if args.sibling_npz else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    info = train_model(
        enc, half_width=args.half_width, king_buckets=args.king_buckets,
        layer_stacks=args.layer_stacks, aux_per_persp=args.aux_per_persp,
        seed=args.seed, epochs=args.epochs, batch_size=args.batch,
        l1_units=args.l1, l2_units=args.l2, dropout=args.dropout,
        factor_role=not args.no_factor_role, temp=args.temp,
        psqt_role_cap=args.psqt_role_cap, psqt_sq_cap=args.psqt_sq_cap, mlp_cap=args.mlp_cap,
        lr=args.lr, lr_cp=args.lr_cp,
        wd=args.wd, wd_sq=args.wd_sq, wd_l1=args.wd_l1, wd_l2=args.wd_l2, wd_out=args.wd_out,
        wd_bucket=args.wd_bucket, wd_psqt_sq=args.wd_psqt_sq, wd_stack=args.wd_stack,
        over_optimism_weight=args.over_optimism_weight,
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
