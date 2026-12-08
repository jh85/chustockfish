"""Compare exact integer Python NNUE inference to C++ on tests/perft_cases.tsv."""
import argparse
from pathlib import Path
import re
import struct
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'train'))
from usi import USI
import encode as chu_enc

LEGACY_ROLES = list('pliamvcsftgebrhdoxknq') + ['+' + c for c in 'pliamvcsftgbrhdoxe']
SQUARE_BASE = len(LEGACY_ROLES)
FLAG = SQUARE_BASE + 144 * len(LEGACY_ROLES)
TEMPO = FLAG + 144
FEATURES = TEMPO + 1
SQUARE_ROWS = 144 * len(LEGACY_ROLES)


def legacy_features(sfen, feature_set='signed'):
    board, turn, flag, _ = sfen.split()
    stm = 1 if turn == 'b' else -1
    rows = []
    for y, rank in enumerate(board.split('/')):
        x = 11
        for token in re.findall(r'\d+|\+?[a-zA-Z]', rank):
            if token.isdigit():
                x -= int(token)
                continue
            role = LEGACY_ROLES.index(token.lower())
            color = 1 if token.isupper() else -1
            sq = (y if color == 1 else 11 - y) * 12 + x
            rows.extend((
                color * stm * (role + 1),
                color * stm * (SQUARE_BASE + role * 144 + sq + 1),
            ))
            x -= 1
        assert x == -1
    if flag != '-':
        y = ord(flag[-1]) - ord('a')
        sq = (y if stm == 1 else 11 - y) * 12 + int(flag[:-1]) - 1
        rows.append(FLAG + sq + 1)
    rows.append(TEMPO + 1)
    if feature_set == 'color':
        offset = FEATURES - SQUARE_BASE
        return sorted(row - offset if -FLAG <= row < -SQUARE_BASE else row for row in rows)
    return sorted(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('network', nargs='?', type=Path, default=Path('tests/fixtures/pilot.nnue'))
    parser.add_argument('--engine', type=Path, default=Path('./chustockfish'))
    args = parser.parse_args()
    path, engine_path = args.network, args.engine
    data = path.read_bytes()

    encoding, rows, width, offset, out_scale = 'signed', FEATURES, 16, 8, 128
    stacked = single_mixer = dual_net = None

    if data[:8] in (b'CHUNN002', b'CHUNN003', b'CHUNN005'):
        layout, width, rows, row_scale, out_scale = struct.unpack_from('<5H', data, 8)
        if data[:8] == b'CHUNN005':
            assert width in (16, 64, 256, 1024, 2048) and layout == 1 and out_scale == 2048
        else:
            assert width == (16 if data[:8] == b'CHUNN002' else 64)
            assert layout in ((2,) if width == 16 else (1, 2)) and out_scale == 128
        encoding = 'signed' if layout == 1 else 'color'
        assert (rows, row_scale) == (FEATURES + (SQUARE_ROWS if layout == 2 else 0), 256)
        offset = 18
    elif data[:8] == b'CHUNN007':
        layout, width, rows, row_scale, out_scale, first, second, mix_scale = struct.unpack_from('<8H', data, 8)
        assert layout == 1 and width in (1024, 2048) and rows == FEATURES and row_scale == 256
        assert out_scale == 2048 and mix_scale == 1024 and first + second < width
        cursor = 24
        count = rows * width
        table = np.frombuffer(data, dtype='<i2', count=count, offset=cursor).astype(np.int64).reshape(rows, width)
        cursor += count * 2
        material = int(np.frombuffer(data, dtype='<i2', count=1, offset=cursor)[0]); cursor += 2
        mix1 = np.frombuffer(data, dtype='<i2', count=first * (width - 1), offset=cursor).astype(np.int64).reshape(first, width - 1)
        cursor += first * (width - 1) * 2
        bias1 = np.frombuffer(data, dtype='<i2', count=first, offset=cursor).astype(np.int64); cursor += first * 2
        mix2 = np.frombuffer(data, dtype='<i2', count=second * first, offset=cursor).astype(np.int64).reshape(second, first)
        cursor += second * first * 2
        bias2 = np.frombuffer(data, dtype='<i2', count=second, offset=cursor).astype(np.int64); cursor += second * 2
        output = np.frombuffer(data, dtype='<i2', count=second, offset=cursor).astype(np.int64); cursor += second * 2
        assert cursor == len(data)
        stacked = (material, mix1, bias1, mix2, bias2, output)
    elif data[:8] == b'CHUNN006':
        layout, width, rows, row_scale, out_scale, hidden, mix_scale = struct.unpack_from('<7H', data, 8)
        assert layout == 1 and width == 1024 and rows == FEATURES and row_scale == 256
        assert out_scale == 2048 and hidden == 8 and mix_scale == 1024
        cursor = 22
        count = rows * width
        table = np.frombuffer(data, dtype='<i2', count=count, offset=cursor).astype(np.int64).reshape(rows, width)
        cursor += count * 2
        material = int(np.frombuffer(data, dtype='<i2', count=1, offset=cursor)[0]); cursor += 2
        mix = np.frombuffer(data, dtype='<i2', count=hidden * (width - 1), offset=cursor).astype(np.int64).reshape(hidden, width - 1)
        cursor += hidden * (width - 1) * 2
        bias = np.frombuffer(data, dtype='<i2', count=hidden, offset=cursor).astype(np.int64); cursor += hidden * 2
        output = np.frombuffer(data, dtype='<i2', count=hidden, offset=cursor).astype(np.int64); cursor += hidden * 2
        assert cursor == len(data)
        single_mixer = (material, mix, bias)
    elif data[:8] in (b'CHUNN008', b'CHUNN009', b'CHUNN010'):
        is_v9 = data[:8] == b'CHUNN009'
        is_v10 = data[:8] == b'CHUNN010'
        if is_v10:
            half_w, buckets, base_f, aux_pp, u1, u2, stacks, qa, qw, psqt_scale = struct.unpack_from('<10H', data, 8)
            cur = 28
        elif is_v9:
            half_w, buckets, base_f, u1, u2, stacks, qa, qw, psqt_scale = struct.unpack_from('<9H', data, 8)
            aux_pp = 0
            cur = 26
        else:
            half_w, buckets, base_f, u1, u2, qa, qw, psqt_scale = struct.unpack_from('<8H', data, 8)
            aux_pp = 0
            stacks = 1
            cur = 24
        assert base_f == 2 * 39 * 144 + 144 and buckets in (1, 16, 18) and stacks in (1, 4, 8)
        assert aux_pp in (0, 32) and (qa, qw, psqt_scale) == (256, 64, 256)
        rows = buckets * base_f
        l1_in = 2 * half_w + 2 * aux_pp
        ft_w = np.frombuffer(data, dtype='<i2', count=rows * half_w, offset=cur).astype(np.int32).reshape(rows, half_w)
        cur += rows * half_w * 2
        ft_b = np.frombuffer(data, dtype='<i2', count=half_w, offset=cur).astype(np.int32); cur += half_w * 2
        ft_p = np.frombuffer(data, dtype='<i4', count=rows, offset=cur).astype(np.int64); cur += rows * 4
        l1_ws, l1_bs, l2_ws, l2_bs, out_ws, out_bs = [], [], [], [], [], []
        for _ in range(stacks):
            l1_ws.append(np.frombuffer(data, dtype='<i1', count=u1 * l1_in, offset=cur).astype(np.int64).reshape(u1, l1_in))
            cur += u1 * l1_in
            l1_bs.append(np.frombuffer(data, dtype='<i4', count=u1, offset=cur).astype(np.int64))
            cur += u1 * 4
            l2_ws.append(np.frombuffer(data, dtype='<i1', count=u2 * u1, offset=cur).astype(np.int64).reshape(u2, u1))
            cur += u2 * u1
            l2_bs.append(np.frombuffer(data, dtype='<i4', count=u2, offset=cur).astype(np.int64))
            cur += u2 * 4
            out_ws.append(np.frombuffer(data, dtype='<i2', count=u2, offset=cur).astype(np.int64))
            cur += u2 * 2
            out_bs.append(int(np.frombuffer(data, dtype='<i4', count=1, offset=cur)[0]))
            cur += 4
        assert cur == len(data), f'unexpected CHUNN008/009/010 length: {cur} != {len(data)}'
        dual_net = (half_w, buckets, base_f, aux_pp, stacks, ft_w, ft_b, ft_p, l1_ws, l1_bs, l2_ws, l2_bs, out_ws, out_bs)
    else:
        assert data[:8] == b'CHUNN001'

    if stacked is None and single_mixer is None and dual_net is None:
        raw = np.frombuffer(data[offset:], dtype='<i2').astype(np.int64)
        table = raw[:-width].reshape(rows, width)
        output = raw[-width:]

    engine = USI(str(engine_path.resolve()))
    try:
        engine.send('setoption name EvalFile value ' + str(path))
        for line in (Path(__file__).with_name('perft_cases.tsv')).read_text().splitlines():
            sfen = line.split('\t')[0]
            engine.send('position sfen ' + sfen)
            engine.send('eval')
            value = int(engine.read('eval', time.monotonic() + 2)[0].split()[1])
            if dual_net is not None:
                half_w, buckets, base_f, aux_pp, stacks, ft_w, ft_b, ft_p, l1_ws, l1_bs, l2_ws, l2_bs, out_ws, out_bs = dual_net
                pos = chu_enc.Position(sfen)
                total_pieces = sum(1 for pc in pos.board if pc)
                st_idx = 0 if stacks <= 1 else max(0, min(stacks - 1, (total_pieces - 1) * stacks // 92))
                accs, psqts = [], []
                for persp in (0, 1):
                    b = 0
                    mx = False
                    if buckets > 1:
                        rsq = next((s for s, pc in enumerate(pos.board) if pc and pc[1] == persp and pc[0] == 18), -1)
                        if rsq < 0:
                            rsq = next((s for s, pc in enumerate(pos.board) if pc and pc[1] == persp and pc[0] == 38), -1)
                        if rsq >= 0:
                            osq = chu_enc.flip_square(rsq) if persp == 1 else rsq
                            if buckets == 18:
                                kx, ky = osq % 12, osq // 12
                                mx = kx >= 6
                                mkx = (11 - kx) if mx else kx
                                b = (ky // 2) * 3 + (mkx // 2)
                            else:
                                b = ((osq // 12) // 3) * 4 + ((osq % 12) // 3)
                    feats = []
                    for s, pc in enumerate(pos.board):
                        if pc:
                            role, owner = pc
                            osq = chu_enc.flip_square(s) if persp == 1 else s
                            if mx:
                                osq = (osq // 12) * 12 + (11 - (osq % 12))
                            side_off = 0 if owner == persp else 39 * 144
                            feats.append(b * base_f + side_off + role * 144 + osq)
                    if pos.last_lion_capture is not None:
                        osq = chu_enc.flip_square(pos.last_lion_capture) if persp == 1 else pos.last_lion_capture
                        if mx:
                            osq = (osq // 12) * 12 + (11 - (osq % 12))
                        feats.append(b * base_f + 2 * 39 * 144 + osq)
                    a = ft_b.copy()
                    p_sum = 0
                    if feats:
                        a += ft_w[feats].sum(axis=0)
                        p_sum = int(ft_p[feats].sum())
                    c = np.clip(a, 0, 256)
                    accs.append(((c * c) >> 9).astype(np.int64))
                    psqts.append(p_sum)
                stm = pos.side_to_move
                if aux_pp > 0:
                    import train_nnue as T_nn
                    aux2 = T_nn.compute_dual_aux(pos).astype(np.int64)
                    a0 = np.concatenate([accs[stm], accs[1 - stm], aux2[stm], aux2[1 - stm]])
                else:
                    a0 = np.concatenate([accs[stm], accs[1 - stm]])
                a1 = np.clip(l1_ws[st_idx] @ a0 + l1_bs[st_idx], 0, 128 * 64) >> 6
                a2 = np.clip(l2_ws[st_idx] @ a1 + l2_bs[st_idx], 0, 128 * 64) >> 6
                total = int(psqts[stm] - psqts[1 - stm]) * 32 + out_bs[st_idx] + int(a2 @ out_ws[st_idx])
                expected = max(-24000, min(24000, (1 if total >= 0 else -1) * (abs(total) // 8192)))
                assert value == expected, (sfen, value, expected)
                continue
            active = np.array(legacy_features(sfen, encoding))
            acc = (np.sign(active)[:, None] * table[np.abs(active) - 1]).sum(axis=0)
            clip = np.full(width, 256, dtype=np.int64)
            clip[0] = 32768
            if stacked is None and single_mixer is None:
                total = int(np.clip(acc, -clip, clip) @ output)
                expected = max(-24000, min(24000, int(100 * total / (256 * out_scale))))
            elif single_mixer is not None:
                material, mix, bias = single_mixer
                residual = np.clip(acc[1:], -256, 256)
                pre = mix @ residual + bias * 1024
                hidden = 2 * (np.clip(pre, 0, 256 * 1024) // 1024) - 256
                total = int(np.clip(acc[0], -32768, 32768)) * material + int(hidden @ output)
                expected = max(-24000, min(24000, (1 if total >= 0 else -1) * (abs(total) * 100 // (256 * out_scale))))
            else:
                material, mix1, bias1, mix2, bias2, output = stacked
                residual = np.clip(acc[1:], -256, 256)
                pre1 = mix1 @ residual + bias1 * 1024
                h1 = 2 * (np.clip(pre1, 0, 256 * 1024) // 1024) - 256
                pre2 = mix2 @ h1 + bias2 * 1024
                h2 = 2 * (np.clip(pre2, 0, 256 * 1024) // 1024) - 256
                total = int(np.clip(acc[0], -32768, 32768)) * material + int(h2 @ output)
                expected = max(-24000, min(24000, (1 if total >= 0 else -1) * (abs(total) * 100 // (256 * out_scale))))
            assert value == expected, (sfen, value, expected)
    finally:
        engine.close()
    print('Python and C++ exported scores agree on every fixture')


if __name__ == '__main__':
    main()
