"""Check dual-perspective inference and versioned headers through the USI engine."""
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory


def evaluate(network, positions):
    commands = ['setoption name EvalFile value ' + str(network)]
    for sfen in positions:
        commands += ['position sfen ' + sfen, 'eval']
    run = subprocess.run(
        ['./chustockfish'], input='\n'.join([*commands, 'quit', '']),
        text=True, capture_output=True, check=True,
    )
    rows = run.stdout.splitlines()
    assert len(rows) == len(positions) and all(row.startswith('eval ') for row in rows)
    return [int(row.split()[1]) for row in rows]


def swap(sfen):
    board, turn, flag, ply = sfen.split()
    mirror_rank = str.maketrans('abcdefghijkl', 'lkjihgfedcba')
    rotated = '/'.join(board.swapcase().split('/')[::-1])
    return ' '.join([rotated, 'w' if turn == 'b' else 'b', flag.translate(mirror_rank), ply])


fixtures = [row.split('\t')[0] for row in Path('tests/perft_cases.tsv').read_text().splitlines()]
pilot = Path('tests/fixtures/pilot.nnue')
candidate = Path('tests/fixtures/color16.nnue')
color_scores = evaluate(candidate, fixtures)
assert color_scores == evaluate(candidate, [swap(p) for p in fixtures])

with TemporaryDirectory() as directory:
    path = Path(directory) / 'fixture.nnue'
    signed = pilot.read_bytes()
    width, roles, squares = 16, 39, 144
    row_bytes = 2 * width
    feature_table, output = signed[8:-row_bytes], signed[-row_bytes:]
    extra = feature_table[roles * row_bytes:roles * (1 + squares) * row_bytes]
    header = b'CHUNN002' + struct.pack('<5H', 2, width, (len(feature_table) + len(extra)) // row_bytes, 256, 128)
    blob = header + feature_table + extra + output
    path.write_bytes(blob)
    assert evaluate(path, fixtures) == evaluate(pilot, fixtures)
    for offset in (0, 8, 10, 12, 14, 16):
        altered = bytearray(blob)
        altered[offset] ^= 1
        path.write_bytes(altered)
        result = subprocess.run(
            ['./chustockfish'], input=f'setoption name EvalFile value {path}\nquit\n',
            capture_output=True, text=True, check=True,
        )
        assert 'info string error' in result.stdout

    for layout, old, offset in [(1, pilot, 8), (2, candidate, 18)]:
        payload = old.read_bytes()[offset:]
        padded = b''.join(
            payload[i:i + row_bytes] + bytes(3 * row_bytes)
            for i in range(0, len(payload), row_bytes)
        )
        rows = len(payload) // row_bytes - 1
        wide = b'CHUNN003' + struct.pack('<5H', layout, 64, rows, 256, 128) + padded
        path.write_bytes(wide)
        assert evaluate(path, fixtures) == evaluate(old, fixtures)
    for field, value in [(8, 3), (10, 17), (12, 0)]:
        bad = bytearray(wide)
        struct.pack_into('<H', bad, field, value)
        path.write_bytes(bad)
        run = subprocess.run(
            ['./chustockfish'], input=f'setoption name EvalFile value {path}\nquit\n',
            capture_output=True, text=True, check=True,
        )
        assert 'info string error' in run.stdout

print('Color-swap symmetry, duplicated-bank equivalence and header rejection passed')
