"""Exercise the USI worker thread, MoveTimeMs, RootGuardNodes, stop, and history."""
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from usi import INITIAL, Referee, USI

ref = Referee('./chustockfish-gen')
engine = USI('./chustockfish')
try:
    for line in ['usi', 'isready']:
        engine.send(line)
        engine.read('usiok' if line == 'usi' else 'readyok', time.monotonic() + 5)

    # RootGuardNodes filters an actual bad NNUE choice on the USI path.
    engine.send('setoption name EvalFile value tests/fixtures/pilot.nnue')
    engine.send('setoption name QDepth value 0')
    for budget, expected in [(0, '8d7e'), (1, '8d7e'), (2000, '8d8e')]:
        engine.send(f'setoption name RootGuardNodes value {budget}')
        engine.send('position sfen l11/ac3+O6/mvsf8/p1t1k5+P1/1pp9/12/5+B6/11p/PPPP8/MV9M/AC2T1G3FA/LF1SGKE1SC1L w - 194')
        engine.send('go depth 1')
        answer, stats = engine.read('bestmove', time.monotonic() + 2)
        assert answer.split()[1] == expected
        if budget == 2000:
            assert stats['guardmoves'] == ['8d7e']
        if budget == 1:
            assert stats['guardunknown'] == 1 and not stats['guardmoves']

    ref.cmd(f'position sfen {INITIAL}', 'ok')
    legal = set(ref.cmd('legal', 'legal').split())
    engine.send('usinewgame')
    engine.send('position startpos')
    engine.send('go id 1 infinite')
    engine.send('stop')
    answer, _ = engine.read('bestmove', time.monotonic() + 1)
    assert answer.split()[1] in legal and answer.endswith(' id 1')

    engine.send('stop')
    engine.send('go id 2 movetime 10')
    answer, _ = engine.read('bestmove', time.monotonic() + 1)
    assert answer.split()[1] in legal and answer.endswith(' id 2')

    # MoveTimeMs overrides clock formula safely on btime/wtime searches.
    engine.send('setoption name MoveTimeMs value 40')
    t0 = time.monotonic()
    engine.send('go id 3 btime 600000 wtime 600000 binc 10000 winc 10000')
    answer, _ = engine.read('bestmove', time.monotonic() + 2)
    dt = time.monotonic() - t0
    assert answer.split()[1] in legal and answer.endswith(' id 3')
    assert 0.02 <= dt <= 0.5, f'unexpected MoveTimeMs duration: {dt:.3f}s'
    engine.send('setoption name MoveTimeMs value 0')

    move = answer.split()[1]
    ref.cmd('move ' + move, 'ok')
    engine.send('position startpos moves ' + move)
    engine.send('go id 4 depth 1')
    answer, _ = engine.read('bestmove', time.monotonic() + 5)
    assert answer.split()[1] in ref.cmd('legal', 'legal').split() and answer.endswith(' id 4')

    engine.send(
        'position sfen k11/2n9/12/12/12/12/12/12/12/12/8N3/11K b - 1 moves '
        + ' '.join(['4k4j4k', '10b10c10b'] * 3)
    )
    engine.send('go depth 1')
    assert engine.read('bestmove', time.monotonic() + 2)[0] == 'bestmove resign'
finally:
    engine.close()
    ref.close()
print('USI stop, MoveTimeMs, clocks, id echo, position extension and fourfold draw passed')
