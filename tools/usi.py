"""Minimal USI-Chu engine client and chustockfish-gen referee wrapper."""
from collections import Counter
import os
import random
import select
import subprocess
import time

INITIAL = (
    'lfcsgekgscfl/a1b1txot1b1a/mvrhdqndhrvm/pppppppppppp/3i4i3/12/12/'
    '3I4I3/PPPPPPPPPPPP/MVRHDNQDHRVM/A1B1TOXT1B1A/LFCSGKEGSCFL b - 1'
)
PLY_CAP = 1000


class Referee:
    """Drives chustockfish-gen to validate moves and adjudicate lishogi rules."""

    def __init__(self, binary='./chustockfish-gen'):
        self.proc = subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def cmd(self, line, expect):
        self.proc.stdin.write(line + '\n')
        self.proc.stdin.flush()
        out = self.proc.stdout.readline().rstrip('\n')
        head, _, rest = out.partition(' ')
        if head != expect:
            raise RuntimeError(f'{line!r} -> {out!r}')
        return rest

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write('quit\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
                self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()


class USI:
    """Line-buffered USI-Chu client with timeout and search-diagnostic parsing."""

    def __init__(self, binary='./chustockfish'):
        self.process = subprocess.Popen(
            [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.buffer = b''

    def send(self, command):
        self.process.stdin.write(command.encode() + b'\n')
        self.process.stdin.flush()

    def read(self, prefix, deadline):
        diagnostics = {}
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'timed out waiting for {prefix!r}')
            if b'\n' not in self.buffer:
                if not select.select([self.process.stdout], [], [], remaining)[0]:
                    raise TimeoutError(f'timed out waiting for {prefix!r}')
                block = os.read(self.process.stdout.fileno(), 8192)
                if not block:
                    raise RuntimeError('engine closed stdout')
                self.buffer += block
                continue
            raw, self.buffer = self.buffer.split(b'\n', 1)
            line = raw.decode().strip()
            if line.startswith('info string error'):
                raise RuntimeError(line)
            if line.startswith('info depth '):
                fields = line.split()
                for key in (
                    'depth', 'nodes', 'qnodes', 'tthits', 'guardprobes',
                    'guardnodes', 'guardunknown', 'guardus', 'guardrejected',
                ):
                    if key in fields:
                        diagnostics[key] = int(fields[fields.index(key) + 1])
                if 'guardrejected' in fields:
                    i = fields.index('guardrejected') + 2
                    diagnostics['guardmoves'] = fields[i:i + diagnostics['guardrejected']]
            if line.split()[:1] == [prefix]:
                return line, diagnostics

    def ready(self, timeout=30.0):
        self.send('isready')
        self.read('readyok', time.monotonic() + timeout)

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


def random_opening(ref, plies, seed):
    """Generate a reproducible non-terminal opening of `plies` random legal moves."""
    rng = random.Random(seed)
    while True:
        ref.cmd(f'position sfen {INITIAL}', 'ok')
        moves = []
        seen = Counter([' '.join(INITIAL.split()[:3])])
        for _ in range(plies):
            m = rng.choice(sorted(ref.cmd('legal', 'legal').split()))
            ref.cmd('move ' + m, 'ok')
            moves.append(m)
            key = ' '.join(ref.cmd('sfen', 'sfen').split()[:3])
            seen[key] += 1
            if ref.cmd('status', 'status') != 'playing' or seen[key] >= 4:
                break
        else:
            return moves, seen
