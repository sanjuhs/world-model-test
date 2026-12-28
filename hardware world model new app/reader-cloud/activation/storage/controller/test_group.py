"""Independent finite-session tests for the SRAM selector, queue and steering RTL."""
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class Trace:
    def __init__(self, width):
        self.width = width
        self.rows = []
        self.requests = self.checked = 0
        self.banks = set()
        self.rng = random.Random(7234)
        self.reset()

    def reset(self):
        # A real flush must cancel outstanding responses and reset lag history.
        self.rows.append("0 1 0 0 0 0 0 0 0")
        self.fault = False
        self.buffered = self.pending = 0

    def start(self, kind, n=3584):
        assert not (self.buffered or self.pending or self.fault)
        self.pos = [0, 0, 0]
        self.request = 0
        self.words = []
        for i in range(n):
            if kind == "random":
                x = self.rng.getrandbits(96)
            elif kind == "small":
                x = sum((self.rng.randrange(-8, 8) & 255) << (8*k) for k in range(12))
            elif kind == "repeat":
                x = ((1 << 96)-1) * ((i//8) % 2)
            else:
                x = sum((3*i+k) << (32*k) for k in range(3))
            self.words.append(x)
        # Serialize once in little-endian order, independently of RTL pointers.
        raw = b''.join(x.to_bytes(12, 'little') for x in self.words)
        step = self.width//8
        assert len(raw) % step == 0
        self.memory = [int.from_bytes(raw[i:i+step], 'little') for i in range(0, len(raw), step)]

    def tick(self, take=0, offer=True):
        w = self.width
        valid = offer and self.request < len(self.memory)
        stride = 16*96//w
        block, offset = divmod(self.request, stride)
        bank = (((block*53+173) % 224)*stride+offset)//256
        reply = self.memory[self.request] if valid else 0
        # Model bits and monotonic engine indices rather than FIFO pointers or lag bits.
        ready = self.buffered >= 96
        issue = valid and self.buffered+self.pending+w <= 3*w
        old = max(self.pos)
        x = 0
        for k in range(3):
            if (take >> k) & 1:
                x |= self.words[self.pos[k]] << (96*k)
                self.pos[k] += 1
        fresh = max(self.pos) > old
        self.fault |= (fresh and not ready) or max(self.pos)-min(self.pos) > 1
        self.rows.append(f"1 {int(valid)} {bank} {take} {reply:x} "
                         f"{int(ready)} {int(issue)} {int(self.fault)} {x:x}")
        if not self.fault:
            self.checked += bin(take).count('1')
        self.buffered += self.pending - 96*int(fresh and ready)
        self.pending = w*int(issue)
        if issue:
            self.request += 1
            self.requests += 1
            self.banks.add(bank)

    def complete(self, kind, stalls):
        self.start(kind)
        self.tick()
        self.tick()
        # Stalls are scheduled externally. A lagging consumer can read the
        # retained word even after the queue stops presenting fresh data.
        for _ in range(20000):
            if min(self.pos) == len(self.words):
                break
            take, offer = 7, True
            if stalls:
                offer = self.rng.randrange(5) > 0
                take = self.rng.randrange(8)
                lag = sum(1 << k for k, p in enumerate(self.pos) if p < max(self.pos))
                if self.buffered < 96 or max(self.pos) == len(self.words):
                    take &= lag
                elif take & ~lag:
                    take |= lag
            self.tick(take, offer)
            assert not self.fault
        assert self.pos == [len(self.words)]*3
        assert self.request == len(self.memory) and not (self.buffered or self.pending)
        for _ in range(8):
            self.tick()  # finite address stream ended, no speculative wrap

    def run(self):
        # Two complete sessions share state without reset. Repeat with a reset.
        self.complete("random", False)
        self.complete("small", True)
        self.reset()
        self.complete("repeat", True)
        self.complete("numbered", True)
        assert self.banks == set(range(11 if self.width == 128 else 14))
        self.start("random", 16)
        self.tick()
        self.tick()
        self.tick(3)  # interrupt with both a return in flight and one engine behind
        assert self.pending and not self.fault
        self.reset()
        self.start("numbered", 16)
        self.tick()
        self.tick()
        self.tick(3)
        self.tick(3)
        assert self.fault  # engine 2 fell two words behind
        self.tick(0, False)
        self.reset()
        self.start("small", 16)
        self.tick()
        self.tick(7)
        assert self.fault  # first result has not reached the output yet
        self.tick(0, False)
        self.reset()
        self.complete("numbered", False)


class GroupTest(unittest.TestCase):
    def test_queues(self):
        for width in (128, 96):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as d:
                path = Path(d)
                trace = Trace(width)
                trace.run()
                (path/'trace.txt').write_text('\n'.join(trace.rows)+'\n')
                design = (HERE/'feeder.v').read_text() + '\n' + (HERE/'group.v').read_text()
                variant, flags = 'ring.v', []
                if width == 96:
                    # Match the fixed pin widths in the unpacked group.sh build.
                    for old, new in [('1407','1343'), ('10:0','13:0'), ('11{','14{'),
                                     ("11'b1","14'b1"), ('127:0','95:0'), ('128','96')]:
                        design = design.replace(old, new)
                    variant, flags = 'unpacked.v', ['-DUNPACKED']
                (path/'pins.v').write_text(design)
                subprocess.run(['iverilog','-g2012',*flags,'-s','test_group','-o','tb',
                                'pins.v',HERE/variant,HERE/'../../share.v',HERE/'test_group.sv'],
                               cwd=d,check=True,timeout=30)
                result = subprocess.check_output(['vvp','tb',f'+cycles={len(trace.rows)}'],
                                                 cwd=d,text=True,timeout=60)
                line = (f"PASS width={width} cycles={len(trace.rows)} "
                        f"requests={trace.requests} checked={trace.checked}")
                self.assertIn(line, result)
                print(line, flush=True)


if __name__ == '__main__':
    unittest.main()
