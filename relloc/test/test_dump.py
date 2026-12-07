#!/usr/bin/env python3
"""live/dump.py, no GPU, no ROS:
  order      two threads (the sender's and the receiver's) put 600 records each; every record is read back, each thread's in its order
  exists     a file of the dump's name is kept; the dump goes to the name with the time appended
  stalled    the disk blocks: put() returns at once, records beyond max_bytes are dropped and counted; once the disk moves the queued
             ones are written, in order, and read back are exactly the records put() took
  full       writing fails (no space left): the dump ends (error), put() drops, close() returns
  cut        a file cut inside its last record reads back every record before it, truncated
  zero tail  a file ending in zero-filled blocks (a power cut) reads back every record before them, truncated
  unreadable a record that cannot be rebuilt here (a module this python lacks) raises instead of passing for a cut file
  missing    no folder: Writer raises (the node then logs it and runs without the dump)
Prints one line per check, exit 1 on a failure.  usage: python3 test_dump.py"""
import os, sys, time, errno, tempfile, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live import dump as DUMP
FAIL = []
def check(name, ok, info=''):
    print(f'{"ok  " if ok else "FAIL"} {name} {info}', flush=True); (None if ok else FAIL.append(name))
D = tempfile.mkdtemp(prefix='test_dump_')

# order
w = DUMP.Writer(os.path.join(D, 'rx_dump.pkl'), 'rx_dump')
def producer(tag):
    for i in range(600):
        b = os.urandom(1 + i % 1200); w.put({'tag': tag, 'i': i, 'dg': b}, len(b))
ths = [threading.Thread(target=producer, args=(t,)) for t in 'ab']
for th in ths: th.start()
for th in ths: th.join()
done = w.close(); recs, cut = DUMP.read(w.path)
check('order', done and not cut and len(recs) == 1200 and w.n_drop == 0
      and all([r['i'] for r in recs if r['tag'] == t] == list(range(600)) for t in 'ab'),
      f'{len(recs)} records, {w.n_drop} dropped, {w.stats()["bytes"]} B')

# exists
p = os.path.join(D, 'tx_dump.pkl'); open(p, 'wb').write(b'keep')
w = DUMP.Writer(p, 'tx_dump'); w.put({'cal': b'x'}); w.close()
check('exists', open(p, 'rb').read() == b'keep' and w.path != p and os.path.basename(w.path).startswith('tx_dump_')
      and DUMP.read(w.path)[0] == [{'cal': b'x'}], os.path.basename(w.path))

# stalled
class Slow:
    def __init__(self, f): self.f = f; self.go = threading.Event()
    def write(self, b): self.go.wait(); return self.f.write(b)
    def flush(self): self.f.flush()
    def tell(self): return self.f.tell()
    def close(self): self.f.close()
w = DUMP.Writer(os.path.join(D, 'slow.pkl'), 'tx_dump', max_bytes=10_000); w.f = slow = Slow(w.f)
t0 = time.perf_counter(); took = [i for i in range(50) if w.put({'k': i, 'dg': b'\0' * 1000}, 1000)]; dt = time.perf_counter() - t0
slow.go.set(); done = w.close(); recs, cut = DUMP.read(w.path)
check('stalled', dt < 0.05 and done and not cut and [r['k'] for r in recs] == took and w.n_drop == 50 - len(took) and 0 < len(took) < 50,
      f'50 puts in {dt * 1e3:.1f} ms with the disk blocked: {len(took)} taken, {w.n_drop} dropped')

# full
class Full(Slow):
    def write(self, b): raise OSError(errno.ENOSPC, 'No space left on device')
w = DUMP.Writer(os.path.join(D, 'full.pkl'), 'rx_dump'); w.f = Full(w.f)
w.put({'t': 0}); time.sleep(0.2); later = w.put({'t': 1}); done = w.close()
check('full', done and not later and w.err is not None and 'No space' in w.err, w.err or '')

# cut
w = DUMP.Writer(os.path.join(D, 'cut.pkl'), 'tx_dump')
for i in range(10): w.put({'k': i, 'dg': [b'\1' * 500] * 3}, 1500)
w.close(); size = os.path.getsize(w.path)
with open(w.path, 'r+b') as f: f.truncate(size - 5)
recs, cut = DUMP.read(w.path)
check('cut', cut and [r['k'] for r in recs] == list(range(9)), f'{len(recs)} of 10 records, truncated={cut}')

# zero tail (a power cut leaves the file's last blocks zero-filled) and unreadable (a record naming a module this python lacks)
w = DUMP.Writer(os.path.join(D, 'zero.pkl'), 'rx_dump'); w.put({'t': 1}); w.close()
with open(w.path, 'ab') as f: f.write(b'\0' * 4096)
recs, cut = DUMP.read(w.path)
check('zero tail', cut and recs == [{'t': 1}], f'{len(recs)} record, truncated={cut}')
with open(w.path, 'wb') as f: f.write(__import__('pickle').dumps({'t': 1}) + b'cno_such_module_xyz\nThing\n)R.')
try: DUMP.read(w.path); ok = False; err = 'read without error'
except ModuleNotFoundError as ex: ok = True; err = repr(ex)
check('unreadable', ok, err + ' (raised, not taken for a cut file)')

# missing
try: DUMP.Writer(os.path.join(D, 'no_such_dir', 'x.pkl'), 'rx_dump'); ok = False
except FileNotFoundError: ok = True
check('missing', ok)

sys.exit(1 if FAIL else 0)
