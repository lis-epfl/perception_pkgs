#!/usr/bin/env python3
"""Stand-in for the XFeat helper process (live/xfeat_proc.py) on the CPU, for test/test_xfeat_proc.py: the same pipe protocol, the same
shared-memory layout and the same signal / parent guards as the real helper, with numbers made from the input images instead of XFeat.
Behaviour from the environment variable FAKE_XF, a ';'-separated list:
  slow=K:S    request number K (from 1) takes S seconds        raise=K     request K 'raises' (answer 0)
  exit=K      at request K the helper ends without an answer   needs=PATH  it ends at its start unless the file PATH exists
  linger=S    after its pipe is closed it stays S seconds      pidfile=PATH  its pid is written there
Numbers: camera c has n = min(top_k, 5 + c) keypoints; keypoint i = (im[c, 0, i], seq), score i = im[c, 1, i] / 255, descriptor i = im[c, 2, i] + arange(64)."""
import os, sys, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live.xfeat_proc import _layout, _child_guards, REQ, ANS, DESC

ap = argparse.ArgumentParser(); ap.add_argument('--engine'); ap.add_argument('--shm-in'); ap.add_argument('--shm-out')
ap.add_argument('--ncam', type=int); ap.add_argument('--h', type=int); ap.add_argument('--w', type=int); ap.add_argument('--topk', type=int)
A = ap.parse_args()
F = dict(kv.split('=', 1) for kv in os.environ.get('FAKE_XF', '').split(';') if '=' in kv)
st = _child_guards()
if 'pidfile' in F: open(F['pidfile'], 'w').write(str(os.getpid()))
if 'needs' in F and not os.path.exists(F['needs']): sys.exit(7)
out_fd = os.dup(1); os.dup2(2, 1)
from multiprocessing import shared_memory, resource_tracker
si = shared_memory.SharedMemory(name=A.shm_in); so = shared_memory.SharedMemory(name=A.shm_out)
for s in (si, so):
    try: resource_tracker.unregister(s._name, 'shared_memory')
    except Exception: pass
o_kp, o_sc, o_ds, size = _layout(A.ncam, A.topk)
vin = np.ndarray((A.ncam, A.h, A.w), np.uint8, buffer=si.buf); cnt = np.ndarray((A.ncam,), np.int32, buffer=so.buf)
kp = np.ndarray((A.ncam, A.topk, 2), np.float32, buffer=so.buf, offset=o_kp); sc = np.ndarray((A.ncam, A.topk), np.float32, buffer=so.buf, offset=o_sc)
ds = np.ndarray((A.ncam, A.topk, DESC), np.float32, buffer=so.buf, offset=o_ds)
slow = {int(a): float(b) for a, b in [F['slow'].split(':')]} if 'slow' in F else {}
os.write(out_fd, f'READY {os.getpid()} fake\n'.encode()); k = 0
while True:
    st['busy'] = False
    if st['stop']: os._exit(0)
    b = b''
    while len(b) < REQ.size:
        c = os.read(0, REQ.size - len(b))
        if not c:
            time.sleep(float(F.get('linger', 0))); os._exit(0)
        b += c
    st['busy'] = True; k += 1
    seq, top_k, thr = REQ.unpack(b); ok = 1
    if str(k) == F.get('exit'): os._exit(3)
    time.sleep(slow.get(k, 0.0))
    if str(k) == F.get('raise'): ok = 0
    else:
        for c in range(A.ncam):
            n = min(top_k, 5 + c); cnt[c] = n
            kp[c, :n, 0] = vin[c, 0, :n]; kp[c, :n, 1] = seq; sc[c, :n] = vin[c, 1, :n] / 255.0; ds[c, :n] = vin[c, 2, :n, None] + np.arange(DESC, dtype=np.float32)
    os.write(out_fd, ANS.pack(seq, ok))
