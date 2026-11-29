#!/usr/bin/env python3
"""The nearest-first rule of live/receiver.LiveNode (RELLOC_NEAREST_FIRST, review24 GL "R1n") on hand-made keyframe times, CPU only.
node15.Node.requests is replaced by its pairing logic for a searching / locked peer (the decode, epoch and clock mapping are not under
test: dec['tp'] is the peer keyframe time on the own clock); own_ready and SolveQueue are node15's. Checks, one line each, exit 1 on a failure:
  nearest      both own keyframes exist at decode: only the nearer is pushed (rank 0), the other is held
  release      the nearest solve has a pose with >= 8 inliers: the held keyframe is pushed as rank 1
  no_release   < 8 inliers, or no pose: nothing more is pushed for that keyframe
  defer        the next own keyframe will be nearer: nothing is pushed at decode; own_ready pushes the new nearest (rank 0), the old one is held
  late_pair    an own keyframe processed after the release, within +-win, is pushed at once as rank 1
  locked       a locked peer gets node15's pairing unchanged (the nearest only)
  queue_cond2  a released rank-1 request is skipped by SolveQueue.pop_r once the peer is locked
  off          nearest_first=False is node15's pairing (every own keyframe within +-win pushed at decode)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live import paths   # noqa: F401
import node15
from live import receiver as RCV

TP = {}
def fake_requests(self, pid, kf):
    p = self.peers[pid]; tp = TP[kf]
    dec = {'hdr': {'kf': kf, 'epoch': 0, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0, 'x': 0.0, 'y': 0.0, 'z': 0.0, 't': tp, 'health': 255}, 'cams': [1], 'tp': tp}
    dt = np.abs(self.own_t - tp); cand = [int(i) for i in np.argsort(dt, kind='stable') if dt[i] <= self.win]
    if p.lock.locked: return dec, cand[:1]
    p.buf[kf] = {'dec': dec, 'tp': tp, 'solved': set(cand), 'best': float(dt[cand[0]]) if cand else np.inf}
    return dec, cand
node15.Node.requests = fake_requests

class Locked:
    def __init__(self): self.locked = False
    def reset(self): self.locked = False

def make(nearest=True, own=(0.75, 1.0)):
    nd = RCV.LiveNode(None, lambda A, B: {}, lambda i: None, list(own), win=0.25, rig='drone4', pair_protocol=False, nearest_first=nearest)
    nd.add_peer(6, None); nd.peers[6].lock = Locked(); return nd

R = []
def check(name, ok, info=''):
    R.append(ok); print(('ok   ' if ok else 'FAIL ') + name + (f'  ({info})' if info else ''))

# nearest + release / no_release
nd = make(); TP[10] = 1.0; dec, c = nd.requests(6, 10)
check('nearest', c == [1] and nd.r1[(6, 10)]['held'] == [0], f'pushed {c}, held {nd.r1[(6, 10)]["held"]}')
rel = nd.r1_done(6, dec, 1, {'v': np.zeros(5), 'ninl': 30})
check('release', [(j[2], j[3]) for j in rel] == [(0, 1)], f'released {[(j[2], j[3]) for j in rel]}')
nd = make(); dec, c = nd.requests(6, 10); rel5 = nd.r1_done(6, dec, 1, {'v': np.zeros(5), 'ninl': 5})
nd2 = make(); dec2, _ = nd2.requests(6, 10); reln = nd2.r1_done(6, dec2, 1, {'v': None, 'ninl': 0})
check('no_release', rel5 == [] and reln == [] and nd.r1_done(6, dec, 1, {'v': np.zeros(5), 'ninl': 30}) == [], 'below 8 inliers / no pose / second call')

# defer: tp 1.20, own 0.75 / 1.00 exist, the next (1.25) will be nearer
nd = make(); TP[11] = 1.2; dec, c = nd.requests(6, 11)
i = nd.add_own_keyframe(1.25); jobs = nd.own_ready(i)
check('defer', c == [] and [(j[2], j[3]) for j in jobs] == [(2, 0)] and nd.r1[(6, 11)]['held'] == [1],
      f'at decode {c}, own_ready {[(j[2], j[3]) for j in jobs]}, held {nd.r1[(6, 11)]["held"]}')

# late_pair: release first, then a later own keyframe within the window
nd = make(own=(0.75, 1.0)); TP[12] = 1.05; dec, c = nd.requests(6, 12)
rel = nd.r1_done(6, dec, 1, {'v': np.zeros(5), 'ninl': 40})
i = nd.add_own_keyframe(1.25); jobs = nd.own_ready(i)
check('late_pair', c == [1] and [(j[2], j[3]) for j in rel] == [] and [(j[2], j[3]) for j in jobs] == [(2, 1)],
      f'pushed {c}, released {[(j[2], j[3]) for j in rel]}, own_ready {[(j[2], j[3]) for j in jobs]}')

# locked: node15's pairing
nd = make(); nd.peers[6].lock.locked = True; TP[13] = 1.0; dec, c = nd.requests(6, 13)
check('locked', c == [1] and (6, 13) not in nd.r1, f'pushed {c}')

# queue_cond2: a released rank-1 request is skipped by pop_r after the lock
nd = make(); TP[14] = 1.0; dec, c = nd.requests(6, 14); q = RCV.LiveQueue(nd); q.push(0.0, 6, dec, c)
it = q.pop_r(); rel = nd.r1_done(6, dec, it[3], {'v': np.zeros(5), 'ninl': 30}); q.push_jobs(0.1, rel)
nd.peers[6].lock.locked = True; nd.peers[6].epoch = 0
check('queue_cond2', it[4] == 0 and len(rel) == 1 and q.pop_r() is None, f'first {it[3:]}, released {len(rel)}')

# off: node15's pairing
nd = make(nearest=False); TP[15] = 1.0; dec, c = nd.requests(6, 15)
check('off', c == [1, 0], f'pushed {c}')

print('ALL PASSED' if all(R) else f'FAILED: {R.count(False)}')
sys.exit(0 if all(R) else 1)
