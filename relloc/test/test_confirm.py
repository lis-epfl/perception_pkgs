#!/usr/bin/env python3
"""Pair-mode confirmation (core/rule15.PairLink): 'once' (the rule up to dc17349: confirmed at the first agreement within m / d, held until the
own lock ends) and 'continuous' (confirmed only while the two estimates agree at the latest check: every change of either, every new peer
header), and the fused confirmed estimate (est_fuse: the average of the own estimate and the inverse of the peer's).  usage: python3 test/test_confirm.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from core import rule15 as R
F = []
def check(name, ok, detail=''):
    print(('ok    ' if ok else 'FAIL  ') + name + ('' if ok else f'   {detail}')); ok or F.append(name)
def inv(X): return R.est_inverse(np.array(X, float))
Xt = np.array([30.0, 1.0, -2.0, 0.3]); p = np.array([2.0, 1.0, 1.5])            # true transform: peer world -> own; peer position (peer world)
def msg(Y, lid=1, st='provisional'): return {'drone': 6, 'peer': 3, 'epoch': 0, 'peer_epoch': 0, 'ack_id': None, 'status': st, 'est': np.array(Y, float), 'lock_id': lid, 'need_ack': False}
def link(**kw):
    L = R.PairLink(3, 6, **kw); L.peer_header(0, p, 0.0); return L
# agreement 4 cm apart
Y = inv(Xt + np.array([0.0, 0.04, 0.0, 0.0]))
for mode in ('once', 'continuous'):
    L = link(m=0.10, d=1.0, continuous=(mode == 'continuous'), fuse=True); L.own_lock(1.0, Xt); L.on_msg(msg(Y), 1.1)
    o = L.output(); a = R._Rz(o['confirmed'][0]) @ p + o['confirmed'][1:4]; at = R._Rz(Xt[0]) @ p + Xt[1:4]
    check(f'{mode}: 4 cm apart -> confirmed, the fused estimate maps the peer 2 cm from the own one (midpoint)', L.confirmed and abs(np.linalg.norm(a - at) - 0.02) < 1e-9, (L.confirmed, a - at))
    # the peer's estimate moves 15 cm away (a maintenance update)
    L.on_msg(msg(inv(Xt + np.array([0.0, 0.15, 0.0, 0.0]))), 2.1)
    check(f"{mode}: the peer's estimate moves to 15 cm -> {'still confirmed (held)' if mode == 'once' else 'revoked, status provisional, no confirmed output'}",
          (L.confirmed and L.output()['confirmed'] is not None) if mode == 'once' else (not L.confirmed and L.status == 'provisional' and L.output()['confirmed'] is None and L.n_revoked == 1), (L.confirmed, L.status))
    L.on_msg(msg(inv(Xt + np.array([0.0, 0.03, 0.0, 0.0]))), 3.1)
    check(f'{mode}: back within 10 cm -> confirmed again', L.confirmed)
# continuous: a yaw difference of 1.5 deg (limit 1 deg) revokes; the peer's position matters through the lever of a yaw difference
L = link(m=0.10, d=1.0, continuous=True, fuse=False); L.own_lock(1.0, Xt); L.on_msg(msg(inv(Xt + np.array([0.6, 0.0, 0.0, 0.0]))), 1.1)
c1 = L.confirmed; L.on_msg(msg(inv(Xt + np.array([1.5, 0.0, 0.0, 0.0]))), 2.1)
check('continuous: 0.6 deg apart confirmed, 1.5 deg apart revoked (limit 1 deg)', c1 and not L.confirmed, (c1, L.confirmed))
L = link(m=0.10, d=1.0, continuous=True); L.own_lock(1.0, Xt); L.on_msg(msg(inv(Xt + np.array([0.8, 0.0, 0.0, 0.0]))), 1.1); c1 = L.confirmed
L.peer_header(0, p + np.array([8.0, 0.0, 0.0]), 2.0)
check('continuous: 0.8 deg apart confirmed near the origin, revoked when the peer is 8 m further (the lever: 11 cm)', c1 and not L.confirmed, (c1, L.confirmed))
# continuous: the peer withdraws its lock -> revoked
L = link(m=0.10, d=1.0, continuous=True); L.own_lock(1.0, Xt); L.on_msg(msg(Y), 1.1); c1 = L.confirmed
L.on_msg({'drone': 6, 'peer': 3, 'epoch': 0, 'peer_epoch': 0, 'ack_id': None, 'status': 'withdrawn', 'est': None, 'lock_id': 1, 'need_ack': False}, 2.0)
check('continuous: the peer withdraws -> revoked', c1 and not L.confirmed and L.output()['confirmed'] is None)
# defaults unchanged: once, 20 cm / 2 deg, own estimate on the confirmed stream
L = R.PairLink(3, 6); L.peer_header(0, p, 0.0); L.own_lock(1.0, Xt); L.on_msg(msg(inv(Xt + np.array([0.0, 0.18, 0.0, 0.0]))), 1.1)
check('defaults (once, 20 cm / 2 deg, no fusion): 18 cm apart confirmed, the confirmed output is the own estimate', L.confirmed and np.array_equal(L.output()['confirmed'], Xt))
print('\nall confirmation checks passed' if not F else f'\n{len(F)} FAILED'); sys.exit(1 if F else 0)
