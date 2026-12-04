#!/usr/bin/env python3
"""Graph mode (live/graph.py) on a fake node: transforms, heartbeat codec, own edges (lock, refresh, withdraw, expiry), adopted and chained
transforms, the three path rules, loop checks (pass / fail and which edge goes: yaw sigma / sqrt(inliers), a checked edge counting half;
the rule before by setting), the two-way check from the heartbeats (no pair-protocol
messages in graph mode), ranking (number, signal with threshold and hysteresis), the 2 + 2 jobs and the subscriptions they ask for, VIO
epochs. CPU only, no ROS.  usage: python3 test/test_graph.py"""
import os, sys, math, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from live import graph as G

FAILS = []
def check(name, ok, detail=''):
    print(('ok    ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({detail})')); (None if ok else FAILS.append(name))
def close(a, b, tol=1e-6): return all(abs(x - y) <= tol for x, y in zip(a, b))


class Obj:
    def __init__(self, **kw): self.__dict__.update(kw)

class FakeNode:
    """node15 as the graph sees it: peers with lock / maint / t_lock / epoch / link, and drop_lock."""
    def __init__(self): self.peers = {}; self.drops = []
    def lock(self, pid, X, t, sy=0.05, epoch=0, ninl=None):
        m = {'sy': sy} if ninl is None else {'sy': sy, 'ninl': ninl}     # a solve of the lock (node15: the PeerLock members carry sy and ninl)
        self.peers[pid] = Obj(lock=Obj(locked=True, members=[dict(m), dict(m, ninl=ninl - 7) if ninl is not None else dict(m)]), maint=Obj(est=np.array(X, float), t_gate=t), t_lock=t, epoch=epoch, link=None)
    def refresh(self, pid, X, t): p = self.peers[pid]; p.maint.est = np.array(X, float); p.maint.t_gate = t
    def withdraw(self, pid): p = self.peers[pid]; p.lock.locked = False; p.maint.est = None
    def drop_lock(self, pid, t, why): self.drops.append((pid, why)); self.withdraw(pid); return True


def world(seed=1, n=6):
    r = random.Random(seed); return {i: (r.uniform(-180, 180), r.uniform(-5, 5), r.uniform(-5, 5), r.uniform(-0.5, 0.5)) for i in range(n)}

def true_X(W, a, b): return G.x_compose(G.x_inverse(W[a]), W[b])          # b's world into a's

def mkgraph(me, nd, **kw):
    logs = []; g = G.Graph(me, nd, G.Cfg(**kw), lambda kind, **k: logs.append((kind, k)), session=1000 + me)
    return g, logs

def hb_from(other, t, pos, epoch=0, S=(), U=(), dropped=()):
    """the heartbeat datagram another drone sends (its own edges from its graph object)."""
    E = [(p, e.eb if e.eb is not None else 0, e.eid[1], e.X, e.made, e.ref, e.sy, e.hb_flag(), e.ninl) for p, e in other.own.items()]
    return G.encode_hb(other.me, epoch, other.session, t, pos, b'\0' * 6, E, list(dropped), list(S), list(U))


def main():
    W = world(); P = {i: (0.5 * i, 1.0, 1.2) for i in range(6)}          # positions in each drone's own world
    # transforms
    X = (33.0, 1.0, -2.0, 0.5); p = (0.3, -0.7, 1.1)
    check('compose with inverse is identity', close(G.x_apply(G.x_compose(X, G.x_inverse(X)), p), p))
    check('true transforms chain', close(G.x_compose(true_X(W, 0, 1), true_X(W, 1, 2)), true_X(W, 0, 2), 1e-9))
    # heartbeat codec
    hb = G.encode_hb(3, 260, 99, 12.5, (1, 2, 3), bytes(range(6)), [(6, 1, 7, (10.0, 1.0, 2.0, 3.0), 10.0, 12.0, 0.04, True, 512)], [5, 9], [6, 10], [1])
    h = G.decode_hb(hb)
    check('heartbeat round trip', h is not None and h['drone'] == 3 and h['epoch'] == 260 % 256 and h['edges'][0]['peer'] == 6 and h['edges'][0]['lid'] == 7
          and abs(h['edges'][0]['age_ref'] - 0.5) < 1e-5 and h['edges'][0]['checked'] and h['dropped'] == [5, 9] and h['S'] == [6, 10] and h['U'] == [1]
          and h['mac'] == bytes(range(6)), str(h))
    check('heartbeat size 37 + 35 per edge + lists', len(hb) == 37 + 35 + 1 + 4 + 1 + 2 + 1 + 1, len(hb))
    h8 = G.decode_hb(G.encode_hb(3, 0, 99, 12.5, (1, 2, 3), bytes(6), [(6, 1, 7, (10.0, 1.0, 2.0, 3.0), 10.0, 12.0, 0.04, True), (5, 1, 8, (0.0, 0.0, 0.0, 0.0), 10.0, 12.0, 0.04, False, 70000)], [], [], []))
    check('heartbeat carries the inliers of each lock (none given: 0 = unknown; at most 65535)', h['edges'][0]['ninl'] == 512 and [e['ninl'] for e in h8['edges']] == [0, 65535], (h['edges'], h8['edges']))
    old = bytearray(hb); old[2] = 2; old1 = bytearray(hb); old1[2] = 1
    check('heartbeats of the versions before (2: checked byte 0/1; 1: 33-B edge records) are not read', G.VER == 3 and G.decode_hb(bytes(old)) is None
          and G.decode_hb(bytes(old1)) is None and G.is_hb(bytes(old)))
    h2 = G.decode_hb(G.encode_hb(3, 0, 99, 12.5, (1, 2, 3), bytes(6), [(6, 1, 7, (0.0,) * 4, 10.0, 12.0, 0.04, f, 100) for f in (0, 1, 2)], [], [], []))
    check('checked byte 0 / 1 / 2 (2 = two-way disagreement)', [(e['flag'], e['checked']) for e in h2['edges']] == [(0, False), (1, True), (2, False)], h2['edges'])
    check('not a heartbeat: calibration / keyframe datagrams', not G.is_hb(b'RC' + b'\0' * 40) and not G.is_hb(b'R2' + b'\0' * 40))

    # A (0) locks B (1); B and C (2) each run a graph; C hears A's heartbeat only through ... every drone hears every heartbeat here
    nA, nB, nC = FakeNode(), FakeNode(), FakeNode()
    gA, lA = mkgraph(0, nA); gB, lB = mkgraph(1, nB); gC, lC = mkgraph(2, nC)
    for g, me in ((gA, 0), (gB, 1), (gC, 2)):
        for o in (0, 1, 2):
            if o != me: g.heard[o] = {'t': 0.0, 'epoch': 0, 'session': 1000 + o, 'pos': P[o], 'mac': b'\0' * 6, 'edges': {}, 'S': [], 'U': []}
    t = 1.0
    nA.lock(1, true_X(W, 0, 1), t)
    hbA, wA, _ = gA.step(t, P[0], 0)
    check('own lock becomes an edge, heartbeat at once', 1 in gA.own and hbA is not None and gA.out[1]['kind'] == 'own')
    gB.on_heartbeat(hb_from(gA, t, P[0]), t + 0.01); gB.step(t + 0.01, P[1], 0)
    check('the other drone adopts it at once (inverse)', 0 in gB.out and gB.out[0]['kind'] == 'adopted' and close(gB.out[0]['X'], true_X(W, 1, 0), 1e-4), gB.out.get(0))
    # B locks C; A learns A <- C as a chain through B
    nB.lock(2, true_X(W, 1, 2), t + 0.5); gB.step(t + 0.5, P[1], 0)
    gA.on_heartbeat(hb_from(gB, t + 0.5, P[1]), t + 0.51); gA.step(t + 0.51, P[0], 0)
    check('chain A <- B <- C', 2 in gA.out and gA.out[2]['kind'] == 'chained' and gA.out[2]['hops'] == 2 and close(gA.out[2]['X'], true_X(W, 0, 2), 1e-4), gA.out.get(2))
    # C locks A: triangle A-B-C, consistent -> every edge checked (seen from C, which holds C<-A and hears A's and B's edges)
    nC.lock(0, true_X(W, 2, 0), t + 1.0)
    gC.on_heartbeat(hb_from(gA, t + 1.0, P[0]), t + 1.0); gC.on_heartbeat(hb_from(gB, t + 1.0, P[1]), t + 1.0); gC.step(t + 1.0, P[2], 0)
    check('consistent triangle: edges checked', any(k == 'graph_loop' and d['ok'] for k, d in lC) and gC.out[1]['checked'], [x for x in lC if x[0] == 'graph_loop'])
    # an owner's revocation (byte 2: its two-way disagrees) clears this drone's triangle mark on that edge; a passed triangle does not
    # check it again while it is bad, and the triangle is not re-tested at every step
    nl = gC.cnt['loop_ok']; eB = next(iter(gB.own.values())); eB.bad = True; eB.chk2 = False; eB.remark()
    gC.on_heartbeat(hb_from(gB, t + 1.2, P[1]), t + 1.2); gC.step(t + 1.2, P[2], 0); gC.step(t + 1.3, P[2], 0)
    eBC = gC.heard[1]['edges'][eB.eid]
    check("owner says two-way disagrees: the edge is unchecked here (B is now reached over the checked chain via A), triangle re-tested once, not every step",
          not eBC.checked and eBC.bad and gC.out[1]['checked'] and list(eB.eid) not in gC.out[1]['edges'] and gC.cnt['loop_ok'] == nl + 1, (eBC.checked, eBC.bad, gC.out[1], gC.cnt['loop_ok'], nl))
    # an inconsistent triangle: C's lock of A is 0.6 m off -> the weakest edge goes; make C's lock the weakest (larger yaw sigma)
    nC2 = FakeNode(); gC2, lC2 = mkgraph(2, nC2)
    for o in (0, 1): gC2.heard[o] = {'t': 0.0, 'epoch': 0, 'session': 1000 + o, 'pos': P[o], 'mac': b'\0' * 6, 'edges': {}, 'S': [], 'U': []}
    Xbad = true_X(W, 2, 0); Xbad = (Xbad[0], Xbad[1] + 0.6, Xbad[2], Xbad[3])
    nC2.lock(0, Xbad, t + 1.0, sy=0.15)
    gC2.on_heartbeat(hb_from(gA, t + 1.0, P[0]), t + 1.0); gC2.on_heartbeat(hb_from(gB, t + 1.0, P[1]), t + 1.0); gC2.step(t + 1.0, P[2], 0)
    fails = [d for k, d in lC2 if k == 'graph_loop' and not d['ok']]
    check('wrong lock: loop fails, the weakest (own, sigma larger) is dropped', fails and nC2.drops == [(0, 'loop')] and 0 not in gC2.own, (fails, nC2.drops))
    gC2.step(t + 1.1, P[2], 0)
    check('... and the drone still knows A through B (chain)', gC2.out.get(0, {}).get('kind') == 'chained', gC2.out.get(0))
    # which edge of a failed triangle goes (2 Dec 2026): the largest yaw sigma / sqrt(inliers), a checked edge counting half.
    # Triangle A's lock of B, B's lock of C, C's lock of A (60 cm off, so that the loop fails), seen from C.
    def failing(a, b, c, mark=False, **kw):
        nA_, nB_, nC_ = FakeNode(), FakeNode(), FakeNode(); gA_, _ = mkgraph(0, nA_); gB_, _ = mkgraph(1, nB_); gC_, lC_ = mkgraph(2, nC_, **kw)
        for o in (0, 1): gC_.heard[o] = {'t': 0.0, 'epoch': 0, 'session': 1000 + o, 'pos': P[o], 'mac': b'\0' * 6, 'edges': {}, 'S': [], 'U': []}
        nA_.lock(1, true_X(W, 0, 1), 5.0, **a); gA_.step(5.0, P[0], 0); nB_.lock(2, true_X(W, 1, 2), 5.0, **b); gB_.step(5.0, P[1], 0)
        nC_.lock(0, Xbad, 5.0, **c); gC_.step(5.0, P[2], 0)                       # no edge of the others heard yet: no triangle
        if mark: gC_.own[0].checked = True
        gC_.on_heartbeat(hb_from(gA_, 5.1, P[0]), 5.1); gC_.on_heartbeat(hb_from(gB_, 5.1, P[1]), 5.1); gC_.step(5.1, P[2], 0)
        f = [d for k, d in lC_ if k == 'graph_loop' and not d['ok']]
        return (f[0]['dropped'][0] if f else None), nC_.drops, f, gC_
    who, drops, f, g_ = failing(dict(sy=0.12, ninl=900), dict(sy=0.05, ninl=600), dict(sy=0.10, ninl=100))
    check('failed loop: the largest yaw sigma / sqrt(inliers) goes (C: 0.10 / 10; A has the larger sigma, 0.12 / 30)', who == 2 and drops == [(0, 'loop')]
          and g_.own == {} and close(f[0]['q'], [0.12 / 30, 0.05 / math.sqrt(600), 0.10 / 10], 1e-5) and f[0]['chk'] == [False, False, False], (who, drops, f))
    who, drops, f, g_ = failing(dict(sy=0.09, ninl=900), dict(sy=0.05, ninl=900), dict(sy=0.10, ninl=400), mark=True)
    who0, drops0, _, _ = failing(dict(sy=0.09, ninl=900), dict(sy=0.05, ninl=900), dict(sy=0.10, ninl=400))
    check('a checked edge counts half: C (0.005, checked: 0.0025) stays, A (0.003) is no longer used; unchecked, C goes', who == 0 and drops == [] and 0 in g_.own
          and any(e[0] == 0 for e in g_.black) and f[0]['chk'] == [False, False, True] and who0 == 2 and drops0 == [(0, 'loop')], (who, drops, f, who0, drops0))
    who, drops, f, g_ = failing(dict(sy=0.12, ninl=900), dict(sy=0.05), dict(sy=0.10, ninl=100))
    check('an inlier count unknown: the three are compared on the yaw sigma alone (A: 0.12)', who == 0 and drops == [] and close(f[0]['q'], [0.12, 0.05, 0.10], 1e-6), (who, drops, f))
    who, drops, f, g_ = failing(dict(sy=0.12, ninl=900), dict(sy=0.05, ninl=600), dict(sy=0.10, ninl=100), drop='sigma')
    check("drop='sigma' (RELLOC_GRAPH_DROP=sigma): the rule before, the largest path sigma (A: 7.2 cm; C: 6 cm)", who == 0 and drops == []
          and close(f[0]['q'], [0.072 + 0.0025 * 0.1, 0.03 + 0.0025 * 0.1, 0.06 + 0.0025 * 0.1], 1e-4), (who, drops, f))
    # path rules: two routes 0 -> 3: direct (a poor lock, 9 s old: sigma 3 x 3 + 2.25 cm) or via 4 (two fresh good locks: 3 + 3 cm);
    # 'sum' and 'conf' take the chain, 'hops' the direct edge. (With equal quality a direct edge always wins 'sum': 10 s of drift is 2.5 cm,
    # less than a second edge's 3 cm, as the graph study found one lock better than a chain of two: 2.4 vs 4.1 cm.)
    for mode, want in (('sum', 2), ('conf', 2), ('hops', 1)):
        n = FakeNode(); g, _ = mkgraph(0, n, path=mode)
        n.lock(3, true_X(W, 0, 3), 0.0, sy=0.15); n.lock(4, true_X(W, 0, 4), 9.0)
        g.heard[4] = {'t': 9.0, 'epoch': 0, 'session': 1004, 'pos': P[4], 'mac': b'\0' * 6, 'edges': {}, 'S': [], 'U': []}
        g.heard[3] = {'t': 9.0, 'epoch': 0, 'session': 1003, 'pos': P[3], 'mac': b'\0' * 6, 'edges': {}, 'S': [], 'U': []}
        e43 = G.Edge(4, 3, true_X(W, 4, 3), 9.0, 9.0, 0.05, (4, 1), False, 0, 0); g.heard[4]['edges'][(4, 1)] = e43
        g.step(9.0, P[0], 0)
        check(f"path rule '{mode}': {'the fresh 2-edge chain' if want == 2 else 'the direct (stale) edge'}", g.out[3]['hops'] == want, g.out[3])
    # 'sum_chk' (default since 4 Dec 2026): a checked edge's sigma counts half. Two routes 0 -> 3: direct (fresh, sy 0.075: 4.5 cm) or via
    # 4 (two fresh good locks: 3 + 3 cm). Unchecked, 'sum' and 'sum_chk' take the direct edge; with both chain edges checked (1.5 + 1.5 cm)
    # 'sum_chk' takes the chain, 'sum' still the direct one; the status sigma stays the plain sum (6 cm).
    for mode, chk, want in (('sum', False, 1), ('sum_chk', False, 1), ('sum', True, 1), ('sum_chk', True, 2)):
        n = FakeNode(); g, _ = mkgraph(0, n, path=mode)
        n.lock(3, true_X(W, 0, 3), 9.0, sy=0.075); n.lock(4, true_X(W, 0, 4), 9.0)
        g.heard[4] = {'t': 9.0, 'epoch': 0, 'session': 1004, 'pos': P[4], 'mac': b'\0' * 6, 'edges': {}, 'S': [], 'U': []}   # 3 not heard: no loop test
        e43 = G.Edge(4, 3, true_X(W, 4, 3), 9.0, 9.0, 0.05, (4, 1), chk, 0, 0); g.heard[4]['edges'][(4, 1)] = e43
        g.sync_own(9.0); g.own[4].checked = chk
        g.step(9.0, P[0], 0)
        check(f"path rule '{mode}', chain edges {'checked' if chk else 'unchecked'}: {'the 2-edge chain' if want == 2 else 'the direct edge'}"
              + (' (status sigma = plain sum 6 cm)' if want == 2 else ''), g.out[3]['hops'] == want and (want == 1 or abs(g.out[3]['sigma'] - 0.06) < 1e-6), g.out[3])
    check("default path rule is 'sum_chk'", G.Cfg().path == 'sum_chk', G.Cfg().path)
    # blacklist and a restarted node: drone 1's lock id 1 is dropped (blacklisted here); drone 1 restarts (new session) and numbers its
    # first new lock 1 again: that lock is used (before 4 Dec 2026 it was ignored); the same session keeps the entry
    n = FakeNode(); g, _ = mkgraph(0, n)
    ed = lambda lid, t: [(2, 0, lid, true_X(W, 1, 2), t - 0.5, t - 0.2, 0.05, False, 300)]   # made / last refresh: absolute times
    g.on_heartbeat(G.encode_hb(1, 0, 501, 10.0, P[1], b'\0' * 6, ed(1, 10.0), [], [], []), 10.0); a1 = (1, 1) in g.live_edges(10.0)
    g.on_heartbeat(G.encode_hb(1, 0, 501, 10.5, P[1], b'\0' * 6, [], [1], [], []), 10.5); b1 = (1, 1) in g.black
    g.on_heartbeat(G.encode_hb(1, 0, 501, 11.0, P[1], b'\0' * 6, ed(1, 11.0), [], [], []), 11.0); c1 = (1, 1) not in g.live_edges(11.0)
    g.on_heartbeat(G.encode_hb(1, 0, 502, 40.0, P[1], b'\0' * 6, ed(1, 40.0), [], [], []), 40.0); d1 = (1, 1) in g.live_edges(40.0) and (1, 1) not in g.black
    check('blacklist: a dropped id stays ignored in the same session; after the owner restarts (new session) its new lock 1 is used',
          a1 and b1 and c1 and d1 and g.cnt['black_cleared'] == 1, (a1, b1, c1, d1, dict(g.cnt)))
    # expiry: an own edge not refreshed for ttl is dropped through node15
    n = FakeNode(); g, _ = mkgraph(0, n, ttl=10.0); n.lock(1, true_X(W, 0, 1), 0.0)
    g.heard[1] = {'t': 10.5, 'epoch': 0, 'session': 1001, 'pos': P[1], 'mac': b'\0' * 6, 'edges': {}, 'S': [], 'U': []}
    g.step(5.0, P[0], 0); n.refresh(1, true_X(W, 0, 1), 4.0); g.step(13.9, P[0], 0); ok1 = 1 in g.own
    g.step(14.2, P[0], 0)
    check('own edge lives 10 s after its last refresh, then dropped', ok1 and n.drops == [(1, 'expired')] and 1 not in g.own, (ok1, n.drops))
    # withdrawal by node15 maintenance: the edge goes and is announced as dropped
    n = FakeNode(); g, _ = mkgraph(0, n); n.lock(1, true_X(W, 0, 1), 0.0); g.step(0.0, P[0], 0); lid = g.own[1].eid[1]
    n.withdraw(1); hb, _, _ = g.step(0.2, P[0], 0); h = G.decode_hb(hb) if hb else None
    check('withdrawn lock: edge removed, its id in the heartbeat drop list', 1 not in g.own and h is not None and lid in h['dropped'], h)
    # VIO epoch: an edge to a drone whose epoch changed is not used
    n = FakeNode(); g, _ = mkgraph(0, n); n.lock(1, true_X(W, 0, 1), 0.0, epoch=0)
    g.heard[1] = {'t': 0.0, 'epoch': 1, 'session': 1001, 'pos': P[1], 'mac': b'\0' * 6, 'edges': {}, 'S': [], 'U': []}
    g.step(0.1, P[0], 0)
    check('edge to a drone whose VIO epoch changed: not used', 1 not in g.out, g.out.get(1))

    # two-way check from the heartbeats: A's lock of B against B's own lock of A (graph mode sends no pair-protocol messages)
    def hrd(o): return {'t': 0.0, 'epoch': 0, 'session': 1000 + o, 'pos': P[o], 'mac': b'\0' * 6, 'edges': {}, 'S': [], 'U': []}
    def pair(dx, dyaw):
        nA, nB = FakeNode(), FakeNode(); gA, lA = mkgraph(0, nA); gB, _ = mkgraph(1, nB); gA.heard[1] = hrd(1); gB.heard[0] = hrd(0)
        nA.lock(1, true_X(W, 0, 1), 2.0); gA.step(2.0, P[0], 0)
        Y = true_X(W, 1, 0); nB.lock(0, (Y[0] + dyaw, Y[1] + dx, Y[2], Y[3]), 2.1); gB.step(2.1, P[1], 0)
        gA.on_heartbeat(hb_from(gB, 2.1, P[1]), 2.11); gA.step(2.11, P[0], 0)
        return nA, nB, gA, lA, gB
    nA, nB, gA, lA, gB = pair(0.05, 0.3)
    hb = G.decode_hb(gA.heartbeat(2.2))
    check('two-way: B\'s lock of A agrees (5 cm, 0.3 deg) -> both edges checked, in the heartbeat too',
          gA.own[1].checked and gA.out[1]['checked'] and gA.cnt['checked_2way'] == 1 and hb['edges'][0]['checked']
          and [d['ok'] for k, d in lA if k == 'graph_pair'] == [True], ([d for k, d in lA if k == 'graph_pair'], gA.cnt))
    nA, nB, gA, lA, gB = pair(0.40, 0.0)
    check('two-way: 40 cm apart -> not checked, nothing dropped', not gA.own[1].checked and nA.drops == [] and gA.cnt['pair_disagree'] == 1
          and 1 in gA.out, (gA.cnt, nA.drops))
    gA.on_heartbeat(hb_from(gB, 2.3, P[1]), 2.31); gA.step(2.31, P[0], 0)
    n1 = len([1 for k, d in lA if k == 'graph_pair'])
    nB.refresh(0, true_X(W, 1, 0), 3.0); gB.step(3.0, P[1], 0); gA.on_heartbeat(hb_from(gB, 3.0, P[1]), 3.01); gA.step(3.01, P[0], 0)
    check('two-way: checked again only when an estimate changes (B refreshed to agree -> checked)',
          n1 == 1 and len([1 for k, d in lA if k == 'graph_pair']) == 2 and gA.own[1].checked, (n1, [d for k, d in lA if k == 'graph_pair']))
    nA, nB, gA, lA, gB = pair(0.0, 2.5)
    check('two-way: 2.5 deg of yaw apart -> not checked', not gA.own[1].checked and gA.cnt['pair_disagree'] == 1, gA.cnt)
    nA, nB, gA, lA, gB = pair(0.10, 0.0)
    check('two-way: 10 cm apart -> not checked (limit 7 cm / 1 deg since 4 Dec 2026, the pair-mode confirmation)', not gA.own[1].checked and gA.cnt['pair_disagree'] == 1, gA.cnt)
    nA, nB, gA, lA, gB = pair(0.0, 1.5)
    check('two-way: 1.5 deg of yaw apart -> not checked', not gA.own[1].checked and gA.cnt['pair_disagree'] == 1, gA.cnt)
    # continuous (since 4 Dec 2026): agreement checks, a later disagreement revokes (bad, byte 2 in the heartbeat), agreement again restores;
    # re-checked every 1 s at B's latest position even with no estimate change; B's lock of me gone -> the two-way mark goes
    nA, nB, gA, lA, gB = pair(0.03, 0.2); ok0 = gA.own[1].checked
    Y = true_X(W, 1, 0); nB.refresh(0, (Y[0] + 1.6, Y[1], Y[2], Y[3]), 2.5); gB.step(2.5, P[1], 0); gA.on_heartbeat(hb_from(gB, 2.5, P[1]), 2.51); hb = gA.step(2.51, P[0], 0)[0]
    rv = (not gA.own[1].checked and gA.own[1].bad and gA.cnt['pair_revoked'] == 1 and gA.out[1]['checked'] is False and hb is not None
          and G.decode_hb(hb)['edges'][0]['flag'] == 2)
    nB.refresh(0, (Y[0] + 0.2, Y[1] + 0.02, Y[2], Y[3]), 3.0); gB.step(3.0, P[1], 0); gA.on_heartbeat(hb_from(gB, 3.0, P[1]), 3.01); gA.step(3.01, P[0], 0)
    back = gA.own[1].checked and not gA.own[1].bad
    check('two-way continuous: checked, revoked at a 1.6-deg disagreement (bad, byte 2 sent at once), checked again when they agree', ok0 and rv and back, (ok0, rv, back, gA.cnt))
    n0 = len([1 for k, d in lA if k == 'graph_pair']); farP = (P[1][0] + 30.0, P[1][1], P[1][2])   # B 30 m away: the 0.2-deg yaw difference -> 10 cm
    gA.on_heartbeat(hb_from(gB, 3.5, farP), 3.5); gA.step(3.5, P[0], 0); early = gA.own[1].checked
    gA.on_heartbeat(hb_from(gB, 4.05, farP), 4.05); gA.step(4.05, P[0], 0)
    check('two-way continuous: re-checked every 1 s at B\'s latest position (B 30 m away: 0.2 deg -> 10 cm, revoked at the 1-s re-check, not before)',
          early and not gA.own[1].checked and gA.own[1].bad, (early, gA.own[1].checked, gA.cnt))
    nA, nB, gA, lA, gB = pair(0.03, 0.2); ok0 = gA.own[1].checked
    nB.withdraw(0); gB.step(2.6, P[1], 0); gA.on_heartbeat(hb_from(gB, 2.6, P[1]), 2.61); gA.step(2.61, P[0], 0)
    check('two-way continuous: B withdraws its lock of me -> my edge loses its two-way mark', ok0 and not gA.own[1].checked and not gA.own[1].bad, (ok0, gA.own[1].checked))

    # event sharing (RELLOC_EVENT_SHARE): a heartbeat whose edges changed marks the graph dirty (the node steps at once); a new own lock is
    # announced at once even right after a periodic heartbeat; without it the 50-ms gap holds
    for ev_, want in ((True, True), (False, False)):
        nA, nB = FakeNode(), FakeNode(); gA, _ = mkgraph(0, nA, event=ev_); gB, _ = mkgraph(1, nB, event=ev_); gA.heard[1] = hrd(1); gB.heard[0] = hrd(0)
        hb0, _, _ = gA.step(5.0, P[0], 0); nA.lock(1, true_X(W, 0, 1), 5.01); hb1, _, _ = gA.step(5.01, P[0], 0)
        check(f"event {'on' if ev_ else 'off'}: heartbeat 10 ms after the periodic one {'sent at once' if want else 'held (50-ms gap)'}", hb0 is not None and (hb1 is not None) == want, (hb0 is None, hb1 is None))
        if ev_:
            d0 = gB.dirty; gB.on_heartbeat(hb1, 5.012); d1 = gB.dirty; gB.step(5.012, P[1], 0); d2 = gB.dirty
            gB.on_heartbeat(G.encode_hb(0, 0, gA.session, 5.1, P[0], b'\0' * 6, [(p_, e.eb or 0, e.eid[1], e.X, e.made, e.ref, e.sy, e.checked) for p_, e in gA.own.items()], [], [], []), 5.11); d3 = gB.dirty
            check('event on: a heartbeat with a new edge marks the graph dirty, the step clears it, a repeated heartbeat does not', (d0, d1, d2, d3) == (False, True, False, False) and gB.out[0]['kind'] == 'adopted', (d0, d1, d2, d3))

    # ranking and jobs: 8 other drones, by number; A = 4
    n = FakeNode(); g, logs = mkgraph(4, n)
    for o in (0, 1, 2, 3, 5, 6, 7, 8): g.heard[o] = {'t': 0.0, 'epoch': 0, 'session': 1000 + o, 'pos': P[o % 6], 'mac': bytes([o] * 6), 'edges': {}, 'S': [], 'U': []}
    _, wants, _ = g.step(0.1, P[0], 0)
    check('by number: top 4 = 3, 5, 2, 6; searches 3 and 5; nothing to update', g.top == [3, 5, 2, 6] and g.S == [3, 5] and g.U == [], (g.top, g.S, g.U))
    check('subscriptions asked: 4 Hz for the searches, 0 for the others', wants[3] == 4 and wants[5] == 4 and wants[2] == 0 and wants[8] == 0, wants)
    n.lock(3, (0, 0, 0, 0), 0.2); n.lock(5, (0, 0, 0, 0), 0.2); _, wants, _ = g.step(0.3, P[0], 0)
    check('after locking 3 and 5: they are updated (1 Hz), 2 and 6 searched (4 Hz)', g.U == [3, 5] and g.S == [2, 6] and wants[3] == 1 and wants[2] == 4, (g.S, g.U, wants))
    n.lock(2, (0, 0, 0, 0), 0.4); n.lock(6, (0, 0, 0, 0), 0.4); _, wants, _ = g.step(0.5, P[0], 0)
    check('top 4 all in the graph: searches go below the 4th (1 and 7)', g.S == [1, 7] and g.U == [3, 5], (g.S, g.U))
    # signal ranking with threshold and hysteresis
    class FakeRssi:
        mac = b'\1' * 6
        def __init__(self): self.v = {}
        def get(self, mac): return self.v.get(mac)
    R = FakeRssi(); n = FakeNode(); g, _ = mkgraph(4, n, rank='rssi', hyst_db=3.0, thr_dbm=-80.0); g.rssi = R
    for o in (0, 1, 2, 3, 5, 6): g.heard[o] = {'t': 0.0, 'epoch': 0, 'session': 1000 + o, 'pos': P[o % 6], 'mac': bytes([o] * 6), 'edges': {}, 'S': [], 'U': []}
    R.v = {bytes([o] * 6): v for o, v in {0: -60, 1: -62, 2: -64, 3: -66, 5: -68, 6: -85}.items()}
    g.step(0.1, P[0], 0); t1 = list(g.top)
    R.v[bytes([5] * 6)] = -63.5; g.step(0.2, P[0], 0); t2 = list(g.top)    # 5 is 2.5 dB above 3 (the weakest): below the hysteresis
    R.v[bytes([5] * 6)] = -62.5; g.step(0.3, P[0], 0); t3 = list(g.top)    # 3.5 dB above: replaces 3
    check('signal: top 4 strongest; below threshold excluded', t1 == [0, 1, 2, 3] and 6 not in g.ranking(0.3)[1], t1)
    check('signal: 3-dB hysteresis (2.5 dB keeps, 3.5 dB swaps)', t2 == [0, 1, 2, 3] and t3 == [0, 1, 5, 2], (t2, t3))
    print(f'\n{len(FAILS)} failed' if FAILS else '\nall graph checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
