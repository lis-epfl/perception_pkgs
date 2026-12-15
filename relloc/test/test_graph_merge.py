#!/usr/bin/env python3
"""Merge mode of the graph (live/graph.py, Cfg.merge / RELLOC_GRAPH_MERGE=1) on fake nodes. Off by default. One route = the chain of the
locks. The fit is the optimum of its cost (checked against an independent optimiser, with lever arms). Two opinions average by their age
weights, in position and in yaw. A lock beyond the distance limit (measured at its peer's position, height included) or the yaw limit is
left out, not dropped, several if needed, and comes back when it agrees; a lock that is the only tie is never left out. `checked` = two
routes that share no lock, made of locks close to the fit (half the two-way limits): not through an only tie, not for a loop that is kept
but open. Expired, withdrawn and restarted-VIO locks are not used; the newest of two versions is. No loop test and no blacklist in merge
mode; the two-way mark of the heartbeat is still set; jobs as without merge. The fit is redone when a lock is made or gone and every
0.2 s. Positions that are not finite or absurd, a fit that fails or does not converge: the transforms stay. Mixed fleets.
CPU only, no ROS.  usage: python3 test/test_graph_merge.py"""
import os, sys, math, random
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from live import graph as G

FAILS = []
def check(name, ok, detail=''):
    print(('ok    ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({detail})')); (None if ok else FAILS.append(name))


class Obj:
    def __init__(self, **kw): self.__dict__.update(kw)

class FakeNode:
    """node15 as the graph sees it: peers with lock / maint / t_lock / epoch, and drop_lock."""
    def __init__(self): self.peers = {}; self.drops = []
    def lock(self, pid, X, t, sy=0.05, ninl=400):
        m = {'sy': sy, 'ninl': ninl}
        self.peers[pid] = Obj(lock=Obj(locked=True, members=[dict(m)]), maint=Obj(est=np.array(X, float), t_gate=t), t_lock=t, epoch=0, link=None)
    def refresh(self, pid, X, t): p = self.peers[pid]; p.maint.est = np.array(X, float); p.maint.t_gate = t
    def withdraw(self, pid): p = self.peers[pid]; p.lock.locked = False; p.maint.est = None
    def drop_lock(self, pid, t, why): self.drops.append((pid, why)); self.withdraw(pid); return True


def world(seed=1, n=6):
    r = random.Random(seed); return {i: (r.uniform(-180, 180), r.uniform(-5, 5), r.uniform(-5, 5), r.uniform(-0.5, 0.5)) for i in range(n)}

def true_X(W, a, b): return G.x_compose(G.x_inverse(W[a]), W[b])          # b's world into a's

def shifted(X, dx=0.0, dy=0.0, dz=0.0): return (X[0], X[1] + dx, X[2] + dy, X[3] + dz)

def turned(X, deg, p):
    """X turned by deg about the point p of the peer's world: p maps to the same point, the yaw is wrong."""
    a = G.x_apply(X, p); r = G.x_apply((X[0] + deg, 0.0, 0.0, 0.0), p); return (X[0] + deg, a[0] - r[0], a[1] - r[1], a[2] - r[2])

def perr(X, Y, p): return G.dist3(G.x_apply(X, p), G.x_apply(Y, p))
def yerr(X, Y): return abs(G.wrap(X[0] - Y[0]))

def swarm(n, **kw):
    nodes = [FakeNode() for _ in range(n)]; gs = []; logs = []
    for k in range(n):
        lg = []; gs.append(G.Graph(k, nodes[k], G.Cfg(**dict(dict(merge=True), **kw)), (lambda kind, _l=lg, **k_: _l.append((kind, k_))), session=1000 + k)); logs.append(lg)
    return nodes, gs, logs

def run(gs, P, t, rounds=3):
    """every drone steps and its heartbeat reaches every other drone; a few rounds so that every lock is known everywhere. The last
    round redoes every fit at its own time (the unit under test). Returns the time of the last round."""
    for r in range(rounds):
        tr = t + 0.11 * r
        for g in gs:
            if r == rounds - 1: g.mkey = None
            hb, _, _ = g.step(tr, P[g.me], 0)
            if hb is not None:
                for o in gs:
                    if o is not g: o.on_heartbeat(hb, tr)
    return t + 0.11 * (rounds - 1)

def mesh(n, W, P, t=0.0, wrong=None, **kw):
    """n drones, every pair locked both ways with the true transforms; wrong = {(a, b): X} replaces some."""
    nd, gs, logs = swarm(n, **kw)
    for a in range(n):
        for b in range(n):
            if a != b: nd[a].lock(b, (wrong or {}).get((a, b), true_X(W, a, b)), t)
    run(gs, P, t + 0.2); return nd, gs, logs

def left(g): return sorted(e.eid for e, _, _ in g.mfit[3])

def heard(g, owner, pos, t=0.0, epoch=0):
    return g.heard.setdefault(owner, {'t': t, 'epoch': epoch, 'session': 1000 + owner, 'pos': pos, 'mac': b'\0' * 6, 'edges': {}, 'S': [], 'U': []})

def put(g, owner, peer, lid, X, made, ref, pos=(0.0, 0.0, 0.0)):
    """a lock of another drone as this graph would have it from that drone's heartbeat (without the heartbeat's single precision)"""
    heard(g, owner, pos)['edges'][(owner, lid)] = G.Edge(owner, peer, X, made, ref, 0.05, (owner, lid), False, 0, 0, 400)

def independent_optimum(g, t):
    """the fit's cost written again from its definition (rotation matrices, no graph code) and minimised by scipy from the fit's own answer:
    returns the largest move of a translation (m) and of a yaw (deg), and the cost decrease. ~0 when the fit is the optimum."""
    from scipy.optimize import least_squares
    E = g.mfit[0]; others = sorted(g.out); ix = {y: k for k, y in enumerate(others)}; c = g.c
    sg = np.array([c.sigma0 + c.merge_age * max(t - e.ref, 0.0) for e in E]); sy = c.merge_yaw * sg / c.sigma0
    def Rz(d): a = math.radians(d); return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    def T(x, k): return (0.0, np.zeros(3)) if k == g.me else (x[4 * ix[k]], x[4 * ix[k] + 1:4 * ix[k] + 4])
    def res(x):
        r = []
        for e, s, s_y in zip(E, sg, sy):
            p = np.array(g._pos(e.b)); ya, ta = T(x, e.a); yb, tb = T(x, e.b)
            qa = Rz(ya) @ (Rz(e.X[0]) @ p + np.array(e.X[1:4])) + ta; qb = Rz(yb) @ p + tb
            r += list((qa - qb) / s) + [((ya + e.X[0] - yb + 180.0) % 360.0 - 180.0) / s_y]
        return np.array(r)
    x0 = np.concatenate([np.array(g.out[y]['X'], float) for y in others]); sol = least_squares(res, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    d = (sol.x - x0).reshape(-1, 4); return float(np.max(np.abs(d[:, 1:4]))), float(np.max(np.abs(d[:, 0]))), float(0.5 * np.sum(res(x0) ** 2) - sol.cost)


def main():
    W = world(); P = {i: (0.7 * i - 1.0, 1.0 + 0.3 * i, 1.2) for i in range(6)}          # positions in each drone's own world
    TOL = 2e-5   # m: a heartbeat carries the transforms in single precision (about 1e-6 of 10 m and of 180 deg)
    T0 = (0.0, 0.0, 0.0, 0.0); Z = {i: (0.0, 0.0, 0.0) for i in range(6)}                 # worlds that coincide, drones at the origin: no lever arm
    c0 = G.Cfg()
    check('merge is off by default; limits 15 cm / 1 deg, age 1 cm/s, confirmation at half the two-way limits (7 cm / 1 deg)', c0.merge is False and c0.merge_m == 0.15 and c0.merge_deg == 1.0
          and c0.merge_age == 0.01 and c0.merge_conf_m is None and c0.merge_conf_deg is None and c0.pair_m == 0.07 and c0.pair_deg == 1.0)

    # ---- one route: the chain of the locks, also three locks away; nothing is checked
    n, gs, logs = swarm(4); n[0].lock(1, true_X(W, 0, 1), 0.0); n[1].lock(2, true_X(W, 1, 2), 0.0); n[3].lock(2, true_X(W, 3, 2), 0.0); run(gs, P, 0.2, rounds=5)
    o = gs[0].out; pth = gs[0].paths(0.64)
    check('one route: own lock, chained 2 locks away, chained 3 locks away (through a lock held the other way round)', set(o) == {1, 2, 3} and [o[y]['kind'] for y in (1, 2, 3)] == ['own', 'chained', 'chained']
          and [o[y]['hops'] for y in (1, 2, 3)] == [1, 2, 3], {k: (v['kind'], v['hops']) for k, v in o.items()})
    check("one route: the transforms are the true ones (to the heartbeat's single precision)", all(perr(o[y]['X'], true_X(W, 0, y), P[y]) < TOL for y in (1, 2, 3)))
    check('one route: the same transforms as the path rule', all(perr(o[y]['X'], pth[y][0], P[y]) < 1e-12 and yerr(o[y]['X'], pth[y][0]) < 1e-12 for y in (1, 2, 3)))
    check('one route: nothing is checked (every tie hangs on one lock)', not any(v['checked'] for v in o.values()))
    check('one route: seen from drone 2, drones 1 and 3 are adopted and drone 0 chained', gs[2].out[1]['kind'] == 'adopted' and gs[2].out[3]['kind'] == 'adopted' and gs[2].out[0]['kind'] == 'chained'
          and perr(gs[2].out[0]['X'], true_X(W, 2, 0), P[0]) < TOL)

    # ---- every pair locked both ways with the true transforms: the fit returns them, everything is checked, nothing is left out
    n, gs, logs = mesh(5, W, P)
    check('consistent locks: the true transforms from every drone', all(perr(g.out[y]['X'], true_X(W, g.me, y), P[y]) < TOL and yerr(g.out[y]['X'], true_X(W, g.me, y)) < 1e-4 for g in gs for y in g.out) and all(len(g.out) == 4 for g in gs))
    check('consistent locks: all checked, 20 locks in the fit, none left out, no failed fit', all(o['checked'] and o['locks'] == 20 and o['left_out'] == 0 for g in gs for o in g.out.values()) and all(g.cnt['merge_fail'] == 0 for g in gs))

    # ---- the fit is the optimum of its cost, with lever arms and noise (the linear start alone is not): an independent optimiser does not move it
    r = random.Random(11); FAR = {i: (4.0 * math.cos(i), 4.0 * math.sin(i) + 1.0, 1.0 + 0.2 * i) for i in range(6)}
    def noisy(X, sp=0.03, sy_=0.4): return (X[0] + r.gauss(0, sy_), X[1] + r.gauss(0, sp), X[2] + r.gauss(0, sp), X[3] + r.gauss(0, sp / 2))
    n, gs, logs = swarm(5)
    for a in range(5):
        for b in range(5):
            if a != b and (a + 2 * b) % 3: n[a].lock(b, noisy(true_X(W, a, b)), 0.05 * (a + b))
    te = run(gs, FAR, 3.0); g = gs[0]; dp, dy_, dc = independent_optimum(g, te)
    check('noisy locks, drones 4 m out: the fit is the optimum of its cost (an independent optimiser moves it by < 0.01 mm / 1e-5 deg)', dp < 1e-5 and dy_ < 1e-5 and g.cnt['merge_fail'] == 0 and len(g.mfit[0]) >= 8, (dp, dy_, dc, len(g.mfit[0])))
    far_err = max(perr(g.out[y]['X'], true_X(W, 0, y), FAR[y]) for y in g.out)
    check('... and the answer is as near the truth as the noise allows (within 15 cm at the drones; locks 3 cm / 0.4 deg noisy, 4 m out)', far_err < 0.15, far_err)

    # ---- two opinions of the same age: the middle; a pair within the two-way limit is checked, one beyond it is not
    n, gs, logs = swarm(2); n[0].lock(1, shifted(T0, dx=+0.01), 0.0); n[1].lock(0, G.x_inverse(shifted(T0, dx=-0.01)), 0.0); run(gs, Z, 0.2); o = gs[0].out[1]
    check('two locks 2 cm apart, same age: the transform is the middle', perr(o['X'], T0, Z[1]) < 1e-6, perr(o['X'], T0, Z[1]))
    check('... they agree within the two-way limit: checked, both ways', o['checked'] and o['locks'] == 2 and gs[1].out[0]['checked'])
    check('the two-way mark of the heartbeat is still set in merge mode (drones without merge read it)', gs[0].own[1].hb_flag() == 1 and gs[1].own[0].hb_flag() == 1)
    n, gs, logs = swarm(2); n[0].lock(1, shifted(T0, dx=+0.06), 0.0); n[1].lock(0, G.x_inverse(shifted(T0, dx=-0.06)), 0.0); run(gs, Z, 0.2); o = gs[0].out[1]
    check('two locks 12 cm apart: both kept (6 cm from the fit each), the middle, but NOT checked (beyond 3.5 cm)', len(gs[0].mfit[0]) == 2 and perr(o['X'], T0, Z[1]) < 1e-6 and not o['checked'], (len(gs[0].mfit[0]), o['checked']))
    n, gs, logs = swarm(2, merge_conf_m=0.15, merge_conf_deg=1.0); n[0].lock(1, shifted(T0, dx=+0.06), 0.0); n[1].lock(0, G.x_inverse(shifted(T0, dx=-0.06)), 0.0); run(gs, Z, 0.2)
    check('... checked when the confirmation limits are set as wide as the fit limits', gs[0].out[1]['checked'])

    # ---- the age weight, in position and in yaw: a lock refreshed now (3 cm) against one refreshed 5 s ago (8 cm): weights 1/9 and 1/64
    n, gs, logs = swarm(2); n[1].lock(0, G.x_inverse(shifted(T0, dx=-0.04)), 0.0); run(gs, Z, 0.2); n[0].lock(1, shifted(T0, dx=+0.04), 5.0); te = run(gs, Z, 5.0)
    e0 = gs[0].own[1]; e1 = [e for e in gs[0].live_edges(te).values() if e.a == 1][0]
    s0 = 0.03 + 0.01 * (te - e0.ref); s1 = 0.03 + 0.01 * (te - e1.ref); want = 0.04 * (1 / s0 ** 2 - 1 / s1 ** 2) / (1 / s0 ** 2 + 1 / s1 ** 2); got = G.x_apply(gs[0].out[1]['X'], Z[1])[0]
    check('age weight: the fit sits at the weighted mean of the two locks (toward the fresh one)', abs(got - want) < 2e-5 and want > 0.028 and s1 > 0.08, (got, want, s0, s1))
    n, gs, logs = swarm(2); n[1].lock(0, G.x_inverse((-0.3, 0.0, 0.0, 0.0)), 0.0); run(gs, Z, 0.2); n[0].lock(1, (0.3, 0.0, 0.0, 0.0), 5.0); te = run(gs, Z, 5.0)
    e0 = gs[0].own[1]; e1 = [e for e in gs[0].live_edges(te).values() if e.a == 1][0]; s0 = 0.03 + 0.01 * (te - e0.ref); s1 = 0.03 + 0.01 * (te - e1.ref)
    wanty = 0.3 * (1 / s0 ** 2 - 1 / s1 ** 2) / (1 / s0 ** 2 + 1 / s1 ** 2)
    check('age weight in yaw: two locks 0.6 deg apart, the yaw at their weighted mean (the yaw sigma grows with age as the position sigma)', abs(gs[0].out[1]['X'][0] - wanty) < 1e-4 and wanty > 0.2, (gs[0].out[1]['X'][0], wanty))

    # ---- a wrong lock among right ones is left out, not dropped; the transform is right; it comes back when it agrees
    n, gs, logs = mesh(3, W, P, wrong={(0, 1): shifted(true_X(W, 0, 1), dx=0.40)}); o = gs[0].out
    check('lock 40 cm off among right ones: the transform stays right', all(perr(o[y]['X'], true_X(W, 0, y), P[y]) < 1e-6 + TOL for y in (1, 2)), [perr(o[y]['X'], true_X(W, 0, y), P[y]) for y in (1, 2)])
    check('... it is left out of the fit (5 locks kept), on every drone', all(len(g.mfit[0]) == 5 and left(g) == [gs[0].own[1].eid] for g in gs), [(len(g.mfit[0]), left(g)) for g in gs])
    check('... it is NOT dropped: the owner keeps it, it stays in the heartbeat, no drone blacklists it', 1 in gs[0].own and n[0].drops == [] and all(not g.black for g in gs) and gs[0].own[1].eid in gs[2].live_edges(0.5))
    check('... drone 1 is then reached through its own lock of me (adopted) and stays checked', o[1]['kind'] == 'adopted' and o[1]['checked'] and o[2]['checked'])
    gm = [kw for k, kw in logs[0] if k == 'graph_merge']
    check('... logged once as graph_merge with the lock, its drone and its distance', len(gm) == 1 and gm[0]['left_out'][0][:3] == [0, gs[0].own[1].eid[1], 1] and 0.25 < gm[0]['left_out'][0][3] < 0.55, gm)
    n[0].refresh(1, true_X(W, 0, 1), 1.0); run(gs, P, 1.0)
    check('... refreshed to the right value: back in the fit (6 locks)', len(gs[0].mfit[0]) == 6 and gs[0].out[1]['kind'] == 'own' and gs[0].out[1]['left_out'] == 0)
    n, gs, logs = mesh(3, W, P, wrong={(0, 1): shifted(true_X(W, 0, 1), dz=0.40)})
    check('a lock wrong by 40 cm in HEIGHT only is left out too', left(gs[0]) == [gs[0].own[1].eid] and perr(gs[0].out[1]['X'], true_X(W, 0, 1), P[1]) < 1e-6 + TOL)
    n, gs, logs = mesh(4, W, P, wrong={(0, 1): shifted(true_X(W, 0, 1), dx=0.40), (2, 3): shifted(true_X(W, 2, 3), dy=-0.50)})
    check('two wrong locks: both left out in the same fit, the transforms right', left(gs[0]) == sorted([gs[0].own[1].eid, gs[2].own[3].eid]) and all(perr(gs[0].out[y]['X'], true_X(W, 0, y), P[y]) < 1e-6 + TOL for y in (1, 2, 3)), left(gs[0]))

    # ---- the distance is measured at the PEER's position: a lock turned about the origin of its peer's world, the peer 6 m out
    PF = dict(P); PF[1] = (6.0, 0.0, 1.2)
    n, gs, logs = mesh(3, W, PF, wrong={(0, 1): turned(true_X(W, 0, 1), 3.0, (0.0, 0.0, 0.0))}, merge_deg=0.0)
    check('lock turned 3 deg about its peer world\'s origin, peer 6 m out (31 cm there), yaw limit off: left out by the distance', left(gs[0]) == [gs[0].own[1].eid] and gs[0].mfit[3][0][1] > 0.15,
          (left(gs[0]), [x[1:] for x in gs[0].mfit[3]]))

    # ---- the yaw limit: a lock turned by 3 deg about its peer's position (the distance limit cannot see it)
    n, gs, logs = mesh(3, W, P, wrong={(0, 1): turned(true_X(W, 0, 1), 3.0, P[1])}); o = gs[0].out
    check('lock 3 deg off in yaw, right at its peer: left out by the yaw limit', left(gs[0]) == [gs[0].own[1].eid] and gs[0].mfit[3][0][1] < 0.05 and gs[0].mfit[3][0][2] > 2.0, [(e.eid, r_, y_) for e, r_, y_ in gs[0].mfit[3]])
    check('... the yaw stays right', yerr(o[1]['X'], true_X(W, 0, 1)) < 1e-4)
    n, gs, logs = mesh(3, W, P, wrong={(0, 1): turned(true_X(W, 0, 1), 3.0, P[1])}, merge_deg=0.0)
    check('without the yaw limit (0 = off) the same lock stays in and turns the transform', len(gs[0].mfit[0]) == 6 and yerr(gs[0].out[1]['X'], true_X(W, 0, 1)) > 0.3)
    n, gs, logs = mesh(3, W, P, wrong={(0, 1): turned(true_X(W, 0, 1), 3.0, P[1])}, merge_m=0.0)
    check('with the distance limit off (0) and the yaw limit on: left out, no error', left(gs[0]) == [gs[0].own[1].eid] and gs[0].cnt['merge_fail'] == 0)

    # ---- two disagreeing locks and nothing else: the OLDER one is left out whichever it is; the transform is the fresher lock; NOT checked
    T = true_X(W, 0, 1)
    n, gs, logs = swarm(2); n[1].lock(0, G.x_inverse(shifted(T, dx=-0.20)), 0.0); run(gs, P, 0.2); n[0].lock(1, shifted(T, dx=+0.20), 5.0); run(gs, P, 5.0); o = gs[0].out[1]
    check('two locks 40 cm apart, mine the fresher: the other is left out, the transform is my lock', perr(o['X'], shifted(T, dx=+0.20), P[1]) < 1e-9 and o['left_out'] == 1 and [e.a for e, _, _ in gs[0].mfit[3]] == [1])
    check('... and it is not checked (it hangs on one lock, chosen between two)', not o['checked'] and not gs[1].out[0]['checked'])
    n, gs, logs = swarm(2); n[0].lock(1, shifted(T, dx=+0.20), 0.0); run(gs, P, 0.2); n[1].lock(0, G.x_inverse(shifted(T, dx=-0.20)), 5.0); run(gs, P, 5.0); o = gs[0].out[1]
    check('the same with mine the older: mine is left out, the transform is the other drone\'s lock', perr(o['X'], shifted(T, dx=-0.20), P[1]) < TOL and [e.a for e, _, _ in gs[0].mfit[3]] == [0] and o['kind'] == 'adopted' and not o['checked'])

    # ---- the weights follow the locks after one is left out: drone 1 seen by my fresh lock (+3 cm), its old lock of me (-3 cm, 5 s) and its fresh
    # true lock of drone 2; drone 2 tied to me by two fresh true locks and holding a fresh lock of drone 1 80 cm off. The 80-cm one goes; the
    # answer is the least squares of the five left with THEIR weights (computed here independently)
    n, gs, logs = swarm(2); g = gs[0]
    n[0].lock(1, shifted(T0, dx=+0.03), 6.0); n[0].lock(2, T0, 6.0)
    put(g, 1, 0, 7, G.x_inverse(shifted(T0, dx=-0.03)), 0.0, 1.0); put(g, 1, 2, 8, T0, 0.0, 6.0); put(g, 2, 1, 3, shifted(T0, dx=+0.80), 0.0, 6.0); put(g, 2, 0, 4, T0, 0.0, 6.0)
    for x in (1, 2): g.heard[x]['t'] = 6.0
    g.step(6.0, Z[0], 0); w0 = 1 / 0.03; w1 = 1 / (0.03 + 0.01 * 5.0)            # sqrt of the weights: fresh, 5 s old
    A_ = np.array([[w0, 0], [w1, 0], [0, w0], [0, w0], [w0, -w0]]); b_ = np.array([0.03 * w0, -0.03 * w1, 0.0, 0.0, 0.0]); want = float(np.linalg.lstsq(A_, b_, rcond=None)[0][0])
    check('three opinions of drone 1, the 80-cm one left out: the five locks left give the answer with their own weights', left(g) == [(2, 3)] and abs(G.x_apply(g.out[1]['X'], Z[1])[0] - want) < 1e-6 and g.cnt['merge_fail'] == 0,
          (left(g), G.x_apply(g.out[1]['X'], Z[1])[0], want))

    # ---- only tie: never left out; a loop BEHIND an only tie checks nothing for me
    n, gs, logs = swarm(4); n[0].lock(1, true_X(W, 0, 1), 0.0)
    for a, b in ((1, 2), (2, 1), (2, 3), (3, 2), (3, 1), (1, 3)): n[a].lock(b, true_X(W, a, b), 0.0)
    run(gs, P, 0.2, rounds=4); o = gs[0].out
    check('one lock to drone 1, drones 1 2 3 tied to each other: all three reached, NONE checked from me (all behind the one lock)', set(o) == {1, 2, 3} and not any(v['checked'] for v in o.values()) and all(perr(o[y]['X'], true_X(W, 0, y), P[y]) < TOL for y in o),
          {k: v['checked'] for k, v in o.items()})
    check('... from drone 1: drones 2 and 3 checked, drone 0 not', gs[1].out[2]['checked'] and gs[1].out[3]['checked'] and not gs[1].out[0]['checked'])
    n, gs, logs = swarm(4); n[0].lock(1, true_X(W, 0, 1), 0.0); n[1].lock(0, true_X(W, 1, 0), 0.0); n[1].lock(3, shifted(true_X(W, 1, 3), dx=2.0), 0.0); run(gs, P, 0.2); o = gs[0].out
    check('only tie: kept whatever it says (2 m off); that drone chained and not checked, the pair with two locks checked', set(o) == {1, 3} and o[3]['left_out'] == 0 and not o[3]['checked'] and o[1]['checked'] and o[3]['kind'] == 'chained'
          and perr(o[3]['X'], G.x_compose(true_X(W, 0, 1), shifted(true_X(W, 1, 3), dx=2.0)), P[3]) < 1e-6 + TOL, {k: (v['kind'], v['checked'], v['left_out']) for k, v in o.items()})
    E = [G.Edge(0, 1, T0, 0, 0, 0.05, (0, 1), False, 0, 0), G.Edge(1, 2, T0, 0, 0, 0.05, (1, 1), False, 0, 0), G.Edge(2, 1, T0, 0, 0, 0.05, (2, 1), False, 0, 0)]
    check('_only_tie: the single lock of a pair is one, each of two locks of a pair is not', G.Graph._only_tie(E, 0) and not G.Graph._only_tie(E, 1) and not G.Graph._only_tie(E, 2))
    rb = random.Random(7); bad = 0; tot = 0
    for _ in range(500):   # the fit's one search for all only ties (_bridges, Tarjan) against one search per lock (_only_tie)
        nv = rb.randint(2, 9); Er = []
        for _ in range(rb.randint(1, 20)):
            a = rb.randrange(nv); b = rb.randrange(nv - 1); b = b + 1 if b >= a else b; Er.append(G.Edge(a, b, T0, 0, 0, 0.05, (a, len(Er)), False, 0, 0))
        br = G.Graph._bridges(Er); tot += len(Er); bad += sum((k in br) != G.Graph._only_tie(Er, k) for k in range(len(Er)))
    check('_bridges (one search for all locks) = _only_tie (one search per lock), 500 random groups of 2-9 drones with parallel locks', bad == 0 and tot > 2000, (bad, tot))

    # ---- a loop of three locks, 33 cm open: each lock stays within its 15 cm, all kept; not checked (11 cm from the fit); checked with wide confirmation limits
    for kw, want_ in (({}, False), ({'merge_conf_m': 0.15, 'merge_conf_deg': 1.0}, True)):
        n, gs, logs = swarm(3, **kw)
        n[0].lock(1, true_X(W, 0, 1), 0.0); n[1].lock(2, true_X(W, 1, 2), 0.0); n[2].lock(0, shifted(true_X(W, 2, 0), dx=0.33), 0.0); run(gs, P, 0.2)
        g = gs[0]; q = np.maximum(g.mfit[1] / 0.15, g.mfit[2] / 1.0)
        check(f"three locks in a loop 33 cm open: all kept; checked {want_} with confirmation limits {'as wide as the fit limits' if kw else 'at their default (3.5 cm / 0.5 deg)'}",
              len(g.mfit[0]) == 3 and 0.5 < float(q.min()) and float(q.max()) <= 1.0 and all(o['checked'] is want_ for o in g.out.values()), (len(g.mfit[0]), [round(float(v), 3) for v in q], [o['checked'] for o in g.out.values()]))

    # ---- which locks are used at all: not an expired one, not one its owner withdrew, not one of a drone whose VIO restarted; the newest of two
    n, gs, logs = mesh(3, W, P); g = gs[0]
    for k in (1, 2): g.heard[k]['t'] = 30.0
    n[0].refresh(1, true_X(W, 0, 1), 30.0); n[0].refresh(2, true_X(W, 0, 2), 30.0); g.mkey = None; g.step(30.0, P[0], 0)
    check('locks not refreshed for more than 10 s are not in the fit (only my two, refreshed, are)', len(g.mfit[0]) == 2 and all(e.a == 0 for e in g.mfit[0]), [e.eid for e in g.mfit[0]])
    n, gs, logs = mesh(3, W, P); g = gs[0]; e21 = gs[2].own[1].eid; n[2].withdraw(1); run(gs, P, 0.5)
    check('a lock its owner withdrew is gone from the fit at the next heartbeat and blacklisted', e21 not in [e.eid for e in g.mfit[0]] and len(g.mfit[0]) == 5 and e21 in g.black)
    n, gs, logs = mesh(3, W, P); g = gs[0]; n[1].withdraw(0); n[1].withdraw(2)          # drone 1's VIO restarts: node15 resets its locks, its epoch goes to 1
    hb, _, _ = gs[1].step(1.0, P[1], 1); g.on_heartbeat(hb if hb is not None else gs[1].heartbeat(1.0), 1.0); g.mkey = None; g.step(1.05, P[0], 0)
    check('after a VIO restart of drone 1 the other drones\' locks of it (made before) are not used: drone 1 not reached', 1 not in g.out and g.mfit is not None and all(1 not in (e.a, e.b) for e in g.mfit[0]),
          (sorted(g.out), None if g.mfit is None else [e.eid for e in g.mfit[0]]))
    n, gs, logs = swarm(2); g = gs[0]; n[0].lock(1, T0, 0.0)
    put(g, 1, 0, 5, G.x_inverse(shifted(T0, dx=-0.50)), 0.0, 1.0); put(g, 1, 0, 6, G.x_inverse(shifted(T0, dx=+0.02)), 0.5, 1.0); g.heard[1]['t'] = 1.0; g.step(1.0, Z[0], 0)
    s_own = 0.03 + 0.01 * 1.0; s_6 = 0.03; want = 0.02 * (1 / s_6 ** 2) / (1 / s_own ** 2 + 1 / s_6 ** 2)
    check('two live versions of one owner\'s lock of one drone: the newest is used, the older ignored (not even "left out")', sorted(e.eid for e in g.mfit[0]) == sorted([g.own[1].eid, (1, 6)]) and left(g) == []
          and abs(G.x_apply(g.out[1]['X'], Z[1])[0] - want) < 1e-6, ([e.eid for e in g.mfit[0]], left(g), G.x_apply(g.out[1]['X'], Z[1])[0], want))

    # ---- no loop test and no blacklist in merge mode: a triangle that does not close drops nothing
    n, gs, logs = swarm(3)
    n[0].lock(1, true_X(W, 0, 1), 0.0); n[1].lock(2, true_X(W, 1, 2), 0.0); n[2].lock(0, shifted(true_X(W, 2, 0), dx=0.60), 0.0); run(gs, P, 0.2, rounds=5)
    check('a triangle 60 cm open: no loop test, no lock dropped, none blacklisted', all(g.cnt['loop_fail'] == 0 and g.cnt['loop_ok'] == 0 and not g.black for g in gs) and all(x.drops == [] for x in n) and all(len(g.own) == 1 for g in gs))
    check('... one of its three locks is left out, nothing is checked', all(len(g.mfit[3]) == 1 and not any(o['checked'] for o in g.out.values()) for g in gs), [(len(g.mfit[3]), [o['checked'] for o in g.out.values()]) for g in gs])

    # ---- when the fit is redone: every 0.2 s, at once when a lock is made or gone; a refreshed value enters at the next 0.2 s
    n, gs, logs = swarm(2); n[0].lock(1, T0, 0.0); n[1].lock(0, T0, 0.0); run(gs, Z, 0.2); g = gs[0]
    g.step(1.00, Z[0], 0); c0_ = g.cnt['merge_fit']; g.step(1.05, Z[0], 0); g.step(1.15, Z[0], 0); c1 = g.cnt['merge_fit']; g.step(1.21, Z[0], 0); c2 = g.cnt['merge_fit']
    n[0].refresh(1, shifted(T0, dx=0.02), 1.22); g.step(1.25, Z[0], 0); c3 = g.cnt['merge_fit']; x3 = G.x_apply(g.out[1]['X'], Z[1])[0]; g.step(1.41, Z[0], 0); c4 = g.cnt['merge_fit']; x4 = G.x_apply(g.out[1]['X'], Z[1])[0]
    check('fit redone every 0.2 s, not in between; a refreshed lock does not force one, its value enters at the next', c1 == c0_ and c2 == c0_ + 1 and c3 == c2 and abs(x3) < 1e-9 and c4 == c3 + 1 and x4 > 0.005, (c0_, c1, c2, c3, c4, x3, x4))
    n[0].withdraw(1); g.step(1.45, Z[0], 0); c5 = g.cnt['merge_fit']; n[0].lock(1, T0, 1.47); g.step(1.50, Z[0], 0); c6 = g.cnt['merge_fit']
    check('a lock gone and a lock made each force a fit at once', c5 == c4 + 1 and c6 == c5 + 1, (c4, c5, c6))

    # ---- jobs as without merge: members of my graph are updated, the others searched
    nd = FakeNode(); g = G.Graph(4, nd, G.Cfg(merge=True), lambda kind, **k: None, session=1004)
    for o_ in (0, 1, 2, 3, 5, 6, 7, 8): g.heard[o_] = {'t': 0.0, 'epoch': 0, 'session': 1000 + o_, 'pos': P[o_ % 6], 'mac': bytes([o_] * 6), 'edges': {}, 'S': [], 'U': []}
    _, wants, _ = g.step(0.1, P[0], 0); a = (list(g.top), list(g.S), list(g.U))
    nd.lock(3, (0, 0, 0, 0), 0.2); nd.lock(5, (0, 0, 0, 0), 0.2); _, wants, _ = g.step(0.3, P[0], 0)
    check('jobs: top 4 by number, searches 3 and 5; once locked they are updated (1 Hz) and 2 and 6 searched (4 Hz)', a == ([3, 5, 2, 6], [3, 5], []) and g.U == [3, 5] and g.S == [2, 6] and wants[3] == 1 and wants[2] == 4, (a, g.S, g.U))

    # ---- bad numbers from the air or from my own VIO: the fit goes on and the healthy drones' transforms stay right
    for name, bad in (('NaN', (float('nan'), 0.0, 1.0)), ('infinite', (float('inf'), 0.0, 1.0)), ('1e9 m', (1e9, -3e8, 5.0)), ('1e18 m', (1e18, 0.0, 0.0))):
        n, gs, logs = mesh(4, W, P, wrong={(0, 1): shifted(true_X(W, 0, 1), dx=0.40)}); g = gs[0]
        g.heard[3]['pos'] = bad; g.mkey = None; g.step(1.0, P[0], 0); o = g.out
        check(f'drone 3 reports a {name} position: no failed fit, the wrong lock still left out, every transform right and checked',
              g.cnt['merge_fail'] == 0 and left(g) == [g.own[1].eid] and all(perr(o[y]['X'], true_X(W, 0, y), P[y]) < 1e-6 + TOL and o[y]['checked'] for y in (1, 2, 3)), (g.cnt['merge_fail'], left(g), [o[y]['checked'] for y in o]))
    n, gs, logs = mesh(4, W, P, wrong={(0, 1): shifted(true_X(W, 0, 1), dx=0.40)}); g = gs[0]; g.mkey = None; g.step(1.0, (float('nan'), 0.0, 1.0), 0)
    check('my own position NaN (my VIO): no failed fit, transforms right', g.cnt['merge_fail'] == 0 and all(perr(g.out[y]['X'], true_X(W, 0, y), P[y]) < 1e-6 + TOL for y in (1, 2, 3)))
    n, gs, logs = swarm(3); n[0].lock(1, true_X(W, 0, 1), 0.0); n[1].lock(2, (float('nan'), 0.0, 0.0, 0.0), 0.0); run(gs, P, 0.2)
    check('a lock with a non-finite transform (a corrupt heartbeat) is ignored: the drone behind it is not reached, the rest is', set(gs[0].out) == {1} and gs[0].cnt['merge_fail'] == 0)
    n, gs, logs = swarm(3); n[0].lock(1, true_X(W, 0, 1), 0.0); n[1].lock(2, (10.0, 1e7, 0.0, 0.0), 0.0); run(gs, P, 0.2)
    check('a lock with an absurd translation (1e7 m) is ignored as well', set(gs[0].out) == {1} and gs[0].cnt['merge_fail'] == 0)
    n, gs, logs = mesh(3, W, P); g = gs[0]; e = [x for x in g.heard[1]['edges'].values()][0]; e.ref = float('nan'); g.mkey = None; g.step(1.0, P[0], 0)
    check('a lock whose refresh time is not a number is not used', e.eid not in [x.eid for x in g.mfit[0]] and g.cnt['merge_fail'] == 0 and len(g.mfit[0]) == 5)

    # ---- a fit that fails or does not converge: the last good fit stands in (also for a lock it had left out), nothing checked, logged once a second
    n, gs, logs = mesh(3, W, P, wrong={(0, 1): shifted(true_X(W, 0, 1), dx=0.40)}); g = gs[0]; real = g._mfit; good = {y: o['X'] for y, o in g.out.items()}
    def boom(*a, **k): raise np.linalg.LinAlgError('test')
    g._mfit = boom
    for k in range(4): g.mkey = None; g.step(1.0 + 0.2 * k, P[0], 0)
    o = g.out
    check('failed fit: the transforms of the last good fit are kept (the wrong lock stays out of them), nothing checked', set(o) == {1, 2} and all(o[y]['X'] == good[y] and not o[y]['checked'] for y in o) and g.cnt['merge_fail'] == 4,
          (g.cnt['merge_fail'], [o[y]['checked'] for y in o]))
    check('... logged, but once a second, not at every fit; the left-out log is not touched', [k for k, _ in logs[0]].count('graph_merge_fail') == 1 and [k for k, _ in logs[0]].count('graph_merge') == 1)
    for k in range(3): g.mkey = None; g.step(4.0 + 0.2 * k, P[0], 0)   # the last good fit is now older than merge_keep (2 s)
    check('... after 2 s without a good fit: the chain along the freshest locks (transforms for every drone, finite, nothing checked)', set(g.out) == {1, 2} and not any(v['checked'] for v in g.out.values())
          and all(math.isfinite(v) for o_ in g.out.values() for v in o_['X']))
    def noconv(E, others, sg): X, r_, y_, _ = real(E, others, sg); return X, r_, y_, False
    g._mfit = noconv; g.mkey = None; c_ = g.cnt['merge_fail']; g.step(5.0, P[0], 0)
    check('a fit that does not converge counts as failed', g.cnt['merge_fail'] == c_ + 1 and not any(v['checked'] for v in g.out.values()))
    g._mfit = real; g.mkey = None; g.step(5.3, P[0], 0)
    check('... the next good fit takes over again', all(o_['checked'] for o_ in g.out.values()) and g.cnt['merge_fail'] == c_ + 1 and left(g) == [g.own[1].eid])

    # ---- mixed fleet: three drones with merge, three without, one wrong lock; nothing breaks on either side
    nodes = [FakeNode() for _ in range(6)]; gs = [G.Graph(k, nodes[k], G.Cfg(merge=(k < 3)), (lambda kind, **k_: None), session=1000 + k) for k in range(6)]
    for a in range(6):
        for b in range(6):
            if a != b: nodes[a].lock(b, shifted(true_X(W, a, b), dx=0.40) if (a, b) == (1, 4) else true_X(W, a, b), 0.0)
    ok_ = True
    for step in range(12):
        try: run(gs, P, 0.3 * (step + 1), rounds=2)
        except Exception: ok_ = False
    fin = all(math.isfinite(v) for g in gs for o_ in g.out.values() for v in o_['X']); good_m = all(perr(g.out[y]['X'], true_X(W, g.me, y), P[y]) < 1e-6 + TOL for g in gs[:3] for y in g.out)
    check('mixed fleet (3 with merge, 3 without, a 40-cm wrong lock): no exception, all transforms finite, the merge drones right', ok_ and fin and good_m and all(len(g.out) == 5 for g in gs), (ok_, fin, good_m))
    check('... a merge drone never tests a loop; a drone without merge still does', all(g.cnt['loop_fail'] == 0 and g.cnt['loop_ok'] == 0 for g in gs[:3]) and all(g.cnt['loop_fail'] + g.cnt['loop_ok'] > 0 for g in gs[3:]))

    # ---- six drones, noisy locks, one wrong lock made fresh again and again: every fit finite, the wrong lock out
    r = random.Random(7); n, gs, logs = swarm(6); t = 0.0; worst = 0.0; nbad = 0
    def noisy2(X): return (X[0] + r.gauss(0, 0.2), X[1] + r.gauss(0, 0.015), X[2] + r.gauss(0, 0.015), X[3] + r.gauss(0, 0.008))
    for a in range(6):
        for b in range(6):
            if a != b and (a + b) % 2: n[a].lock(b, noisy2(true_X(W, a, b)), 0.0)
    for step in range(60):
        t = 0.2 * (step + 1)
        for a in range(6):
            for b in list(n[a].peers):
                if r.random() < 0.3: n[a].refresh(b, noisy2(true_X(W, a, b)), t)
        n[2].lock(5, shifted(noisy2(true_X(W, 2, 5)), dy=0.50), t) if step % 10 == 0 else n[2].refresh(5, shifted(noisy2(true_X(W, 2, 5)), dy=0.50), t)
        run(gs, P, t, rounds=2)
        for g in gs:
            for y, o in g.out.items():
                e_ = perr(o['X'], true_X(W, g.me, y), P[y]); worst = max(worst, e_); nbad += (not all(math.isfinite(v) for v in o['X']))
    check('six drones, noisy locks and a 50-cm wrong lock kept fresh: all transforms finite and within 6 cm of the truth', nbad == 0 and worst < 0.06, (nbad, worst))
    check('... no failed fit, the wrong lock left out on every drone at the end', all(g.cnt['merge_fail'] == 0 and left(g) == [gs[2].own[5].eid] for g in gs), [(g.cnt['merge_fail'], left(g)) for g in gs])
    check('... the status summary carries the merge block (and has none without merge)', gs[0].summary(t).get('merge', {}).get('locks') == len(gs[0].mfit[0]) and 'merge' not in G.Graph(0, FakeNode(), G.Cfg(), lambda kind, **k: None, session=1).summary(0.0))
    print(f'\n{len(FAILS)} failed' if FAILS else '\nall merge checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
