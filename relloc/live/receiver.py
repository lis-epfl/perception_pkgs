"""The receiver of one drone: relloc2's node15.Node (round 16, unchanged in core/) with both outputs carried for every peer.

  4-DoF  rule15.Maintenance (the deployed output: yaw about gravity + translation, 0.7 blend at 1 packet/s, withdraw at 20 cm / 2 deg)
  6-DoF  six.M6 (round 23 ship1_6y: full rotation, geodesic 0.7 blend, withdraw at 20 cm / 2 deg of yaw)
Both start at the same lock (the lock rule decides on the 4-DoF values, unchanged) and see the same maintenance solves. `six_primary`
picks the one whose withdraw test ends the lock (the peer is searched again); the other one is a shadow: a solve it would withdraw on is
skipped and counted (n_shadow_withdraw), and it restarts at the next lock. With six_primary=False the lock, maintenance and pair protocol
are node15.Node.feed itself; with True they are node15.Node.feed with M6 in place of Maintenance, and the pair protocol (the estimate
datagrams and the confirmation) gets the 4-DoF transform that maps the peer's current position where the 6-DoF one does (six.to4)."""
import heapq
import numpy as np
from . import paths, six
import node15, rule15


class LiveNode(node15.Node):
    def __init__(self, *a, six_primary=False, nearest_first=False, near_min_inl=8, **kw):
        super().__init__(*a, **kw); self.six_primary = bool(six_primary)
        # Nearest first (review24 GL "R1n", RELLOC_NEAREST_FIRST): while a peer is searched, each received keyframe is solved first against
        # the own keyframe nearest in time only; the other own keyframes within +-win only once that solve gave a pose with
        # >= near_min_inl inliers (they then go in as rank 1, which SolveQueue drops once the peer is locked). The nearest is decided
        # causally: when the next own keyframe (one own period after the last) will be nearer than every own keyframe already there,
        # the choice waits for own_ready, as node15 already does for a maintenance keyframe (Peer.pend). Locked peers: node15 unchanged.
        self.nearest_first = bool(nearest_first); self.near_min_inl = int(near_min_inl); self.r1 = {}   # (pid, peer kf) -> state
        self.n_r1 = {'near': 0, 'released': 0, 'held_dropped': 0, 'deferred': 0}

    def add_peer(self, pid, calib, maint=None, rig=None, codec=None):
        super().add_peer(pid, calib, maint=maint, rig=rig, codec=codec)
        p = self.peers[pid]; p.m6 = six.M6(rule=p.rule); p.n_shadow_withdraw = 0; p.n_lock = 0; p.n_withdraw = 0; p.p_peer = None
        for k in [k for k in self.r1 if k[0] == pid]: del self.r1[k]

    def solve_pair(self, pid, dec, i):
        st, s = super().solve_pair(pid, dec, i)
        if s is not None and s.get('ok', 0) > 0:   # (C1: an unposed solve carries only its pool input)
            h = dec['hdr']; x6 = st.get('x6')
            s['w6'] = six.w6_of_solve((h['roll'], h['pitch'], h['yaw'], h['x'], h['y'], h['z']), (s['v_yaw'], s['v_x'], s['v_y'], s['v_z']), x6)
            s['x6'] = None if x6 is None else [float(v) for v in x6]
        return st, s

    def finish_solve(self, pid, dec, i, st, t_i, pose_i, own_epoch):
        """the part of solve_pair after orin_dump.solve, for a solve run by the pipelined receiver (live/pipe.py): the same lines as
        node15.Node.solve_pair (vote, no-pose return, VIO-world estimate) and this class's 6-DoF additions. own_epoch: the own VIO epoch
        when the request was popped (solve_pair stamps the epoch current at its solve; a pipelined solve may finish after a reset, and
        feed must then drop it). Returns (st, s)."""
        h = dec['hdr']
        if self.vote is not None and st.get('ok', 0) > 0 and st.get('ninl', 0) >= self.peers[pid].rule['min_inl'] and np.isfinite(st.get('lsr', np.nan)) and st.get('nboth', 0) >= 20:
            self.vote.add(self.own_id, pid, t_i, st['lsr'])
        if st.get('ok', 0) <= 0 or st.get('x6') is None and st.get('v') is None:
            p = self.peers.get(pid)   # C1: while searching, an unposed solve still hands its matches to the pool
            return st, (node15.c1_unposed(st, pose_i, h, i, t_i, dec.get('tp'), own_epoch) if self.c1 and p is not None and not p.lock.locked else None)
        x6 = st['x6'] if st.get('x6') is not None else np.array([0.0, 0.0, np.arctan2(st['v'][1], st['v'][0]), *st['v'][2:5]])
        v = rule15.vio_world_estimate(pose_i, (h['roll'], h['pitch'], h['yaw'], h['x'], h['y'], h['z']), x6)
        s = {'ok': st['ok'], 'ninl': st['ninl'], 'ninl_raw': st['ninl_raw'], 'amb': st['amb'], 'sy': st['sy'], 'st': st['st'], 'i': i, 'j': h['kf'],
             'h_x': 0.0, 'v_yaw': v[0], 'v_x': v[1], 'v_y': v[2], 'v_z': v[3], 'p_peer': (h['x'], h['y'], h['z']), 'epoch': h['epoch'], 'own_epoch': own_epoch}
        if self.c1 or self.solo: node15.c1_fields(s, st, pose_i, h, t_i, dec.get('tp'))
        x6s = st.get('x6')
        s['w6'] = six.w6_of_solve((h['roll'], h['pitch'], h['yaw'], h['x'], h['y'], h['z']), (s['v_yaw'], s['v_x'], s['v_y'], s['v_z']), x6s)
        s['x6'] = None if x6s is None else [float(v_) for v_ in x6s]
        return st, s

    # ---- nearest first (R1n)
    def _next_nearer(self, t_last, tp, d_best):
        """True when the next own keyframe (expected one own period after t_last) will be nearer to tp than d_best and within +-win."""
        t_next = t_last + self._own_period()
        return abs(t_next - tp) < d_best and t_next - tp <= self.win

    def _r1_prune(self, t_ref):
        for k in [k for k, r in self.r1.items() if t_ref - r['tp'] > 5.0]: del self.r1[k]

    def requests(self, pid, kf):
        p = self.peers.get(pid)
        if not self.nearest_first or p is None or p.lock.locked: return super().requests(pid, kf)
        dec, cand = super().requests(pid, kf)
        if dec is None or 'tp' not in dec or dec.get('skipped'): return dec, cand
        tp = dec['tp']; j = dec['hdr']['kf']; self._r1_prune(tp)
        r = {'dec': dec, 'tp': tp, 'near': None, 'held': list(cand), 'trig': None}; self.r1[(pid, j)] = r
        if not cand: return dec, []
        c0 = cand[0]
        if self._next_nearer(float(self.own_t[-1]), tp, abs(float(self.own_t[c0]) - tp)):
            self.n_r1['deferred'] += 1; return dec, []                       # own_ready decides the nearest
        r['near'] = c0; r['held'] = cand[1:]; self.n_r1['near'] += 1
        return dec, [c0]

    def own_ready(self, i, t_now=None):
        if not self.nearest_first: return super().own_ready(i, t_now)
        jobs = []; ti = float(self.own_t[i])
        for pid, p in self.peers.items():
            if p.lock.locked:   # node15's maintenance pairing (the deferred maintenance keyframe), as there
                if p.pend is not None:
                    tp = p.pend['tp']; d = np.abs(self.own_t - tp); k = int(np.argmin(d)); t_next = ti + self._own_period()
                    if abs(t_next - tp) < d[k] and t_next - tp <= self.win: continue
                    if d[k] <= self.win: jobs.append((pid, p.pend, k, 0))
                    p.pend = None
                continue
            for kf, b in list(p.buf.items()):
                d = abs(ti - b['tp']); r = self.r1.get((pid, b['dec']['hdr']['kf']))
                if d <= self.win and i not in b['solved']:
                    b['solved'].add(i); b['best'] = min(b['best'], d)
                    if r is None: jobs.append((pid, b['dec'], i, 1))
                    elif r['near'] is None:
                        pool = r['held'] + [i]; k = min(pool, key=lambda k_: (abs(float(self.own_t[k_]) - b['tp']), k_))
                        if self._next_nearer(ti, b['tp'], abs(float(self.own_t[k]) - b['tp'])): r['held'] = pool; self.n_r1['deferred'] += 1
                        else: r['near'] = k; r['held'] = [x for x in pool if x != k]; jobs.append((pid, b['dec'], k, 0)); self.n_r1['near'] += 1
                    elif r['trig']: jobs.append((pid, b['dec'], i, 1)); self.n_r1['released'] += 1
                    elif r['trig'] is None: r['held'].append(i)
                    else: self.n_r1['held_dropped'] += 1
                if ti > b['tp'] + self.win:
                    if r is not None and r['near'] is None and r['held']:   # no later own keyframe can come within +-win: the nearest held one
                        k = min(r['held'], key=lambda k_: (abs(float(self.own_t[k_]) - b['tp']), k_)); r['near'] = k; r['held'] = [x for x in r['held'] if x != k]
                        jobs.append((pid, b['dec'], k, 0)); self.n_r1['near'] += 1
                    del p.buf[kf]
        return jobs

    def r1_done(self, pid, dec, i, st, own_epoch=None):
        """a solve finished: when it was the nearest solve of its received keyframe, release (pose with >= near_min_inl inliers) or drop
        the held own keyframes. own_epoch: the own VIO epoch the solve was made in (a pipelined solve can finish after an own reset:
        nothing is released then). Returns [(pid, decoded keyframe, own index, 1)] to push (SolveQueue.push_jobs)."""
        if not self.nearest_first or dec is None or dec.get('hdr') is None: return []
        r = self.r1.get((pid, dec['hdr']['kf']))
        if r is None or r['near'] != i or r['trig'] is not None: return []
        p = self.peers.get(pid)
        r['trig'] = bool(st is not None and st.get('v') is not None and int(st.get('ninl', 0) or 0) >= self.near_min_inl)
        if p is None or p.lock.locked or (own_epoch is not None and own_epoch != self.own_epoch): r['trig'] = False
        out = [(pid, r['dec'], k, 1) for k in r['held']] if r['trig'] else []
        if r['trig']: self.n_r1['released'] += len(out)
        else: self.n_r1['held_dropped'] += len(r['held'])
        r['held'] = []
        return out

    def set_own_epoch(self, t, epoch):
        """the own VIO epoch is the one in the own packet headers (live.vio.VioBuffer): node15's own_epoch_reset with that value instead of
        +1, so the estimate datagrams and the headers name the same epoch (a mismatch makes the peer drop every estimate message)."""
        epoch = int(epoch)
        if epoch == self.own_epoch: return False
        self.own_epoch = epoch
        for p in self.peers.values():
            p._reset(t, 'own_epoch_reset', self.own_epoch)
            if p.link is not None: p.link.set_own_epoch(self.own_epoch, t)
        return True

    def _stale(self, p, s):
        return ('epoch' in s and p.epoch is not None and s['epoch'] != p.epoch) or s.get('own_epoch', self.own_epoch) != self.own_epoch

    def feed(self, pid, s, t):
        p = self.peers[pid]
        if s is not None and s.get('p_peer') is not None: p.p_peer = np.asarray(s['p_peer'], float)
        if not self.six_primary:
            was = p.lock.locked
            out = super().feed(pid, s, t)
            if s is None or self._stale(p, s): return out
            if not was and p.lock.locked:
                p.m6.start(six.lock6(p.lock.members, p.lock.estimate), t); p.n_lock += 1
            elif was and p.lock.locked:
                e6 = p.m6.est.copy() if p.m6.est is not None else None
                p.m6.update(dict(s, t=t), t, s.get('p_peer'))
                if p.m6.withdrawn: p.m6.est = e6; p.m6.withdrawn = False; p.n_shadow_withdraw += 1
            elif was and not p.lock.locked:
                p.m6.reset(); p.n_withdraw += 1
            return out
        return self._feed6(pid, s, t)

    def _feed6(self, pid, s, t):
        """node15.Node.feed with M6 deciding (lines as there; marked: what differs)."""
        p = self.peers[pid]
        if s is None: return p.maint.est if p.lock.locked else None
        if self._stale(p, s):
            p.n_stale += 1; return p.maint.est if p.lock.locked else None
        s = dict(s); s['t'] = t
        if not p.lock.locked:
            est = p.lock.add(s)
            if est is not None:
                e6 = six.lock6(p.lock.members, est)                                     # differs: the 6-DoF lock estimate
                p.m6.start(e6, t); p.n_lock += 1
                p.maint.start(est, t); p.t_lock = t; p.last_maint = t; p.next_maint = t + self._mper(p, t); p.buf = {}; p.events.append((t, 'lock', est.tolist()))
                if p.link is not None: p.link.own_lock(t, six.to4(e6, s.get('p_peer')))  # differs: the protocol carries the 6-DoF state
            return est
        prev = None if p.m6.est is None else p.m6.est.copy()
        out6 = p.m6.update(s, t, s.get('p_peer'))                                       # differs: M6 decides
        e4 = None if p.maint.est is None else p.maint.est.copy()
        p.maint.update(s, t, s.get('p_peer'))                                           # the 4-DoF shadow
        if p.maint.withdrawn: p.maint.est = e4; p.maint.withdrawn = False; p.n_shadow_withdraw += 1
        if p.m6.withdrawn:
            p.lock.reset(); p.next_maint = None; p.last_maint = None; p.t_lock = None; p.events.append((t, 'withdraw', None)); p.maint.reset(); p.n_withdraw += 1
            if p.link is not None: p.link.own_withdraw(t)
        elif p.link is not None and out6 is not None and (prev is None or not np.array_equal(prev, out6)): p.link.own_update(t, six.to4(out6, s.get('p_peer')))
        return p.maint.est if p.lock.locked else None

    def state(self, pid):
        """what the node publishes for one peer: status, both estimates (None when not locked), confirmation, pair-protocol source."""
        p = self.peers[pid]; o = self.output(pid); locked = p.lock.locked
        e4 = None if not locked or p.maint.est is None else np.asarray(p.maint.est, float)
        e6 = None if not locked or p.m6.est is None else np.asarray(p.m6.est, float)
        if p.link is not None: status = p.link.status if o['source'] != 'adopted' else 'adopted'
        else: status = 'provisional' if locked else 'searching'
        if not locked and o['source'] is None: status = 'searching' if status in ('none', 'withdrawn') else status
        prim = (six.to4(e6, p.p_peer) if e6 is not None else None) if self.six_primary else e4
        conf4 = None if (o['confirmed'] is None or not locked) else np.asarray(o['confirmed'], float)
        return {'locked': bool(locked), 'status': status, 'confirmed': o['confirmed'] is not None, 'conf4': conf4, 'source': o['source'], 'e4': e4, 'e6': e6,
                'adopted': (np.asarray(o['provisional'], float) if o['source'] == 'adopted' else None), 'primary': '6dof' if self.six_primary else '4dof',
                'primary4': prim, 'degraded': bool((p.m6 if self.six_primary else p.maint).degraded) if locked else False, 'p_peer': p.p_peer,
                't_lock': p.t_lock, 'n_lock': p.n_lock, 'n_withdraw': p.n_withdraw, 'n_shadow_withdraw': p.n_shadow_withdraw}


class LiveQueue(node15.SolveQueue):
    """node15.SolveQueue with pop_r(): pop() line for line, also returning the request's rank (0 = the nearest own keyframe, 1 = another),
    which the pipelined receiver needs at completion (COND2 there) and the nearest-first rule needs to release held requests."""
    def pop_r(self):
        while self.q:
            t_av, rank, kf, i, _, pid, dec = heapq.heappop(self.q); p = self.node.peers[pid]
            if rank > 0 and p.lock.locked: continue
            if p.epoch is not None and dec['hdr']['epoch'] != p.epoch: continue
            return t_av, pid, dec, i, rank
        return None
