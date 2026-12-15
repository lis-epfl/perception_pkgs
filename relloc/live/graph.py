"""The shared-lock graph (RELLOC_GRAPH=1): the user's design of 17-18 Nov 2026 (relloc2 explain 8.11), with best-guess settings.

One Graph per drone, in the receiver thread. It knows what reached this drone: its own locks (node15, mirrored as edges), the other
drones' heartbeats (their edges), and, on an ad-hoc network, the signal of each drone heard.

  heartbeat   10 Hz on the control topic, and at once (>= 50 ms apart; no spacing with Cfg.event) when an own edge is made, refreshed or dropped: drone, VIO epoch,
              session, position in its own VIO world, its radio MAC, its live edges (peer, peer epoch, lock id, 4-DoF X, ages of
              making and last refresh, yaw sigma, checked, inliers), the lock ids it dropped in the last 2 s, its searches and
              updates. Version 3 since 4 Dec 2026 (checked byte 0 / 1 / 2, 2 = two-way disagreement; version 2 = inliers added, 2 Dec 2026):
              a drone on an older commit ignores it, and is ignored.
  edges       a lock is an edge, used at once by every drone that hears it (no waiting state, no reverse-lock confirmation); one lock
              serves both directions. An edge lives ttl (10 s) after its last refresh (a maintenance solve that agreed). An own edge
              that is not refreshed in time is dropped (node15.drop_lock: the pair searches again when its keyframes arrive).
  graph       the drones reached through live edges; edges whose drones changed VIO epoch since are not used.
  blacklist   (owner, lock id) of edges this drone no longer uses: the ones a failed loop here picked (another drone's edge cannot be
              dropped, only ignored here) and the ids an owner lists as dropped. A drone's entries are forgotten when its session
              changes (a restarted node numbers its locks from 1 again; until 4 Dec 2026 its new locks were ignored by the others).
  ranking     the drones heard in the last second; 'rssi': above the signal threshold, strongest first (signal smoothed over 1 s;
              drones without a signal reading after them), 'id': nearest drone number first (the infrastructure network gives no
              signal per drone). A drone of the current top 4 is replaced only by one stronger by more than the hysteresis.
  jobs        from the top 4: at most 2 searches (drones outside my graph), at most 2 updates (members of my graph among the 4);
              searches go below the 4th when fewer than 2 of the 4 are outside my graph; no timeout, no cooldown, no rotation.
              search = the drone's 4-Hz keyframes, update = its 1-Hz keyframes (transport.set_wants; the node's search and
              maintenance run on whatever arrives: an update of a member without an own lock is a 1-Hz search that may lock it).
  loops       checked after use: every triangle of live edges with an unchecked edge; residual at the three drones' positions
              <= loop tolerance and <= 2 deg: its edges are checked; else ONE edge is dropped (an own one with node15.drop_lock,
              another drone's blacklisted here): the one with the largest q = the lock's yaw sigma / sqrt(its inliers), a checked
              edge counting half (Cfg.drop 'q'; tested on 2 Dec 2026, relloc2 explain 8.12: recorded solves through the lock rule,
              the maintenance and this class). The yaw sigma is the median of the lock's solves, the inliers the largest count
              among them; an unknown yaw sigma counts as the reference 0.05; when an inlier count is unknown the three edges are
              compared on the yaw sigma alone. Cfg.drop 'sigma' = the rule up to 23dc835 (the largest path sigma, below).
  two-way     my lock of B and B's own lock of me (from B's heartbeat) are compared at every change of either: within 7 cm / 1 deg
              (the node passes RELLOC_CONFIRM_CM / _DEG, pair mode's confirmation limit; 20 cm / 2 deg until 4 Dec 2026) at B's position
              (the pair protocol's test, rule15.est_agree). Continuous since 4 Dec 2026, as pair mode's confirmation: re-checked at
              every change of either lock and at least every Cfg.pair_period (1 s, at B's latest position); each drone decides
              its OWN edge: agreement checks it, a disagreement makes it 'bad' (unchecked, and a passed triangle cannot check it)
              until they agree again; when B's lock of me goes, the two-way part of my edge's mark goes with it (a triangle's mark
              stays). The heartbeat's checked byte: 0 unchecked, 1 checked, 2 two-way disagreement; a receiver drops its own
              triangle mark on an edge whose owner revokes it (1 -> 0 or 2). Graph mode runs node15 without the pair protocol: no
              estimate messages, the heartbeats carry the locks.
  paths       the transform to every drone in the graph, composed along: 'sum_chk' least summed sigma with a checked edge's sigma
              counted half (default since 4 Dec 2026; relloc2 review24/graphlock/limits RESULT parts 8-9: never worse on the share
              > 20 cm off, better where wrong locks occur, neutral on our drones), 'sum' least summed sigma (the default before), 'hops'
              fewest edges, 'conf' the path whose worst edge is best. The status 'sigma' is the plain summed sigma in every mode but 'conf'.
  sigma       of an edge on a PATH: 3 cm x clip(lock's median yaw sigma / 0.05, 0.5, 3) + 0.25 cm per second since the last refresh
              (assumed model; no longer what a failed loop goes by).
  merge       (Cfg.merge, False here; the node sets it unless RELLOC_GRAPH_MERGE=0: its default since 15 Dec 2026; relloc2 explain
              8.47-8.54) the transforms come from ALL
              live locks at once instead of one path, and nothing else in the list above is used for them: no loop test (no lock is
              dropped or ignored because of a triangle), no checked mark in the transforms, no path. Every merge_period (0.2 s), and
              at once when a lock is made or gone (a refreshed lock's value enters at the next 0.2 s):
                locks    the drones tied to mine through live locks (a plain search); between them the newest lock of every owner
                         on every drone, both directions of a pair as two locks
                weight   a lock's position sigma = 3 cm + merge_age (1 cm/s) x the time since its last refresh, its yaw sigma
                         merge_yaw (0.3 deg) per 3 cm of that: a lock nobody refreshes fades, a fresh one counts fully at once
                fit      weighted least squares over the drones' worlds (yaw, translation; mine fixed): a lock a <- b asks that b's
                         current position maps to the same point through a and through b, and that the yaws add up. Started from
                         two linear solves (all yaws on the unit circle, then all translations), then Gauss-Newton until the step
                         is below 1e-7 (merge_iters, 10, at most). Where the locks give one route only, the transform is the chain
                         of those locks.
                limits   the lock farthest beyond its limit (distance from the fit at its peer's position / merge_m (15 cm), or yaw
                         from the fit / merge_deg (1 deg), the larger) is left out and the fit redone, one lock at a time (merge_rounds,
                         16, at most per fit). A lock left
                         out is not dropped: it is tried again at every fit. A lock that is the only tie of a drone is never left out.
                checked  (-> transform_confirmed) a drone is tied to mine by two routes that share no lock, made of locks within
                         merge_conf_m / merge_conf_deg of the fit (RELLOC_GRAPH_MERGE_CONFIRM_CM / _DEG; None = HALF the two-way
                         limits pair_m / pair_deg = RELLOC_CONFIRM_CM / _DEG: 3.5 cm, 0.5 deg; two locks of a pair that far from
                         their mean are 7 cm / 1 deg apart, the two-way check's limit). So a
                         transform is not confirmed when it hangs on one lock, on a choice between two (relloc2 explain 8.51:
                         with two disagreeing locks the fit follows the fresher one, which can be the wrong one), or on locks
                         that the fit keeps but that do not agree closely (a loop of three locks can spread 40 cm so that each
                         stays within 15 cm).
                safety   positions that are unknown, not finite or beyond merge_pmax count as the origin; locks with such values
                         are not used; a fit that fails or does not converge is replaced by the last good one (merge_keep s),
                         then by the chain along the freshest locks, with nothing checked (log graph_merge_fail).
              The two-way check still sets the heartbeat's mark (drones without merge read it); jobs, heartbeats, expiry, the
              maintenance and the withdrawal are unchanged. Replayed on six-drone encounters (relloc2 review24/graphlock/limits/acc;
              README "Merge mode").
Best-guess settings (the strategy study was paused, 30 Nov): path 'sum', loop 25 cm / 2 deg (correct drone triangles: p99 10.9 cm /
0.57 deg, graph study Table 3; margin for 10 s of unrefreshed drift; 20 cm / 2 deg since 4 Dec 2026, provisional: a passed triangle now
feeds transform_confirmed; correct triangles in the replays: our drones p99 11.6 cm, largest 18 cm), hysteresis 3 dB (heading alone moves the signal 3-6 dB), signal
threshold -80 dBm (bench links at 2-6 m: -62 to -73 dBm)."""
import math, heapq, struct, subprocess, threading, time, re, collections, os
import numpy as np
INF = float('inf')
MAGIC = b'RH'; VER = 3                     # 2: the edge record carries the inliers (35 B, was 33 B); 3: checked byte 0 / 1 / 2 (2 = two-way disagreement)
HDR = struct.Struct('<2sBBBBIdfff6sB')     # magic, version, drone, VIO epoch (mod 256), flags, session, time, position x y z, MAC, edges
EDG = struct.Struct('<BBHfffffffBH')       # peer, peer epoch, lock id, yaw deg, x, y, z, age made, age refresh, yaw sigma, checked (0/1/2), inliers


# ------------------------------------------------------------------ 4-DoF transforms X = (yaw_deg, x, y, z): p_A = Rz(yaw) p_B + t
def wrap(a): return (a + 180.0) % 360.0 - 180.0

def x_apply(X, p):
    c, s = math.cos(math.radians(X[0])), math.sin(math.radians(X[0]))
    return (c * p[0] - s * p[1] + X[1], s * p[0] + c * p[1] + X[2], p[2] + X[3])

def x_compose(X1, X2):                                       # first X2, then X1
    t = x_apply((X1[0], 0.0, 0.0, 0.0), X2[1:4])
    return (wrap(X1[0] + X2[0]), t[0] + X1[1], t[1] + X1[2], t[2] + X1[3])

def x_inverse(X):
    t = x_apply((-X[0], 0.0, 0.0, 0.0), X[1:4])
    return (wrap(-X[0]), -t[0], -t[1], -t[2])

def dist3(a, b): return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

def _lsq(A, B):
    """least squares A x = B for merge mode's fit, by the normal equations: 4-10x faster than np.linalg.lstsq at these sizes (tens of
    unknowns) and accurate here (a connected graph of locks, weights within a factor of ~5); np.linalg.lstsq if that fails."""
    try:
        x = np.linalg.solve(A.T @ A, A.T @ B)
        if np.isfinite(x).all(): return x
    except np.linalg.LinAlgError: pass
    return np.linalg.lstsq(A, B, rcond=None)[0]


class Cfg:
    def __init__(self, **kw):
        self.rank = 'id'; self.path = 'sum_chk'; self.path_chk_w = 0.5; self.loop_m = 0.20; self.loop_deg = 2.0; self.hyst_db = 3.0; self.thr_dbm = -80.0
        self.ttl = 10.0; self.top = 4; self.n_search = 2; self.n_update = 2; self.hb_hz = 10.0; self.hb_gap = 0.05; self.hb_live = 1.0
        self.sigma0 = 0.03; self.drift = 0.0025; self.sy_ref = 0.05; self.drop_list_s = 2.0; self.tau_sig = 1.0; self.radio_if = ''
        self.pair_m = 0.07; self.pair_deg = 1.0; self.pair_period = 1.0; self.event = False   # event: step at once on a lock / a heartbeat with changed edges
        self.drop = 'q'; self.chk_w = 0.5                             # the edge a failed loop drops: 'q' (see loops above) or 'sigma'
        # merge (see the top): limits in m / deg (None or 0 = that limit off), age rate in m/s, yaw sigma (deg) of a lock at sigma0
        self.merge = False; self.merge_m = 0.15; self.merge_deg = 1.0; self.merge_age = 0.01; self.merge_yaw = 0.3; self.merge_period = 0.2
        self.merge_conf_m = None; self.merge_conf_deg = None   # 'checked': a lock counts as a route within this of the fit (None = half the two-way limits pair_m / pair_deg)
        self.merge_pmax = 1.0e4; self.merge_iters = 10; self.merge_rounds = 16; self.merge_keep = 2.0   # sanity bound (m), Gauss-Newton steps, locks left out per fit at most, s a last good fit stands in for a failed one
        for k, v in kw.items():
            if not hasattr(self, k): raise AttributeError(k)
            setattr(self, k, v)


class Edge:
    __slots__ = ('a', 'b', 'X', 'made', 'ref', 'sy', 'eid', 'checked', 'ea', 'eb', 'ninl', 'chk2', 'chkL', 'bad', 'flag')
    def __init__(self, a, b, X, made, ref, sy, eid, checked, ea, eb, ninl=0):
        self.a, self.b, self.X, self.made, self.ref, self.sy, self.eid, self.checked, self.ea, self.eb = a, b, tuple(float(v) for v in X), made, ref, sy, eid, bool(checked), ea, eb
        self.ninl = int(ninl) if ninl and ninl == ninl else 0     # inliers of the lock (the largest count among its solves); 0 = unknown
        # marks: chk2 two-way agreement (own edge: my latest comparison; another drone's edge: its owner says checked), chkL a passed
        # triangle here, bad the two-way disagrees (own: mine; another's: its owner's byte 2); checked = (chk2 or chkL) and not bad
        self.chk2 = bool(checked); self.chkL = False; self.bad = False; self.flag = int(bool(checked))
    def remark(self): self.checked = (self.chk2 or self.chkL) and not self.bad; return self.checked
    def hb_flag(self): return 2 if self.bad else (1 if self.checked else 0)
    def X_from(self, frm, to):
        """frm's world into to's world along this edge (X maps b's world into a's)."""
        return self.X if (to == self.a and frm == self.b) else x_inverse(self.X)


# ------------------------------------------------------------------ heartbeat datagram
def encode_hb(me, epoch, session, t, pos, mac, edges, dropped, S, U, flags=0):
    b = [HDR.pack(MAGIC, VER, me, epoch & 0xFF, flags, session & 0xFFFFFFFF, t, *pos, mac, len(edges))]
    for ed in edges:                                              # (peer, peer epoch, lock id, X, made, ref, yaw sigma, checked[, inliers])
        peer, pep, lid, X, made, ref, sy, chk = ed[:8]; ninl = int(ed[8]) if len(ed) > 8 and ed[8] and ed[8] == ed[8] else 0
        b.append(EDG.pack(peer, pep & 0xFF, lid & 0xFFFF, *X, max(t - made, 0.0), max(t - ref, 0.0), sy if sy == sy else -1.0, min(max(int(chk), 0), 2), min(max(ninl, 0), 0xFFFF)))
    b.append(struct.pack('<B', len(dropped)) + b''.join(struct.pack('<H', lid & 0xFFFF) for lid in dropped))
    b.append(struct.pack('<B', len(S)) + bytes(S) + struct.pack('<B', len(U)) + bytes(U))
    return b''.join(b)

def is_hb(g): return len(g) >= HDR.size and g[:2] == MAGIC

def decode_hb(g):
    try:
        mg, ver, me, ep, fl, ses, t, px, py, pz, mac, n = HDR.unpack_from(g, 0)
        if mg != MAGIC or ver != VER: return None
        o = HDR.size; E = []
        for _ in range(n):
            peer, pep, lid, yw, x, y, z, am, ar, sy, chk, ninl = EDG.unpack_from(g, o); o += EDG.size
            E.append({'peer': peer, 'pep': pep, 'lid': lid, 'X': (yw, x, y, z), 'age_made': am, 'age_ref': ar, 'sy': sy if sy >= 0 else float('nan'), 'checked': chk == 1, 'flag': int(chk), 'ninl': ninl})
        nd = g[o]; o += 1; D = [struct.unpack_from('<H', g, o + 2 * i)[0] for i in range(nd)]; o += 2 * nd
        nS = g[o]; S = list(g[o + 1:o + 1 + nS]); o += 1 + nS; nU = g[o]; U = list(g[o + 1:o + 1 + nU])
        return {'drone': me, 'epoch': ep, 'flags': fl, 'session': ses, 't': t, 'pos': (px, py, pz), 'mac': mac, 'edges': E, 'dropped': D, 'S': S, 'U': U}
    except (struct.error, IndexError):
        return None


# ------------------------------------------------------------------ signal per drone on an ad-hoc network
class Rssi:
    """polls `iw dev <if> station dump` every 0.2 s (no root needed); signal per station MAC, smoothed over tau seconds."""
    def __init__(self, ifname, tau=1.0, period=0.2):
        self.ifname = ifname; self.tau = tau; self.period = period; self.sig = {}; self.n_err = 0; self.lock = threading.Lock(); self._run = True
        self.mac = b'\0' * 6
        try: self.mac = bytes(int(x, 16) for x in open(f'/sys/class/net/{ifname}/address').read().strip().split(':'))
        except Exception: pass
        self.th = threading.Thread(target=self._loop, name='relloc-rssi', daemon=True); self.th.start()

    @staticmethod
    def detect():
        """the ad-hoc (IBSS) interface, or ''."""
        try: out = subprocess.run(['iw', 'dev'], capture_output=True, text=True, timeout=2).stdout
        except Exception: return ''
        cur = ''
        for line in out.splitlines():
            w = line.split()
            if len(w) >= 2 and w[0] == 'Interface': cur = w[1]
            if len(w) >= 2 and w[0] == 'type' and w[1] == 'IBSS': return cur
        return ''

    def _loop(self):
        rx = re.compile(r'^\s*signal:\s*(-?\d+)')
        while self._run:
            t = time.monotonic()
            try:
                out = subprocess.run(['iw', 'dev', self.ifname, 'station', 'dump'], capture_output=True, text=True, timeout=2).stdout; mac = None
                for line in out.splitlines():
                    if line.startswith('Station '): mac = bytes(int(x, 16) for x in line.split()[1].split(':'))
                    else:
                        m = rx.match(line)
                        if m and mac is not None:
                            v = float(m.group(1))
                            with self.lock:
                                s = self.sig.get(mac)
                                if s is None: self.sig[mac] = [v, t]
                                else: a = 1.0 - math.exp(-max(t - s[1], 0.0) / self.tau); s[0] += a * (v - s[0]); s[1] = t
                            mac = None
            except Exception: self.n_err += 1
            time.sleep(self.period)

    def get(self, mac, max_age=2.0):
        with self.lock:
            s = self.sig.get(mac)
            return None if s is None or time.monotonic() - s[1] > max_age else s[0]

    def close(self): self._run = False


# ------------------------------------------------------------------ the graph
class Graph:
    def __init__(self, me, nd, cfg, log, session, rssi=None):
        self.me = me; self.nd = nd; self.c = cfg; self.log = log; self.session = session; self.rssi = rssi
        self.mac = rssi.mac if rssi is not None else b'\0' * 6
        self.heard = {}; self.top = []; self.S = []; self.U = []; self.own = {}; self.ownkey = {}; self.lid = 0
        self.black = {}; self.ses_of = {}; self.dropped = {}; self.pos = (0.0, 0.0, 0.0); self.epoch = 0; self.out = {}; self.wants = None
        self.t_hb = -INF; self.hb_now = False; self.cnt = collections.Counter(); self.last = {}; self.pmemo = {}; self.dirty = False
        self.mkey = None; self.mout = {}; self.mfit = None; self.mleft = ()   # merge: the last fit (its locks and slot, its outputs, its locks with their residuals, the locks it left out)
        self.mgood = None; self.mfail = (None, -INF)                        # merge: the last good fit (time, outputs); the last failure logged (text, time)

    # ---------------- own edges: a mirror of node15's locks
    def sync_own(self, t):
        nd = self.nd; c = self.c
        for pid, p in nd.peers.items():
            locked = p.lock.locked and p.maint.est is not None
            if locked:
                est = tuple(float(v) for v in np.asarray(p.maint.est)[:4]); key = p.t_lock
                if self.ownkey.get(pid) != key or pid not in self.own:
                    if pid in self.own: self.dropped[self.own[pid].eid[1]] = t
                    self.lid = (self.lid + 1) & 0xFFFF; sy = float(np.median([m.get('sy', np.nan) for m in p.lock.members])) if p.lock.members else float('nan')
                    ninl = max((int(v) for v in (m.get('ninl') for m in p.lock.members) if v is not None and v == v), default=0)
                    self.own[pid] = Edge(self.me, pid, est, float(p.t_lock), float(p.maint.t_gate), sy, (self.me, self.lid), False, self.epoch, p.epoch, ninl)
                    self.ownkey[pid] = key; self.hb_now = True; self.cnt['own_lock'] += 1
                    self.log('graph_edge', what='own', peer=pid, lid=self.lid, X=list(est), sy=sy, ninl=ninl)
                else:
                    e = self.own[pid]
                    if float(p.maint.t_gate) > e.ref + 1e-9: self.cnt['own_refresh'] += 1
                    e.X = est; e.ref = float(p.maint.t_gate); e.eb = p.epoch
                if t - self.own[pid].ref > c.ttl:          # not refreshed in time: dropped (searched again when its keyframes arrive)
                    self._drop_own(pid, t, 'expired')
            elif pid in self.own:
                e = self.own.pop(pid); self.dropped[e.eid[1]] = t; self.hb_now = True; self.cnt['own_withdrawn'] += 1
                self.log('graph_drop', peer=pid, lid=e.eid[1], why='withdrawn')

    def _drop_own(self, pid, t, why):
        e = self.own.pop(pid, None)
        if e is not None: self.dropped[e.eid[1]] = t; self.black[e.eid] = t
        self.nd.drop_lock(pid, t, why); self.hb_now = True; self.cnt['drop_' + why] += 1
        self.log('graph_drop', peer=pid, lid=None if e is None else e.eid[1], why=why)

    def check_pairs(self, t):
        """continuous two-way check of my own edges: my live lock of B against B's live lock of me (from B's heartbeat), at every change
        of either estimate and at least every Cfg.pair_period at B's latest position. Decides my edge only (B decides its own)."""
        c = self.c; L = self.live_edges(t)
        for pid, e in self.own.items():
            f = max((g for g in L.values() if g.a == pid and g.b == self.me), key=lambda g: g.made, default=None) if e.eid in L else None
            if f is None or pid not in self.heard:
                if e.chk2 or e.bad:   # B's lock of me is gone: the two-way part of the mark goes (a triangle's stays)
                    was = e.checked; e.chk2 = False; e.bad = False; e.remark(); self.pmemo.pop(pid, None); self.hb_now = self.hb_now or was != e.checked
                    self.log('graph_pair_gone', peer=pid, edge=list(e.eid), checked=e.checked)
                continue
            key = (e.eid, e.X, f.eid, f.X); m = self.pmemo.get(pid)
            if m is not None and m[0] == key and t - m[1] < c.pair_period: continue
            self.pmemo[pid] = (key, t); p = self.heard[pid]['pos']
            res = dist3(x_apply(e.X, p), x_apply(x_inverse(f.X), p)); ry = abs(wrap(e.X[0] + f.X[0]))
            ok = res <= c.pair_m and ry <= c.pair_deg; was = e.checked; wasbad = e.bad
            e.chk2 = ok; e.bad = not ok; e.remark()
            if ok and not was: self.cnt['checked_2way'] += 1
            if not ok: self.cnt['pair_disagree'] += 1
            if was and not e.checked: self.cnt['pair_revoked'] += 1
            if was != e.checked or wasbad != e.bad: self.hb_now = True
            if (m is None or m[0] != key) or was != e.checked or wasbad != e.bad:   # logged on a change only (the 1-s re-checks are silent)
                self.log('graph_pair', ok=ok, peer=pid, edges=[list(e.eid), list(f.eid)], res_m=round(res, 4), yaw_deg=round(ry, 3), checked=e.checked)

    # ---------------- heartbeats
    def on_heartbeat(self, g, t):
        h = decode_hb(g)
        if h is None: self.cnt['hb_bad'] += 1; return None
        x = h['drone']
        if x == self.me: return None
        self.cnt['hb_rx'] += 1; old = self.heard.get(x)
        if old is not None and (old['epoch'] != h['epoch'] or old['session'] != h['session']):
            self.log('graph_peer_epoch', peer=x, epoch=h['epoch'], session=h['session'])
        if self.ses_of.get(x, h['session']) != h['session']:   # restarted node: its lock ids start again at 1, forget its old ones
            for k in [k for k in self.black if k[0] == x]: del self.black[k]
            self.cnt['black_cleared'] += 1
        self.ses_of[x] = h['session']
        E = {}
        for e in h['edges']:
            eid = (x, e['lid'])
            if eid in self.black: continue
            fl = e.get('flag', int(e['checked'])); oe = old['edges'].get(eid) if (old is not None and old['session'] == h['session']) else None
            ed = Edge(x, e['peer'], e['X'], t - e['age_made'], t - e['age_ref'], e['sy'], eid, fl == 1, h['epoch'], e['pep'], e['ninl'])
            ed.flag = fl; ed.bad = fl == 2
            # my triangle mark on this edge carries over, unless its owner revokes it (checked -> unchecked or two-way disagreement)
            ed.chkL = oe is not None and oe.chkL and not (oe.flag == 1 and fl != 1) and fl != 2
            ed.remark(); E[eid] = ed
        for lid in h['dropped']: self.black.setdefault((x, lid), t)
        if old is None or old['epoch'] != h['epoch'] or old['session'] != h['session'] or {k: e.X for k, e in E.items()} != {k: e.X for k, e in old['edges'].items()}:
            self.dirty = True   # a lock made, refreshed or gone: the node steps at once (event mode)
        self.heard[x] = {'t': t, 'epoch': h['epoch'], 'session': h['session'], 'pos': h['pos'], 'mac': h['mac'], 'edges': E, 'S': h['S'], 'U': h['U']}
        return h

    def heartbeat(self, t):
        E = [(p, e.eb if e.eb is not None else 0, e.eid[1], e.X, e.made, e.ref, e.sy, e.hb_flag(), e.ninl) for p, e in self.own.items()]
        S = [x for x in self.S if 0 <= x <= 255]; U = [x for x in self.U if 0 <= x <= 255]
        self.cnt['hb_tx'] += 1
        return encode_hb(self.me, self.epoch, self.session, t, self.pos, self.mac, E, [lid for lid in self.dropped], S, U)

    # ---------------- the graph from this drone's view
    def _epoch_of(self, x):
        if x == self.me: return self.epoch & 0xFF
        h = self.heard.get(x); return None if h is None else h['epoch']

    def live_edges(self, t):
        L = {}; c = self.c
        cand = list(self.own.values())
        for x, h in self.heard.items():
            if t - h['t'] <= c.ttl: cand += list(h['edges'].values())
        for e in cand:
            if e.eid in self.black or t - e.ref > c.ttl: continue
            if e.ea is not None and self._epoch_of(e.a) not in (None, e.ea & 0xFF): continue
            if e.eb is not None and self._epoch_of(e.b) not in (None, e.eb & 0xFF): continue
            L[e.eid] = e
        return L

    def sigma(self, e, t):
        q = min(max(e.sy / self.c.sy_ref, 0.5), 3.0) if e.sy == e.sy else 1.0
        return self.c.sigma0 * q + self.c.drift * max(t - e.ref, 0.0)

    def drop_scores(self, tri, t):
        """by what a failed triangle loses an edge: the largest goes (a tie: the larger edge id). See 'loops' at the top."""
        c = self.c
        if c.drop == 'sigma': return [self.sigma(e, t) for e in tri]
        q = [e.sy if e.sy == e.sy else c.sy_ref for e in tri]
        if all(e.ninl > 0 for e in tri): q = [v / math.sqrt(e.ninl) for v, e in zip(q, tri)]
        return [v * (c.chk_w if e.checked else 1.0) for v, e in zip(q, tri)]

    def paths(self, t):
        """{drone: (X: its world into mine, [edges], cost)} for every drone reached, along the configured path."""
        A = {}
        for e in self.live_edges(t).values():
            A.setdefault(e.a, []).append((e.b, e)); A.setdefault(e.b, []).append((e.a, e))
        mode = self.c.path
        if mode == 'hops': key = lambda k, e: (k[0] + 1, k[1] + self.sigma(e, t))
        elif mode == 'conf': key = lambda k, e: (max(k[0], self.sigma(e, t)), k[1] + 1)
        elif mode == 'sum_chk': key = lambda k, e: (k[0] + self.sigma(e, t) * (self.c.path_chk_w if e.checked else 1.0), k[1] + 1)
        else: key = lambda k, e: (k[0] + self.sigma(e, t), k[1] + 1)
        z = (0, 0.0) if mode == 'hops' else (0.0, 0)
        best = {self.me: z}; prev = {self.me: None}; pq = [(z, self.me)]
        while pq:
            k, u = heapq.heappop(pq)
            if k != best.get(u): continue
            for v, e in A.get(u, ()):
                nk = key(k, e)
                if v not in best or nk < best[v]: best[v] = nk; prev[v] = (u, e); heapq.heappush(pq, (nk, v))
        out = {}
        for y in best:
            if y == self.me: continue
            path = []; v = y
            while prev[v] is not None: u, e = prev[v]; path.append((u, v, e)); v = u
            path.reverse(); X = (0.0, 0.0, 0.0, 0.0)
            for (u, v, e) in path: X = x_compose(X, e.X_from(v, u))
            out[y] = (X, [e for (_, _, e) in path], best[y][0] if mode in ('sum', 'conf') else float(sum(self.sigma(e, t) for (_, _, e) in path)))
        return out

    def check_loops(self, t):
        """triangles with an unchecked edge; one failure handled per call (the next call re-checks)."""
        c = self.c; A = {}
        for e in self.live_edges(t).values():
            A.setdefault(e.a, {})[e.b] = e; A.setdefault(e.b, {})[e.a] = e
        for a in sorted(A):
            for b in sorted(A[a]):
                if b <= a: continue
                for d in sorted(set(A[a]) & set(A[b])):
                    if d <= b: continue
                    tri = (A[a][b], A[b][d], A[d][a])
                    if all(e.checked or e.chkL for e in tri): continue   # checked, or passed here already (an edge 'bad' by two-way stays unchecked)
                    P = {x: (self.pos if x == self.me else (self.heard[x]['pos'] if x in self.heard else None)) for x in (a, b, d)}
                    if any(v is None for v in P.values()): continue
                    Xab = tri[0].X_from(b, a); Xbd = tri[1].X_from(d, b); Xda = tri[2].X_from(a, d)
                    M = x_compose(x_compose(Xab, Xbd), Xda)
                    pts = (P[a], x_apply(Xab, P[b]), x_apply(x_compose(Xab, Xbd), P[d]))
                    res = max(dist3(x_apply(M, q), q) for q in pts); ry = abs(wrap(M[0]))
                    ids = [list(e.eid) for e in tri]
                    if res <= c.loop_m and ry <= c.loop_deg:
                        was = [e.checked for e in tri]
                        for e in tri: e.chkL = True; e.remark()
                        if any(e.checked != w and e.a == self.me for e, w in zip(tri, was)): self.hb_now = True
                        self.cnt['loop_ok'] += 1; self.log('graph_loop', ok=True, edges=ids, res_m=round(res, 4), yaw_deg=round(ry, 3))
                    else:
                        q = self.drop_scores(tri, t); w = tri[max(range(3), key=lambda k: (q[k], tri[k].eid))]
                        self.cnt['loop_fail'] += 1
                        self.log('graph_loop', ok=False, edges=ids, res_m=round(res, 4), yaw_deg=round(ry, 3), dropped=list(w.eid), q=[float(f'{v:.4g}') for v in q], chk=[bool(e.checked) for e in tri])
                        if w.a == self.me: self._drop_own(w.b, t, 'loop')
                        else: self.black[w.eid] = t
                        return

    # ---------------- merge mode (Cfg.merge): the transforms from all live locks at once
    def _pos(self, x):
        """drone x's latest position in its own VIO world (mine; another drone's from its heartbeat), or None."""
        if x == self.me: return self.pos
        h = self.heard.get(x); return None if h is None else h['pos']

    def _mpos(self, x):
        """the position the fit takes for drone x: _pos, or None when it is unknown, not finite or absurd (a VIO that ran away): that
        drone's locks are then compared at the origin of its world, and nothing of it can spoil the other drones' transforms."""
        p = self._pos(x)
        try: return tuple(float(v) for v in p) if (p is not None and len(p) == 3 and all(math.isfinite(v) and abs(v) <= self.c.merge_pmax for v in p)) else None
        except (TypeError, ValueError): return None

    def _reach(self, E):
        """the drones tied to mine through the locks E, by a plain search without costs: {drone: (locks away, (the drone before, the lock))}."""
        adj = {}
        for e in E:
            adj.setdefault(e.a, []).append((e.b, e)); adj.setdefault(e.b, []).append((e.a, e))
        R = {self.me: (0, None)}; q = collections.deque([self.me])
        while q:
            u = q.popleft()
            for v, e in adj.get(u, ()):
                if v not in R: R[v] = (R[u][0] + 1, (u, e)); q.append(v)
        return R

    def _chain(self, R):
        """{drone: X} composed along the search tree R of _reach: the transforms where the locks give one route only."""
        X = {self.me: (0.0, 0.0, 0.0, 0.0)}
        for y in sorted(R, key=lambda k: (R[k][0], k)):
            if y != self.me: u, e = R[y][1]; X[y] = x_compose(X[u], e.X_from(y, u))
        del X[self.me]; return X

    @staticmethod
    def _only_tie(E, k):
        """is lock k the only tie between its two drones among the locks E (leaving it out would cut the drones in two groups)?"""
        a, b = E[k].a, E[k].b; adj = {}
        for j, e in enumerate(E):
            if j != k: adj.setdefault(e.a, []).append(e.b); adj.setdefault(e.b, []).append(e.a)
        seen = {a}; q = [a]
        while q:
            u = q.pop()
            for v in adj.get(u, ()):
                if v == b: return False
                if v not in seen: seen.add(v); q.append(v)
        return True

    @staticmethod
    def _bridges(E):
        """the indices of the locks among E that are an only tie (_only_tie), all at once: the bridges of the drones' graph (two locks of
        one pair are two ties), by one depth-first search per group of drones (Tarjan), in time linear in the locks."""
        adj = {}
        for k, e in enumerate(E):
            adj.setdefault(e.a, []).append((e.b, k)); adj.setdefault(e.b, []).append((e.a, k))
        disc = {}; low = {}; br = set(); n = 0
        for root in adj:
            if root in disc: continue
            disc[root] = low[root] = n; n += 1; st = [(root, -1, iter(adj[root]))]
            while st:
                u, ku, it = st[-1]
                for v, k in it:
                    if k == ku: continue                         # the lock that led here (another lock of the same pair is a second tie)
                    if v in disc: low[u] = min(low[u], disc[v])
                    else: disc[v] = low[v] = n; n += 1; st.append((v, k, iter(adj[v]))); break
                else:
                    st.pop()
                    if st:
                        p = st[-1][0]; low[p] = min(low[p], low[u])
                        if low[u] > disc[p]: br.add(ku)          # nothing below u reaches above p but through this lock
        return br

    def _two_routes(self, E):
        """the drones tied to mine by two routes that share no lock: the ones still reached when every lock that is an only tie is taken away."""
        br = self._bridges(E)
        return set(self._reach([e for k, e in enumerate(E) if k not in br])) - {self.me}

    def _mfit(self, E, others, sg):
        """the fit of merge mode on the locks E with the position sigmas sg (m): weighted least squares over the worlds of the drones in
        others (yaw deg, x, y, z each; mine fixed). Returns ({drone: X}, each lock's distance from the fit at its peer's position (m), each
        lock's yaw difference from the fit (deg), converged). Start without any path: (1) all yaws at once (z = cos + i sin of a drone's
        yaw makes "yaw_b = yaw_a + yaw of the lock" linear: z_b = z_a exp(i yaw), mine = 1); (2) with those yaws all translations at once
        (linear); then Gauss-Newton steps on both together until the step is below 1e-7 (deg, m): at least two, merge_iters at most.
        All locks at once as arrays (mine is drone index n, a column that is dropped); every solve by its normal equations (_lsq)."""
        c = self.c; me = self.me; n = len(others); m_ = len(E); ix = {y: k for k, y in enumerate(others)}; zero = (0.0, 0.0, 0.0)
        ia = np.array([n if e.a == me else ix[e.a] for e in E], dtype=np.intp); ib = np.array([n if e.b == me else ix[e.b] for e in E], dtype=np.intp)
        pd = {y: self._mpos(y) or zero for y in {e.b for e in E}}
        P = np.array([pd[e.b] for e in E], dtype=float).reshape(m_, 3); XE = np.array([e.X for e in E], dtype=float).reshape(m_, 4)
        sg = np.asarray(sg, dtype=float); sy = c.merge_yaw * sg / c.sigma0; ws = 1.0 / sg; wy = 1.0 / sy; rk = np.arange(m_)
        th = np.radians(XE[:, 0]); ce = np.cos(th); se = np.sin(th)
        pc = P[:, 0] + 1j * P[:, 1]; qc = (ce + 1j * se) * pc + (XE[:, 1] + 1j * XE[:, 2]); dz = (P[:, 2] + XE[:, 3]) - P[:, 2]   # the lock applied to b's position (x + i y; z)
        # (1) the yaws: per lock z_b - z_a exp(i yaw) = 0 (real and imaginary rows), weight 1 / yaw sigma; mine (z = 1) on the right side
        A = np.zeros((2 * m_, 2 * n + 2)); r2 = 2 * rk
        A[r2, 2 * ib] = wy; A[r2 + 1, 2 * ib + 1] = wy
        A[r2, 2 * ia] = -(wy * ce); A[r2, 2 * ia + 1] = wy * se; A[r2 + 1, 2 * ia] = -(wy * se); A[r2 + 1, 2 * ia + 1] = -(wy * ce)
        b = np.zeros(2 * m_); mb = ib == n; ma = ia == n; b[r2[mb]] = -wy[mb]; b[r2[ma]] = wy[ma] * ce[ma]; b[r2[ma] + 1] = wy[ma] * se[ma]
        A = A[:, :2 * n]
        if not (np.isfinite(A).all() and np.isfinite(b).all()): raise FloatingPointError('merge fit: input not finite')
        z = _lsq(A, b)
        S = np.zeros((n + 1, 4))                                   # the state: yaw deg, x, y, z per drone; row n = mine, stays zero
        S[:n, 0] = np.degrees(np.arctan2(z[1::2], z[0::2]))
        # (2) with those yaws the translations: Rz(yaw_a) q + t_a = Rz(yaw_b) p + t_b, weight 1 / sigma
        zr = np.exp(1j * np.radians(S[:, 0])); d = zr[ib] * pc - zr[ia] * qc
        At = np.zeros((m_, n + 1)); At[rk, ia] = ws; At[rk, ib] = -ws; At = At[:, :n]
        Bt = np.empty((m_, 3)); Bt[:, 0] = ws * d.real; Bt[:, 1] = ws * d.imag; Bt[:, 2] = ws * -dz
        if not np.isfinite(Bt).all(): raise FloatingPointError('merge fit: input not finite')
        S[:n, 1:4] = _lsq(At, Bt)
        # (3) Gauss-Newton on all 4 n unknowns. Residual rows per lock: 3 position (/ sigma), 1 yaw (/ yaw sigma). The Jacobian's constant
        # entries are set once; per step only d(position) / d(yaw) of both drones: i Rz(yaw) v (rows x and y; z does not depend on the yaw)
        J = np.zeros((4 * m_, 4 * n + 4)); r4 = 4 * rk; a4 = 4 * ia; b4 = 4 * ib; r = np.empty(4 * m_); RAD = math.radians(1.0)
        for j in range(3): J[r4 + j, a4 + 1 + j] = ws; J[r4 + j, b4 + 1 + j] = -ws
        J[r4 + 3, a4] = wy; J[r4 + 3, b4] = -wy
        ya = XE[:, 0] + 180.0; ka = (1j * RAD) * ws; kb = -ka; rr = r.reshape(m_, 4); conv = False
        for it in range(max(int(c.merge_iters), 2)):
            zr = np.exp(1j * np.radians(S[:, 0])); tc = S[:, 1] + 1j * S[:, 2]
            ra = zr[ia] * qc; rb = zr[ib] * pc; d = ((ra + tc[ia]) - (rb + tc[ib])) * ws
            rr[:, 0] = d.real; rr[:, 1] = d.imag; rr[:, 2] = (dz + S[ia, 3] - S[ib, 3]) * ws; rr[:, 3] = ((S[ia, 0] + ya - S[ib, 0]) % 360.0 - 180.0) * wy
            ja = ra * ka; jb = rb * kb
            J[r4, a4] = ja.real; J[r4 + 1, a4] = ja.imag; J[r4, b4] = jb.real; J[r4 + 1, b4] = jb.imag
            Jm = J[:, :4 * n]
            if not (np.isfinite(Jm).all() and np.isfinite(r).all()): raise FloatingPointError('merge fit: not finite')
            dx = _lsq(Jm, -r); S[:n] += dx.reshape(n, 4)
            if it >= 1 and float(np.max(np.abs(dx))) < 1e-7: conv = True; break
        if not np.all(np.isfinite(S)): raise FloatingPointError('merge fit: not finite')
        zr = np.exp(1j * np.radians(S[:, 0])); tc = S[:, 1] + 1j * S[:, 2]; d = (zr[ia] * qc + tc[ia]) - (zr[ib] * pc + tc[ib]); d2 = dz + S[ia, 3] - S[ib, 3]
        res = np.sqrt(d.real * d.real + d.imag * d.imag + d2 * d2); resy = np.abs((S[ia, 0] + ya - S[ib, 0]) % 360.0 - 180.0)
        return {y: (wrap(float(S[k, 0])), float(S[k, 1]), float(S[k, 2]), float(S[k, 3])) for k, y in enumerate(others)}, res, resy, conv

    def _merged(self, t):
        """Cfg.merge: {drone: output} for every drone tied to mine through live locks, from all those locks at once (see 'merge' at the
        top). Redone when a lock is made or gone and every merge_period (a refreshed lock's new value enters at the next of those);
        otherwise the last result."""
        c = self.c; lim = c.merge_pmax; isf = math.isfinite
        L = [e for e in self.live_edges(t).values() if e.a != e.b and isf(e.X[0]) and isf(e.X[1]) and isf(e.X[2]) and isf(e.X[3]) and abs(e.X[1]) <= lim and abs(e.X[2]) <= lim and abs(e.X[3]) <= lim
             and isf(e.ref) and isf(e.made)]
        R = self._reach(L); others = sorted(y for y in R if y != self.me)
        if not others:
            self.mkey = None; self.mout = {}; self.mfit = None; self.mleft = (); return self.mout
        sel = {}
        for e in L:   # the newest lock of every owner on every drone, among the drones reached
            if e.a in R and e.b in R and ((e.a, e.b) not in sel or e.made > sel[(e.a, e.b)].made): sel[(e.a, e.b)] = e
        E0 = list(sel.values()); key = (tuple(sorted(e.eid for e in E0)), int(t / c.merge_period))
        if key == self.mkey: return self.mout
        E = list(E0); sg = np.array([max(c.sigma0 + c.merge_age * max(t - e.ref, 0.0), 1e-3) for e in E]); left = []; ok = True; self.cnt['merge_fit'] += 1
        try:
            if len(E) <= len(others):   # one route to every drone: the chain of those locks
                X = self._chain(self._reach(E)); res = np.zeros(len(E)); resy = np.zeros(len(E))
            else:
                X, res, resy, conv = self._mfit(E, others, sg)
                while len(E) > len(others) and len(left) < c.merge_rounds:
                    q = np.zeros(len(E))
                    if c.merge_m: q = np.maximum(q, res / c.merge_m)
                    if c.merge_deg: q = np.maximum(q, resy / c.merge_deg)
                    if not (q > 1.0).any(): break
                    br = self._bridges(E)   # the worst lock that is not an only tie
                    k = next((int(j) for j in np.argsort(-q, kind='stable') if q[j] > 1.0 and int(j) not in br), None)
                    if k is None: break   # (an only tie has no residual in a converged fit; in one that has not converged it is skipped, never cut)
                    left.append((E[k], float(res[k]), float(resy[k]))); E = E[:k] + E[k + 1:]; sg = np.delete(sg, k)
                    X, res, resy, conv = self._mfit(E, others, sg)
                if not conv: raise FloatingPointError('merge fit: not converged')
        except Exception as ex:   # never seen in the replays, the live runs or the tests' regular cases (they require merge_fail = 0). In flight
            # a fit that fails must not take the transforms away, nor put a lock back in that the last fit had left out: the last good
            # fit stands in for merge_keep s (for the drones still reached), then the chain along the freshest locks; nothing is checked
            ok = False; self.cnt['merge_fail'] += 1; E = sorted(E0, key=lambda e: -e.ref); left = []; X = self._chain(self._reach(E)); res = np.zeros(len(E)); resy = np.zeros(len(E))
            if self.mgood is not None and 0.0 <= t - self.mgood[0] <= c.merge_keep: X.update({y: o['X'] for y, o in self.mgood[1].items() if y in X})
            msg = repr(ex)[:200]
            if msg != self.mfail[0] or t - self.mfail[1] >= 1.0: self.mfail = (msg, t); self.log('graph_merge_fail', err=msg, locks=len(E))
        cm = c.merge_conf_m if c.merge_conf_m is not None else 0.5 * c.pair_m; cd = c.merge_conf_deg if c.merge_conf_deg is not None else 0.5 * c.pair_deg
        two = self._two_routes([e for e, r_, y_ in zip(E, res.tolist(), resy.tolist()) if r_ <= cm and y_ <= cd]) if ok else set(); R2 = self._reach(E)
        rms = float(np.sqrt(np.mean(res ** 2))) if len(res) else 0.0
        own = {e.b for e in E if e.a == self.me}; adopted = {e.a for e in E if e.b == self.me}; mine = {}; out = {}
        for e in E:   # the locks between mine and each drone, in the order of E
            if e.a == self.me: mine.setdefault(e.b, []).append(list(e.eid))
            elif e.b == self.me: mine.setdefault(e.a, []).append(list(e.eid))
        for y in others:
            out[y] = {'X': X[y], 'hops': R2[y][0], 'kind': 'own' if y in own else ('adopted' if y in adopted else 'chained'), 'checked': y in two, 'sigma': rms,
                      'edges': mine.get(y, []), 'locks': len(E), 'left_out': len(left)}
        lo = tuple(sorted(e.eid for e, _, _ in left))
        if ok and lo != self.mleft:   # logged when the locks left out change, not at every fit (a failed fit says nothing about them)
            self.mleft = lo; self.cnt['merge_left_out'] += int(bool(lo))
            self.log('graph_merge', locks=len(E), left_out=[[e.eid[0], e.eid[1], e.b, round(r_, 4), round(y_, 3)] for e, r_, y_ in left], rms_m=round(rms, 4), two_routes=sorted(two))
        if ok: self.mgood = (t, out)
        self.mkey = key; self.mout = out; self.mfit = (E, res, resy, left); return out

    # ---------------- ranking and jobs
    def ranking(self, t):
        c = self.c; heard = [x for x, h in self.heard.items() if t - h['t'] <= c.hb_live]
        if c.rank == 'rssi' and self.rssi is not None:
            sig = {x: self.rssi.get(self.heard[x]['mac']) for x in heard}
            with_s = [x for x in heard if sig[x] is not None and (c.thr_dbm is None or sig[x] >= c.thr_dbm)]
            no_s = sorted([x for x in heard if sig[x] is None], key=lambda x: (abs(x - self.me), x))
            score = {x: sig[x] for x in with_s}; cand = sorted(with_s, key=lambda x: (-score[x], x)) + no_s
            for i, x in enumerate(no_s): score[x] = -1e3 - i
        else:
            cand = sorted(heard, key=lambda x: (abs(x - self.me), x)); score = {x: -float(i) for i, x in enumerate(cand)}
        keep = [x for x in self.top if x in cand]
        for x in cand:
            if len(keep) >= c.top: break
            if x not in keep: keep.append(x)
        while True:                                          # hysteresis: replace the weakest only for a clearly stronger one
            out = [x for x in cand if x not in keep]
            if not out or not keep: break
            o = out[0]; w = min(keep, key=lambda x: (score[x], -x))
            if score[o] > score[w] + (c.hyst_db if c.rank == 'rssi' else 0.0): keep[keep.index(w)] = o; self.cnt['rank_swap'] += 1
            else: break
        self.top = sorted(keep, key=lambda x: (-score[x], x))
        return self.top, cand, score

    def step(self, t, pos, epoch):
        """once per receiver pass: own edges, loops, jobs, outputs. Returns (heartbeat datagram or None, wants or None, outputs changed)."""
        c = self.c; self.pos = tuple(float(v) for v in pos); self.epoch = int(epoch); self.dirty = False
        for lid in [l for l, t0 in self.dropped.items() if t - t0 > c.drop_list_s]: del self.dropped[lid]
        self.sync_own(t); self.check_pairs(t)
        if not c.merge: self.check_loops(t)
        top, cand, score = self.ranking(t)
        if c.merge: M = self._merged(t); G = set(M) | {self.me}   # merge: all live locks at once; no loop test, no path (see the top)
        else: P = self.paths(t); G = set(P) | {self.me}
        S = [x for x in top if x not in G][:c.n_search]
        if len(S) < c.n_search: S += [x for x in cand if x not in G and x not in S][:c.n_search - len(S)]
        U = [x for x in top if x in G][:c.n_update]
        if S != self.S or U != self.U:
            self.log('graph_jobs', search=S, update=U, top=top, graph=sorted(G - {self.me})); self.cnt['jobs_change'] += 1
        self.S, self.U = S, U
        wants = {x: 0 for x in self.heard}
        for x in U: wants[x] = 1
        for x in S: wants[x] = 4
        w_out = None
        if wants != self.wants: self.wants = wants; w_out = wants
        changed = []
        if c.merge: out = M
        else:
            out = {}
            for y, (X, path, cost) in P.items():
                kind = 'own' if (len(path) == 1 and path[0].a == self.me) else ('adopted' if len(path) == 1 else 'chained')
                out[y] = {'X': X, 'hops': len(path), 'kind': kind, 'checked': all(e.checked for e in path), 'sigma': float(cost),
                          'edges': [list(e.eid) for e in path]}
        for y, o in out.items():
            key = (o['kind'], o['hops'], o['checked'], tuple(round(v, 3) for v in o['X']))
            if self.last.get(y) != key: self.last[y] = key; changed.append(y)
        for y in [y for y in self.last if y not in out]: del self.last[y]; changed.append(y)
        self.out = out
        hb = None
        if (t - self.t_hb >= 1.0 / c.hb_hz) or (self.hb_now and (c.event or t - self.t_hb >= c.hb_gap)):
            hb = self.heartbeat(t); self.t_hb = t; self.hb_now = False
        return hb, w_out, changed

    def summary(self, t):
        sig = {}
        if self.c.rank == 'rssi' and self.rssi is not None:
            for x, h in self.heard.items():
                v = self.rssi.get(h['mac'])
                if v is not None: sig[str(x)] = round(v, 1)
        return {'top': self.top, 'search': self.S, 'update': self.U, 'graph': sorted(self.out), 'edges_live': len(self.live_edges(t)),
                'own_edges': sorted(self.own), 'signal_dbm': sig or None,
                'peers': {str(y): {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k != 'X'} for y, o in self.out.items()},
                'counts': dict(self.cnt),
                **({'merge': None if self.mfit is None else {'locks': len(self.mfit[0]), 'left_out': [[e.eid[0], e.eid[1]] for e, _, _ in self.mfit[3]],
                                                              'worst_m': round(float(self.mfit[1].max()), 4) if len(self.mfit[1]) else 0.0}} if self.c.merge else {})}
