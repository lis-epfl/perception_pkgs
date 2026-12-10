"""C1: the lock rule chosen on 2026-12-09/10 (relloc2/review24/explain/relloc_explained.txt 7.38 D8 and D10), behind RELLOC_C1 (default 0:
the round-15 rule of rule15.py locks, as flown). Replay record: relloc2/review24/refit_check (the final rule = tag COMB1F at 5 Hz, FINAL4 at
4 Hz; C1 of onerule/BR/C1 without the single-solve refit, three conditions removed that never bind).

Two halves; whichever locks first wins (the single-solve rule is tried first on every solve, as in the replay, where it wins a tie):
  single solves (Single)  the one rule's family (onerule/B/final final_rule.R3Rule) with C1's numbers, on the plain solves:
      accept  a valid pose and a median matcher confidence of the final 6-DoF inliers (cf_med) >= 0.35
      SOLO    6-DoF translation sigma (st6) <= 2.5 mm + 1 mm x z
      PAIR    an earlier accepted solve on another own keyframe agrees within 2 deg / 14 cm; both st6 <= 8 mm and z >= 1
      SEP     as PAIR with st6 <= 15 mm and z >= 2, own keyframes >= 0.3 s apart and received keyframes >= 0.3 s apart
      z = (best - second) / sqrt(best + second) on the solve's RANSAC count table, second = the best hypothesis more than 8 deg / 0.3 m
      away (rule15.zmargin on 'amb_8_03'); at the same solve the order is PAIR, SEP, SOLO; estimate = inlier-weighted mean of the members.
  the pool (Pool)  onerule/BR/C1 c1pool.Pool (= BR/P1 fpool, round D2 poold) in its test mode, ported without numba:
      every request against the peer pushes its matches (each row placed with its own drone's VIO pose at its keyframe) and candidate
      transforms (its 6-DoF pose, its 12 best RANSAC hypotheses, 8 distinct modes) into a pool of the last 5 s; at every third request
      whose own solve has >= 8 inliers (and the first) the pool is re-scored with the depth-aware count (a row supports a transform when it
      lands inside its ellipse: the solver's test angle across, widened by a 5 % depth error along the direction a depth error moves it)
      and refitted; it locks when its margin zp8 >= 6 over the best rival more than 8 deg / 0.3 m away, its depth-aware sigma <= 10 mm,
      80 % of its support spans >= 8 deg (seen from each drone) and >= 0.35 m, and at most 70 % of its support is "repeated".
      Pose = the pooled 4-DoF transform.
  the bit (repeated_codes)  per 3-D keypoint of a packet: set when a 3-D keypoint >= 1 m away in this keyframe or the previous two (placed
      with the sender's VIO yaw and position) has a descriptor with cosine >= 0.78 (stored as round(255 cos) >= 199, as the replay's files).
      Sent in one datagram per keyframe (packet_codec Codec.encode_bits); a row uses the sender's bit where the row has the sender's 3-D
      point, else the own keypoint's; a sender bit that did not arrive counts as repeated (no pooled lock on unknown texture).
Removed against C1 as replayed (7.38 D8; the four together give the same lock counts at 5 Hz): the single-solve depth-aware refit, the
pool's confidence gate (and its "where repeated" switch), the pool's 30-match minimum, the single-solve 30-inlier floor.
Port checks (relloc2 review24/refit_check/port, 2026-12-10): Lock on the replay's served lists = the replay's first lock on all 16,684
starts of the 78 tables; Single, Pool, the bit, the solve's new outputs and pool_request each against the replay's records; test/test_c1.py.
The bit through the live sender (fixed 2026-12-10, unit_desc: the wire's one-byte step code): the sender's bits = C1's bit formula on what a
receiver decodes from its datagrams, 62,599 / 62,599 and 30,051 / 30,051 3-D keypoints (recorded s3 nxt3 and TUM-VI room 2 sequences).
The bit's distances only for pairs with cosine >= 0.778 (2026-12-10; relloc2/review24/refit_check/bitfree/bitfast, explain 7.38 D14):
the same bits as the dense form on 5.8 M 3-D keypoints of 18 sequences and on 160 keyframes on the Orin; 6.0 instead of 42 ms per drone keyframe,
and 5.8 since BitSender keeps its two previous keyframes on the GPU.
The pool's count runs as plain torch on the GPU (TorchScript recompiled it for 20-90 s per new tensor shape); on the GPU it then equals
the replay's CPU count exactly in every check.
Not part of C1: maintenance, the pair protocol and graph mode run as before (rule15.Maintenance with the rig's round-15 rule dict).
SoloLock (RELLOC_SOLO, the DEFAULT since 2026-12-10 when RELLOC_C1 is off; user decision, explain 7.38 D12 / D18): one solve locks when it
lies on the SOLO line (st6 <= 2.5 mm + 1 mm x z, C1's numbers, every rig): on our drones as the round-15 rule (4 Hz replays, same served
solves: 6,463 / 0 against 6,517 / 1 correct / wrong, median lock 0.37 s both, p90 0.74 against 0.61 s), Machine Hall 5.0 against 11.5 %
wrong, Vicon room 2 0.74 against 5.6 %; two numbers instead of the round-15 rule's per-rig tiers. RELLOC_SOLO=0 = the round-15 rule.
No ground truth anywhere. numpy + torch only."""
import numpy as np, torch
import rule15
import packet_codec as _PC

SINGLE = dict(C=0.35, s0=0.0025, g=0.001, sb=0.008, cb=1.0, sc=0.015, cc=2.0, yb=2.0, tb=0.14, yc=2.0, tc=0.14, t_own=0.3, t_snd=0.3)
SOLO = dict(s0=0.0025, g=0.001)                  # RELLOC_SOLO (default): SoloLock, the SOLO line alone
POOL = dict(W=5.0, every=3, min_own=8.0, kd=0.05, c=6.0, s=0.010, A=8.0, Rm=0.35, m=0.7)
BIT_DIST = 1.0; BIT_WIN = 2; BIT_U8 = 199          # round(255 * 0.78)
AMB_FAR = (8.0, 0.3)                              # the single-solve margin's rival radius (deg, m)
NTOP = 12; NMODE = 8                              # candidate transforms a request adds to the pool
FUSE = {'chain': 'vio', 'fuse': 'inl', 'fuse_t': 'mean'}
KEY_I = 10_000_000; KEY_C = 1_000_000            # keypoint keys of the pool's rows: keyframe * KEY_I + camera * KEY_C + index


def zmargin8(s):
    return rule15.zmargin(s, 'amb_8_03')


# ======================================================================================================== single solves
class Single:
    """the one rule's family (R3Rule) in streaming form. add() takes the solves in arrival order; a lock happens at the first solve at which
    a test holds (the earlier ones did not lock), which is final_rule.R3Rule.first_locks on the same list. Solve keys: ok, v_yaw, v_x,
    v_y, v_z (VIO-world estimate), ninl, ninl_raw, amb_8_03, st6, cf_med, i (own keyframe), tA (own keyframe time), tB (received keyframe
    time; only differences are used), t. A sliding window bounds the work (the last max_ev accepted solves, none older than max_age s;
    rule15.PeerLock's), far beyond the replay's 5-s horizon."""
    def __init__(self, p=None, max_ev=300, max_age=60.0):
        self.p = dict(SINGLE if p is None else p); self.max_ev = max_ev; self.max_age = max_age; self.ev = []
    def reset(self): self.ev = []
    def accept(self, s):
        try:
            return bool(s.get('ok', 0) > 0 and np.isfinite(s['v_yaw']) and np.isfinite(s.get('st6', np.nan)) and s.get('cf_med', np.nan) >= self.p['C'])
        except (KeyError, TypeError):
            return False
    def add(self, s):
        """s: an accepted solve. Returns None or (kind, members as solve dicts)."""
        self.ev.append(dict(s))
        if self.max_age is not None and 't' in s: self.ev = [e for e in self.ev if e.get('t', s['t']) >= s['t'] - self.max_age]
        if self.max_ev is not None and len(self.ev) > self.max_ev: self.ev = self.ev[-self.max_ev:]
        p = self.p; ev = self.ev; q = len(ev) - 1
        sig = np.array([e['st6'] for e in ev], float); z = np.array([zmargin8(e) for e in ev], float)
        with np.errstate(invalid='ignore'):
            mb = (sig <= p['sb']) & (z >= p['cb']); mc = (sig <= p['sc']) & (z >= p['cc'])
        if q > 0 and ((mb[q] and mb[:q].any()) or (mc[q] and mc[:q].any())):
            V = np.array([[e['v_yaw'], e['v_x'], e['v_y'], e['v_z']] for e in ev[:q]], float); vq = np.array([s['v_yaw'], s['v_x'], s['v_y'], s['v_z']], float)
            with np.errstate(invalid='ignore'):
                dy = np.abs((V[:, 0] - vq[0] + 180.0) % 360.0 - 180.0); dt = np.linalg.norm(V[:, 1:4] - vq[1:4], axis=1)
                other = np.array([e['i'] for e in ev[:q]]) != s['i']
                if mb[q]:
                    ok = (dy < p['yb']) & (dt < p['tb']) & other & mb[:q]
                    if ok.any(): return 'pair', [ev[k] for k in np.where(ok)[0]] + [ev[q]]
                if mc[q]:
                    tA = np.array([e['tA'] for e in ev[:q]], float); tB = np.array([e['tB'] for e in ev[:q]], float)
                    apart = (np.abs(tA - s['tA']) >= p['t_own']) & (np.abs(tB - s['tB']) >= p['t_snd'])
                    ok = (dy < p['yc']) & (dt < p['tc']) & other & apart & mc[:q]
                    if ok.any(): return 'sep', [ev[k] for k in np.where(ok)[0]] + [ev[q]]
        with np.errstate(invalid='ignore'):
            if sig[q] <= p['s0'] + p['g'] * z[q]: return 'solo', [ev[q]]
        return None


class SoloLock:
    """the SOLO rule (RELLOC_SOLO, the default lock rule while searching; explain 7.38 D12 / D18) with rule15.PeerLock's interface: add(s) ->
    None until locked, then the estimate (yaw deg, x, y, z); locked, estimate, members ([the locking solve]), kind ('solo'), reset().
    A solve locks when it has a valid pose and its 6-DoF translation sigma st6 <= s0 + g x z, z = rule15.zmargin(s, 'amb_8_03') (the margin
    over the best RANSAC mode more than 8 deg / 0.3 m away). Solve keys: ok, v_yaw, v_x, v_y, v_z, ninl, ninl_raw, amb_8_03, st6."""
    def __init__(self, p=None):
        self.p = dict(SOLO if p is None else p); self.reset()
    def reset(self):
        self.locked = False; self.estimate = None; self.members = []; self.kind = None
    def add(self, s):
        if self.locked: return self.estimate
        try:
            ok = s is not None and s.get('ok', 0) > 0 and np.isfinite(s['v_yaw']) and np.isfinite(s.get('st6', np.nan))
        except (KeyError, TypeError):
            ok = False
        if not ok: return None
        with np.errstate(invalid='ignore'):
            if not (s['st6'] <= self.p['s0'] + self.p['g'] * zmargin8(s)): return None
        self.members = [dict(s)]; self.kind = 'solo'; self.estimate = fuse(self.members); self.locked = True; return self.estimate


def fuse(members):
    """inlier-weighted estimate (yaw deg, x, y, z) of the lock members (rule15.fuse with fuse 'inl', translation mean)."""
    return rule15.fuse(members, list(range(len(members))), FUSE)


# ======================================================================================================== pool geometry (plib / poold / pdn)
def _Rz(y):
    c, s = np.cos(y), np.sin(y); return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
def vdist(H, v, pref):
    """|yaw difference| (deg) of world hypotheses H (n, 5) from v and the displacement (m) of the peer's position pref (plib.vdist)."""
    H = np.atleast_2d(H); dy = np.abs(np.degrees(np.arctan2(H[:, 1] * v[0] - H[:, 0] * v[1], H[:, 0] * v[0] + H[:, 1] * v[1])))
    px = H[:, 0] * pref[0] - H[:, 1] * pref[1] + H[:, 2] - (v[0] * pref[0] - v[1] * pref[1] + v[2]); py = H[:, 1] * pref[0] + H[:, 0] * pref[1] + H[:, 3] - (v[1] * pref[0] + v[0] * pref[1] + v[3])
    return dy, np.sqrt(px ** 2 + py ** 2 + (H[:, 4] - v[4]) ** 2)
def recentre(W, oA, oB):
    W2 = W.copy(); W2[:, 0:3] -= oB; W2[:, 12:15] -= oB; W2[:, 3:6] -= oA; W2[:, 9:12] -= oA; return W2
def v_recentre(v, oA, oB):
    c, s = v[0], v[1]; return np.array([c, s, v[2] + c * oB[0] - s * oB[1] - oA[0], v[3] + s * oB[0] + c * oB[1] - oA[1], v[4] + oB[2] - oA[2]])
def src_cols(W):
    """unit source ray and range of the sender's point (from the sender's camera centre) and of the own point (poold.src_cols)."""
    n = len(W); G = np.zeros((n, 8)); hb = ~np.isnan(W[:, 0]); ha = ~np.isnan(W[:, 9])
    if hb.any(): b = W[hb, 0:3] - W[hb, 12:15]; r = np.linalg.norm(b, axis=1); G[hb, 0:3] = b / np.maximum(r, 1e-9)[:, None]; G[hb, 3] = r
    if ha.any(): a = W[ha, 9:12] - W[ha, 3:6]; r = np.linalg.norm(a, axis=1); G[ha, 4:7] = a / np.maximum(r, 1e-9)[:, None]; G[ha, 7] = r
    return G
def extent_stats(Wq, v, oA, pB):
    """r80 (m) around the coordinate-wise median holding 80 % of the inlier points; a80A / a80B (deg) around the mean direction seen from
    the receiver / the sender holding 80 % of them (poold.extent_stats)."""
    c, s = v[0], v[1]; t = v[2:5]; hb = ~np.isnan(Wq[:, 0]); ha = ~np.isnan(Wq[:, 9]); XB = Wq[:, 0:3]; XA = Wq[:, 9:12]
    XBa = np.stack([c * XB[:, 0] - s * XB[:, 1] + t[0], s * XB[:, 0] + c * XB[:, 1] + t[1], XB[:, 2] + t[2]], 1); u = XA - t; XAb = np.stack([c * u[:, 0] + s * u[:, 1], -s * u[:, 0] + c * u[:, 1], u[:, 2]], 1)
    PA = np.where(ha[:, None], XA, XBa); PB = np.where(hb[:, None], XB, XAb); ok = np.isfinite(PA).all(1) & np.isfinite(PB).all(1); PA = PA[ok]; PB = PB[ok]; o = {}
    if len(PA) < 8: return o
    med = np.median(PA, 0); rr = np.sqrt(((PA - med) ** 2).sum(1)); o['r80'] = float(np.percentile(rr, 80))
    for nm, Pp, org in (('A', PA, oA), ('B', PB, pB)):
        w = Pp - org; rg = np.sqrt((w * w).sum(1)); uu = w / np.maximum(rg, 1e-9)[:, None]; m = uu.mean(0); m = m / max(float(np.linalg.norm(m)), 1e-9)
        o[f'a80{nm}'] = float(np.percentile(np.degrees(np.arccos(np.clip(uu @ m, -1.0, 1.0))), 80))
    return o

def _acc4d(W, x, sm, sd, c2):
    """pdn._acc4d vectorised over the rows: sum(w Jz^T Jz) (4, 4), sum(w Jz^T z) (4,), sum w |z|^2, sum w, rows used, rows with |z| <= 2,
    at x = (psi, tx, ty, tz); w = Cauchy weight 1 / (1 + |z|^2 / c2). Rows are used through the sender's point where they have one."""
    W = np.asarray(W, float); c, s = np.cos(x[0]), np.sin(x[0]); hb = ~np.isnan(W[:, 0]); ha = np.isnan(W[:, 0]) & ~np.isnan(W[:, 9])
    use = hb | ha; W = W[use]; hb = hb[use]; n = len(W)
    A = np.zeros((4, 4)); g = np.zeros(4)
    if n == 0: return A, g, 0.0, 0.0, 0, 0
    w = np.zeros((n, 3)); Aw = np.zeros((n, 3, 4)); D = np.zeros((n, 3)); b = np.zeros((n, 3)); rho = np.ones(n)
    B = hb; a_ = ~hb
    if B.any():
        X0, X1, X2 = W[B, 0], W[B, 1], W[B, 2]
        w[B, 0] = c * X0 - s * X1 + x[1] - W[B, 3]; w[B, 1] = s * X0 + c * X1 + x[2] - W[B, 4]; w[B, 2] = X2 + x[3] - W[B, 5]
        Aw[B, 0, 0] = -s * X0 - c * X1; Aw[B, 1, 0] = c * X0 - s * X1; Aw[B, 0, 1] = 1.0; Aw[B, 1, 2] = 1.0; Aw[B, 2, 3] = 1.0; D[B] = W[B, 6:9]
        bb = W[B, 0:3] - W[B, 12:15]; r = np.maximum(np.sqrt((bb * bb).sum(1)), 1e-9); rho[B] = r
        b[B, 0] = (c * bb[:, 0] - s * bb[:, 1]) / r; b[B, 1] = (s * bb[:, 0] + c * bb[:, 1]) / r; b[B, 2] = bb[:, 2] / r
    if a_.any():
        Y0 = W[a_, 9] - x[1]; Y1 = W[a_, 10] - x[2]; Y2 = W[a_, 11] - x[3]
        w[a_, 0] = c * Y0 + s * Y1 - W[a_, 12]; w[a_, 1] = -s * Y0 + c * Y1 - W[a_, 13]; w[a_, 2] = Y2 - W[a_, 14]
        Aw[a_, 0, 0] = -s * Y0 + c * Y1; Aw[a_, 1, 0] = -c * Y0 - s * Y1; Aw[a_, 0, 1] = -c; Aw[a_, 1, 1] = s; Aw[a_, 0, 2] = -s; Aw[a_, 1, 2] = -c; Aw[a_, 2, 3] = -1.0; D[a_] = W[a_, 15:18]
        aa = W[a_, 9:12] - W[a_, 3:6]; r = np.maximum(np.sqrt((aa * aa).sum(1)), 1e-9); rho[a_] = r
        b[a_, 0] = (c * aa[:, 0] + s * aa[:, 1]) / r; b[a_, 1] = (-s * aa[:, 0] + c * aa[:, 1]) / r; b[a_, 2] = aa[:, 2] / r
    nw = np.maximum(np.sqrt((w * w).sum(1)), 1e-9); u = w / nw[:, None]; ud = (u * D).sum(1); e = u - ud[:, None] * D
    ua = np.einsum('ni,niq->nq', u, Aw); G = (Aw - u[:, :, None] * ua[:, None, :]) / nw[:, None, None]; dg = np.einsum('ni,niq->nq', D, G); G = G - D[:, :, None] * dg[:, None, :]
    ub = (u * b).sum(1); gh = (b - u * ub[:, None]) / nw[:, None]; gd = (gh * D).sum(1); gh = gh - gd[:, None] * D; gn = np.sqrt((gh * gh).sum(1))
    om = np.zeros(n); big = gn > 1e-12
    gh[big] = gh[big] / gn[big, None]; sp = sd * gn * rho; om[big] = 1.0 - sm / np.sqrt(sm * sm + sp[big] ** 2)
    ep = (e * gh).sum(1); z = (e - om[:, None] * ep[:, None] * gh) / sm; m2 = (z * z).sum(1)
    jp = np.einsum('ni,niq->nq', gh, G); Jz = (G - om[:, None, None] * jp[:, None, :] * gh[:, :, None]) / sm
    wg = 1.0 / (1.0 + m2 / c2)
    g = np.einsum('n,niq,ni->q', wg, Jz, z); A = np.einsum('n,nia,niq->aq', wg, Jz, Jz)
    return A, g, float((wg * m2).sum()), float(wg.sum()), int(n), int(((m2 <= 4.0) & (ud > 0.0)).sum())
def refine4d(W, v, thr, kd, iters=3):
    """depth-aware Gauss-Newton on (psi, t) over the rows W (the gated inliers of v): returns v (5,) (pdn.refine4d)."""
    if len(W) < 3: return np.asarray(v, float)
    x = np.array([np.arctan2(v[1], v[0]), v[2], v[3], v[4]], float); sm = float(np.radians(thr) / 2.0); sd = float(kd) / 2.0
    for _ in range(iters):
        A, g, _, _, _, _ = _acc4d(W[:, :18], x, sm, sd, 4.0)
        A = A + 1e-9 * np.eye(4); dx = np.linalg.solve(A, -g); x = x + dx
        if np.abs(dx).max() < 1e-7: break
    return np.array([np.cos(x[0]), np.sin(x[0]), x[1], x[2], x[3]])
def cov4d(Wc, vc, thr, kd, f=1.0):
    """covariance of the depth-aware weights at the recentred pose vc on the recentred rows Wc (pdn.cov4d): st (m) and D (m)."""
    o = {}
    if len(Wc) < 4: return o
    x = np.array([np.arctan2(vc[1], vc[0]), vc[2], vc[3], vc[4]], float)
    A, g, chi, sw, nu, nin = _acc4d(Wc[:, :18], x, float(np.radians(thr) / 2.0), float(kd) / 2.0, 4.0)
    try: C = np.linalg.inv(f * A + 1e-12 * np.eye(4))
    except np.linalg.LinAlgError: return o
    t = np.asarray(vc[2:5], float); D = float(np.linalg.norm(t)); Ct = C[1:, 1:]
    o.update(st=float(np.sqrt(max(float(np.trace(Ct)), 0.0))), D=D); return o


# ======================================================================================================== the depth-aware count (torch)
# _gate / _pass run as plain (eager) torch, NOT TorchScript: the fuser compiled this ~150-operation kernel anew for each new tensor shape,
# 20-90 s per shape class on the workstation, which stalled the receiver loop for 33 s at the first pool update of a live run (refit_check/port
# e2e, 2026-12-10). Eager: no compile; about 2.2 ms per million candidate x row elements on the workstation GPU against 0.15 ms fused.
def _gate(wx: torch.Tensor, wy: torch.Tensor, wz: torch.Tensor, Dx: torch.Tensor, Dy: torch.Tensor, Dz: torch.Tensor, bx: torch.Tensor, by: torch.Tensor, bz: torch.Tensor, rho: torch.Tensor, s2: float, kd2: float):
    iw = torch.rsqrt(wx * wx + wy * wy + wz * wz + 1e-12); ux = wx * iw; uy = wy * iw; uz = wz * iw; ud = ux * Dx + uy * Dy + uz * Dz
    ex = ux - ud * Dx; ey = uy - ud * Dy; ez = uz - ud * Dz; ub = ux * bx + uy * by + uz * bz
    gx = (bx - ux * ub) * iw; gy = (by - uy * ub) * iw; gz = (bz - uz * ub) * iw; gd = gx * Dx + gy * Dy + gz * Dz; gx = gx - gd * Dx; gy = gy - gd * Dy; gz = gz - gd * Dz
    g2 = gx * gx + gy * gy + gz * gz; e2 = ex * ex + ey * ey + ez * ez; eg = ex * gx + ey * gy + ez * gz; a2 = eg * eg / (g2 + 1e-30)
    q = (e2 - a2) / s2 + a2 / (s2 + kd2 * g2 * rho * rho)
    return torch.where(ud > 0, q, torch.full_like(q, 1e9))

def _pass(Wt: torch.Tensor, H: torch.Tensor, s2: float, kd2: float):
    """rows Wt (n, 26) inside the depth-aware ellipse of the candidates H (K, 5), through the sender's or the own 3-D point: (K, n) bool
    (poold._kern; the replay's fda / c1da count a row when either direction passes)."""
    cc = H[:, 0:1]; ss = H[:, 1:2]; X0 = Wt[None, :, 0]; X1 = Wt[None, :, 1]
    qb = _gate(cc * X0 - ss * X1 + H[:, 2:3] - Wt[None, :, 3], ss * X0 + cc * X1 + H[:, 3:4] - Wt[None, :, 4], Wt[None, :, 2] + H[:, 4:5] - Wt[None, :, 5], Wt[None, :, 6], Wt[None, :, 7], Wt[None, :, 8],
               cc * Wt[None, :, 18] - ss * Wt[None, :, 19], ss * Wt[None, :, 18] + cc * Wt[None, :, 19], Wt[None, :, 20] + 0.0 * cc, Wt[None, :, 21], s2, kd2)
    Y0 = Wt[None, :, 9] - H[:, 2:3]; Y1 = Wt[None, :, 10] - H[:, 3:4]
    qa = _gate(cc * Y0 + ss * Y1 - Wt[None, :, 12], -ss * Y0 + cc * Y1 - Wt[None, :, 13], Wt[None, :, 11] - H[:, 4:5] - Wt[None, :, 14], Wt[None, :, 15], Wt[None, :, 16], Wt[None, :, 17],
               cc * Wt[None, :, 22] + ss * Wt[None, :, 23], -ss * Wt[None, :, 22] + cc * Wt[None, :, 23], Wt[None, :, 24] + 0.0 * cc, Wt[None, :, 25], s2, kd2)
    qb = torch.nan_to_num(qb, nan=1e9); qa = torch.nan_to_num(qa, nan=1e9)
    return (qb <= 1.0) | (qa <= 1.0)

ELEM_MAX = 4_000_000    # candidate x row elements per kernel call (the count is chunked over the candidates)


# ======================================================================================================== the pool
class Pool:
    """C1's depth-aware pool of one search (c1pool.Pool in test mode with the final rule's numbers). push() after every request with matches,
    update() on the schedule (Lock decides it); update() returns a dict with 'pass' = 1 when the pooled test holds and 'v' = the pooled
    world transform (cos, sin, tx, ty, tz) mapping the peer's VIO world into the own one."""
    def __init__(self, thr_deg, p=None, dev='cuda', LN=24, LF=24, wide=3.0, tol_lazy=0.15, far=(8.0, 0.3), gnmax=400, cmax=1200, kmax=2500, lriv=16):
        self.p = dict(POOL if p is None else p); self.dev = dev
        self.LN = LN; self.LF = LF; self.wide = wide; self.tol = tol_lazy; self.far = far; self.gnmax = gnmax; self.cmax = cmax; self.kmax = kmax; self.lriv = lriv
        self.set_thr(thr_deg); self.reset()
    def set_thr(self, thr_deg):
        self.thr = float(thr_deg); kd = float(self.p['kd'])
        self.s2 = float(np.sin(np.radians(self.thr)) ** 2); self.s2w = float(np.sin(np.radians(self.thr * self.wide)) ** 2); self.kd2 = kd * kd
    def reset(self):
        self.reqs = []; self.pend = []; self.H = np.zeros((0, 5)); self.kind = np.zeros(0, int); self.nref = np.zeros(0); self.own = np.zeros(0, np.int64)
        self.C = np.zeros((0, 0), np.int64); self.nid = 0; self.pref = None; self.oA = None; self._cat = None; self.nupd = 0; self.nstat = 0
    # ---------------------------------------------------------------- rows
    def push(self, tk, W19, cands, pref, oA, ko, ks, mk):
        """one request: W19 (n, 19) world rows (XB, cA, dA, XA, cB, dB, wq), cands (k, 5) world candidates, pref / oA = the peer's / own
        VIO position, ko / ks = own / sender keypoint keys, mk = repeated marks (uint8). Requests older than W s are dropped first."""
        nd = 0
        while nd < len(self.reqs) and self.reqs[nd]['tk'] < tk - self.p['W']: nd += 1
        if nd:
            nsc = len(self.reqs) - len(self.pend)
            if nd <= nsc: self.C = self.C[:, nd:]
            else: self.C = self.C[:, nsc:]; self.pend = self.pend[nd - nsc:]
            self.reqs = self.reqs[nd:]
        W19 = np.asarray(W19, float); n = len(W19)
        W26 = np.zeros((n, 26), np.float32); W26[:, :18] = W19[:, :18]; W26[:, 18:26] = src_cols(W19)
        self.reqs.append(dict(tk=float(tk), n=n, id=self.nid, W26=W26, Wc=W19[:, :19].copy(), ko=np.asarray(ko, np.int64), ks=np.asarray(ks, np.int64), mk=np.asarray(mk, np.uint8)))
        self.nid += 1; self.pref = np.asarray(pref, float); self.oA = np.asarray(oA, float); self._cat = None
        cands = np.asarray(cands, float).reshape(-1, 5); self.pend.append(cands[np.isfinite(cands).all(1)])
    def _rows(self):
        """the live rows concatenated (built once per update): GPU rows + segment index, CPU rows, keys, marks, request offsets."""
        if self._cat is None:
            R = self.reqs; off = np.concatenate([[0], np.cumsum([r['n'] for r in R])]).astype(np.int64)
            W26 = np.concatenate([r['W26'] for r in R]) if R else np.zeros((0, 26), np.float32)
            seg = np.repeat(np.arange(len(R)), [r['n'] for r in R]) if R else np.zeros(0, np.int64)
            self._cat = dict(off=off, Wt=torch.from_numpy(W26).to(self.dev), seg=torch.from_numpy(seg.astype(np.int64)).to(self.dev),
                             Wc=np.concatenate([r['Wc'] for r in R]) if R else np.zeros((0, 19)), ko=np.concatenate([r['ko'] for r in R]) if R else np.zeros(0, np.int64),
                             ks=np.concatenate([r['ks'] for r in R]) if R else np.zeros(0, np.int64), mk=np.concatenate([r['mk'] for r in R]) if R else np.zeros(0, np.uint8))
        return self._cat
    def _cnt(self, H, k0=0, mask=False, wide=False, andm=None):
        """counts (K, R - k0) of candidates H on the rows of requests k0.. [, mask (K, rows) on the device]; andm = count only rows of that
        (device) mask (over the rows of requests k0..)."""
        H = np.atleast_2d(np.asarray(H, float)); X = self._rows(); a = int(X['off'][k0]); R = len(self.reqs); nseg = max(R - k0, 1)
        Wt = X['Wt'][a:]; seg = X['seg'][a:] - k0; n = Wt.shape[0]; K = len(H)
        cnt = torch.zeros((K, nseg), dtype=torch.float32, device=self.dev); masks = []
        if K and n:
            Ht = torch.from_numpy(H.astype(np.float32)).to(self.dev); step = max(1, int(ELEM_MAX // max(n, 1))); s2 = self.s2w if wide else self.s2
            for k0_ in range(0, K, step):
                P = _pass(Wt, Ht[k0_:k0_ + step], s2, self.kd2)
                Pc = P & andm[None, :] if andm is not None else P
                cnt[k0_:k0_ + step].index_add_(1, seg, Pc.float())
                if mask: masks.append(P)
        c = cnt.round().to(torch.int64).cpu().numpy()
        if mask: return c, (torch.cat(masks) if masks else torch.zeros((K, n), dtype=torch.bool, device=self.dev))
        return c
    def _inl(self, H, wide=False):
        """per candidate: (gated row count, its rows (<= gnmax, even subsample) for the refit)."""
        c, m = self._cnt(H, 0, mask=True, wide=wide); X = self._rows(); m = m.cpu().numpy(); out = []
        for q in range(len(m)):
            idx = np.flatnonzero(m[q]); n = len(idx)
            if self.gnmax and n > self.gnmax: idx = idx[np.linspace(0, n - 1, self.gnmax).astype(np.int64)]
            out.append((n, X['Wc'][idx]))
        return out
    # ---------------------------------------------------------------- update (dpool.update with poold's internals)
    def update(self):
        npend = len(self.pend); R = len(self.reqs); self.nupd += 1
        if npend:
            if len(self.H): self.C = np.concatenate([self.C, self._cnt(self.H, R - npend).astype(np.int64)], 1)
            else: self.C = np.zeros((0, R), np.int64)
            cl = [(c, self.reqs[R - npend + q]['id']) for q, c in enumerate(self.pend) if len(c)]; self.pend = []
            if cl: self._append(np.concatenate([c for c, _ in cl]), 0, np.concatenate([np.full(len(c), o, np.int64) for c, o in cl]))
        st = dict(R=R, rows=int(sum(r['n'] for r in self.reqs)), ncand=len(self.H), N=0.0, stage=-1)
        if not len(self.H): return st
        N = self.C.sum(1); lead = int(np.lexsort((-self.kind, -N))[0]); dy, dt = vdist(self.H, self.H[lead], self.pref); modes = [lead]
        ff = np.where(((dy > self.far[0]) | (dt > self.far[1])) & (N > 0))[0]
        if len(ff): modes.append(int(ff[np.lexsort((-self.kind[ff], -N[ff]))[0]]))
        todo = []
        for k in modes:
            d1, d2 = vdist(self.H, self.H[k], self.pref); near = np.where((d1 <= 3.0) & (d2 <= 0.3) & (self.kind == 2))[0]
            if not len(near): todo.append((k, True)); continue
            kr = int(near[np.argmax(N[near])])
            if N[k] > N[kr]: todo.append((k, bool(N[kr] < 0.9 * N[k])))
            elif N[kr] - self.nref[kr] > max(4.0, self.tol * self.nref[kr]): todo.append((kr, False))
        if todo: self._refine(todo)
        self._prune()
        return self._post(st)
    def _append(self, H, kind, owner):
        c = self._cnt(H, 0).astype(np.int64); self.H = np.concatenate([self.H, H]); self.kind = np.concatenate([self.kind, np.full(len(H), kind)]); self.C = np.concatenate([self.C, c], 0)
        self.nref = np.concatenate([self.nref, c.sum(1).astype(float)]); self.own = np.concatenate([self.own, np.broadcast_to(np.asarray(owner, np.int64), (len(H),))])
    def _take(self, o):
        self.H = self.H[o]; self.kind = self.kind[o]; self.nref = self.nref[o]; self.C = self.C[o]; self.own = self.own[o]
    def _prune(self):
        K = len(self.H)
        if K <= self.LN + self.LF: return
        alive = (self.own >= self.reqs[0]['id']) | (self.kind == 2)
        if alive.all() and K <= self.kmax: return
        N = self.C.sum(1); lead = int(np.lexsort((-self.kind, -N))[0]); dy, dt = vdist(self.H, self.H[lead], self.pref); far = (dy > self.far[0]) | (dt > self.far[1])
        nr = np.where(~far)[0]; fr = np.where(far)[0]; nr = nr[np.lexsort((-self.kind[nr], -N[nr]))][:self.LN]; fr = fr[np.lexsort((-self.kind[fr], -N[fr]))][:self.LF]
        top = np.zeros(K, bool); top[nr] = True; top[fr] = True; keep = alive | top
        if keep.sum() > self.kmax:
            o = np.argsort(-N); k2 = np.zeros(K, bool); k2[o[:self.kmax]] = True; keep &= (k2 | top)
        self._take(np.where(keep)[0])
    def _refine(self, todo):
        ks = [k for k, _ in todo]; H1 = self.H[ks].copy(); two = [q for q, (_, w2) in enumerate(todo) if w2]
        if two:
            for (nq, Wq), q in zip(self._inl(H1[two], wide=True), two):
                if nq >= 8: H1[q] = refine4d(Wq, H1[q], self.thr, self.p['kd'])
        H2 = H1.copy()
        for q, (nq, Wq) in enumerate(self._inl(H1)):
            if nq >= 8: H2[q] = refine4d(Wq, H1[q], self.thr, self.p['kd'])
        c = self._cnt(H2, 0).astype(np.int64); Nn = c.sum(1); N = self.C.sum(1); new = []
        for q, k in enumerate(ks):
            if Nn[q] >= N[k] or self.kind[k] == 2: new.append(q)
            else: self.kind[k] = 2; self.nref[k] = N[k]
        if new:
            Hn = H2[new]; drop = np.zeros(len(self.H), bool)
            for q in range(len(Hn)):
                dy, dt = vdist(self.H, Hn[q], self.pref); drop |= (dy <= 3.0) & (dt <= 0.3) & (self.kind == 2)
            if drop.any(): self._take(np.where(~drop)[0])
            self.H = np.concatenate([self.H, Hn]); self.kind = np.concatenate([self.kind, np.full(len(Hn), 2)]); self.C = np.concatenate([self.C, c[new]], 0); self.nref = np.concatenate([self.nref, Nn[new].astype(float)])
            self.own = np.concatenate([self.own, np.full(len(Hn), -1, np.int64)])
    # ---------------------------------------------------------------- the pooled test, stage by stage (c1pool._post in test mode)
    def _post(self, st):
        p = self.p; N = self.C.sum(1); w = int(np.lexsort((-self.kind, -N))[0]); v = self.H[w]; Nw = float(N[w]); dy, dt = vdist(self.H, v, self.pref)
        f8 = np.where(((dy > 8.0) | (dt > 0.3)) & (N > 0))[0]; N8 = float(N[f8].max()) if len(f8) else np.nan
        zpub = float(np.sqrt(max(Nw - N8, 0.0))) if len(f8) else float(np.sqrt(max(Nw, 0.0)))
        st.update(N=Nw, v=v.copy(), N8=N8, zp_ub=zpub, stage=0)
        if zpub < p['c']: return st
        self.nstat += 1
        ml, ni, mk = self._leader(v); st.update(ninl=ni, mk=mk, stage=1)              # stage 1: the leader's rows, repeated share
        if not (ni > 0 and mk <= p['m']): return st
        ce = self._cert(w, v, N, ml); U = min(ce['lead'][2], ce['lead'][3]); st.update(margins_from(Nw, U, ce['riv'])); st['stage'] = 2   # stage 2: the margin
        if not st['zp8'] >= p['c']: return st
        X = self._rows(); idx = np.flatnonzero(ml.cpu().numpy())                       # stage 3: the extent of the support
        if self.cmax and ni > self.cmax: idx = idx[np.linspace(0, ni - 1, self.cmax).astype(np.int64)]
        Wq = X['Wc'][idx]; st['stage'] = 3
        if ni >= 8: st.update(extent_stats(Wq, v, self.oA, self.pref))
        if not (min(st.get('a80A', np.nan), st.get('a80B', np.nan)) >= p['A'] and st.get('r80', np.nan) >= p['Rm']): return st
        cv = cov4d(recentre(Wq, self.oA, self.pref), v_recentre(v, self.oA, self.pref), self.thr, p['kd'], f=ni / float(len(Wq))) if ni >= 8 else {}   # stage 4: sigma
        st['st_da'] = cv.get('st', np.nan); st['D'] = cv.get('D', np.nan); st['stage'] = 4
        if not st['st_da'] <= p['s']: return st
        st['pass'] = 1
        return st
    def _leader(self, v):
        """the leader's gated rows: device mask, count, repeated share."""
        c, m = self._cnt(v, 0, mask=True); ml = m[0]; idx = np.flatnonzero(ml.cpu().numpy()); ni = len(idx); X = self._rows()
        return ml, ni, (float(X['mk'][idx].mean()) if ni else np.nan)
    def _cert(self, w, v, N, ml):
        """the rival table (poold.cert lite): 16 thinned rivals + the best beyond 4/0.15, 8/0.3, 15/0.6, 15/1; rows each shares with the leader;
        the leader's distinct own / sender keypoints."""
        H = self.H; pr = self.pref; X = self._rows()
        dyw = np.degrees(np.arctan2(H[:, 1] * v[0] - H[:, 0] * v[1], H[:, 0] * v[0] + H[:, 1] * v[1]))
        dx = H[:, 0] * pr[0] - H[:, 1] * pr[1] + H[:, 2] - (v[0] * pr[0] - v[1] * pr[1] + v[2]); dyy = H[:, 1] * pr[0] + H[:, 0] * pr[1] + H[:, 3] - (v[1] * pr[0] + v[0] * pr[1] + v[3]); dz = H[:, 4] - v[4]
        dt = np.sqrt(dx * dx + dyy * dyy + dz * dz); ay = np.abs(dyw)
        outside = ~((ay <= 2.0) & (dt <= 0.08)) & (N > 0); outside[w] = False
        o = np.where(outside)[0]; o = o[np.argsort(-N[o], kind='stable')]; sel = _thin(o, dyw, dx, dyy, dz, self.lriv)
        spec = []
        for (ry, rt) in ((4.0, 0.15), (8.0, 0.3), (15.0, 0.6), (15.0, 1.0)):
            f = np.where(((ay > ry) | (dt > rt)) & (N > 0))[0]; spec.append(int(f[np.argmax(N[f])]) if len(f) else -1)
        idx = sel + [-1] * (self.lriv - len(sel)) + spec; have = [k for k in idx if k >= 0]; n11 = {}
        if have:
            hv = sorted(set(have)); cr = self._cnt(H[hv], 0, andm=ml).sum(1); n11 = {k: float(cr[a]) for a, k in enumerate(hv)}
        mlh = ml.cpu().numpy(); Uo = float(len(np.unique(X['ko'][mlh]))); Us = float(len(np.unique(X['ks'][mlh])))
        riv = np.full((len(idx), 9), np.nan)
        for r_, k in enumerate(idx):
            if k >= 0: riv[r_] = (dyw[k], dx[k], dyy[k], dz[k], N[k], np.nan, np.nan, np.nan, n11[k])
        return {'lead': np.array([N[w], np.nan, Uo, Us]), 'riv': riv}


def _thin(o, dyw, dx, dyy, dz, lriv):
    """up to lriv rivals in count order, each > 1.5 deg or > 4 cm from those already kept (c1pool._thin)."""
    sel = []
    for k in o[:400]:
        k = int(k)
        if all(not (abs(dyw[k] - dyw[q]) <= 1.5 and (dx[k] - dx[q]) ** 2 + (dyy[k] - dyy[q]) ** 2 + (dz[k] - dz[q]) ** 2 <= 0.04 ** 2) for q in sel):
            sel.append(k)
            if len(sel) >= lriv: break
    return sel
def margins_from(N, U, riv):
    """zu8, zp8 from the leader's count N, its distinct keypoints U and the rival table (dlib.margins: the paired margin over the rows a rival
    does not share with the leader, scaled by the leader's keypoint reuse)."""
    ok = np.isfinite(riv[:, 4]); dy = np.abs(riv[:, 0]); dt = np.sqrt((riv[:, 1:4] ** 2).sum(1)); Nc = riv[:, 4]; n11 = riv[:, 8]
    with np.errstate(invalid='ignore', divide='ignore'):
        zun = (N - Nc) / np.sqrt(np.maximum(N + Nc, 1.0)); n10 = N - n11; n01 = Nc - n11; zpd = (n10 - n01) / np.sqrt(np.maximum(n10 + n01, 1.0)) * np.sqrt(min(max(U / max(N, 1.0), 0.0), 1.0))
    def mg(z, ry, rt, base):
        m = ok & ((dy > ry) | (dt > rt)); return float(z[m].min()) if m.any() else float(np.sqrt(max(base, 0.0)))
    return dict(zu8=mg(zun, 8.0, 0.3, N), zp8=mg(zpd, 8.0, 0.3, U))


# ======================================================================================================== a request's pool input
def modes_idx(Hh, sc, nmax=NMODE):
    """the nmax best distinct RANSAC hypotheses (greedy by score, > 3 deg or 0.3 m apart; cdump.modes_idx): the same picks as cdump's loop
    (a candidate is taken when it is distinct from every mode taken before it), vectorised: take the best remaining candidate, drop every
    candidate within 3 deg / 0.3 m of it, repeat (the loop cost ~4 ms per solve on ~1,000 near-duplicate candidates; test_c1 'modes')."""
    o = np.argsort(-sc, kind='stable'); o = o[sc[o] > 0]; H = Hh[o]; alive = np.isfinite(H).all(1); out = []
    while len(out) < nmax:
        a = np.flatnonzero(alive)
        if not len(a): break
        q = a[0]; m = H[q]; out.append(int(o[q])); alive[q] = False; r = a[1:]
        if not len(r): break
        Hr = H[r]; dy = np.abs(np.degrees(np.arctan2(m[1] * Hr[:, 0] - m[0] * Hr[:, 1], m[0] * Hr[:, 0] + m[1] * Hr[:, 1]))); dt = np.linalg.norm(Hr[:, 2:5] - m[2:5], axis=1)
        alive[r[(dy <= 3.0) & (dt <= 0.3)]] = False
    return out
def solve_payload(corr, cf, ia, ib, A, B, Hh, sc):
    """what the pool needs from one solve (built by orin_dump.solve / live.pipe.solve_c, sent back with the result): the correspondence rows
    in the two rig frames, the matcher confidences, keypoint indices, repeated marks (the sender's bit where the row has the sender's 3-D
    point, else the own keypoint's; a missing sender bit counts as repeated) and the candidate hypotheses (12 best, 8 distinct modes)."""
    camA = np.asarray(corr.camA, int); camB = np.asarray(corr.camB, int); n = len(camA)
    hb = np.isfinite(corr.XB).all(1); ha = np.isfinite(corr.XA).all(1); mk = np.zeros(n, np.uint8)
    for c in np.unique(camB[hb]):
        m = hb & (camB == c); r = B.get(int(c), {}).get('rep')
        mk[m] = 1 if r is None else r[np.asarray(ib)[m]]
    for c in np.unique(camA[~hb & ha]):
        m = ~hb & ha & (camA == c); r = A.get(int(c), {}).get('rep')
        mk[m] = 0 if r is None else r[np.asarray(ia)[m]]
    hy = np.zeros((0, 5))
    if Hh is not None and len(Hh):
        o = np.argsort(-sc, kind='stable')[:NTOP]; mi = modes_idx(Hh, sc); hy = np.concatenate([Hh[o], Hh[mi]]) if mi else Hh[o]
    return {'cA': corr.cA, 'dA': corr.dA, 'XA': corr.XA, 'cB': corr.cB, 'dB': corr.dB, 'XB': corr.XB, 'camA': camA.astype(np.int8), 'camB': camB.astype(np.int8),
            'ia': np.asarray(ia, np.int32), 'ib': np.asarray(ib, np.int32), 'cf': np.asarray(cf, np.float32), 'mk': mk, 'hyps': np.asarray(hy, float)}
def rig_to_world_many(own, peer, V):
    """(n, 5) rig-frame hypotheses (cos, sin, t; X_A = R X_B + t between the gravity-aligned rig frames) -> world (vlib.rig_to_world_many)."""
    V = np.atleast_2d(np.asarray(V, float)); yA = own[2]; yB = peer[2]; psi = yA + np.arctan2(V[:, 1], V[:, 0]) - yB; RA = _Rz(yA); pB = np.asarray(peer[3:6], float)
    tA = V[:, 2:5] @ RA.T + np.asarray(own[3:6], float); c = np.cos(psi); s = np.sin(psi)
    t = tA - np.stack([c * pB[0] - s * pB[1], s * pB[0] + c * pB[1], np.full(len(V), pB[2])], 1)
    return np.concatenate([c[:, None], s[:, None], t], 1)
def pool_request(P, own, peer, i, j, s_v=None):
    """world rows, candidates and keys of one request. own / peer = the VIO poses (roll, pitch, yaw, x, y, z) at the two keyframes, i / j =
    own / peer keyframe ids, s_v = the solve's VIO-world estimate (yaw deg, x, y, z) of its 6-DoF pose (or None)."""
    RA = _Rz(own[2]); RB = _Rz(peer[2]); pA = np.asarray(own[3:6], float); pB = np.asarray(peer[3:6], float)
    W = np.concatenate([np.asarray(P['XB']) @ RB.T + pB, np.asarray(P['cA']) @ RA.T + pA, np.asarray(P['dA']) @ RA.T, np.asarray(P['XA']) @ RA.T + pA,
                        np.asarray(P['cB']) @ RB.T + pB, np.asarray(P['dB']) @ RB.T, np.ones((len(P['camA']), 1))], 1)   # column 19 = the replay's 3-D
    # quality weight (1, or 0.3 for code 0); neither the replay's pool nor this one reads it (both refits use columns 1-18): left at 1
    C = []
    if s_v is not None and np.isfinite(s_v).all():
        y = np.radians(s_v[0]); C.append(np.array([[np.cos(y), np.sin(y), s_v[1], s_v[2], s_v[3]]]))
    if len(P['hyps']): C.append(rig_to_world_many(own, peer, P['hyps']))
    ko = int(i) * KEY_I + P['camA'].astype(np.int64) * KEY_C + P['ia']; ks = int(j) * KEY_I + P['camB'].astype(np.int64) * KEY_C + P['ib']
    return W, (np.concatenate(C) if C else np.zeros((0, 5))), ko, ks


# ======================================================================================================== the lock of one peer
class Lock:
    """rule15.PeerLock's interface for C1: add(s) -> None until locked, then the estimate (yaw deg, x, y, z); locked, estimate, members,
    reset(). s may carry 'c1' (the pool input of its request: solve_payload, own / peer poses, keyframe ids, times, test threshold) even
    when the solve has no accepted pose: the pool takes every request's matches. kind = 'pair' | 'sep' | 'solo' | 'pool' once locked."""
    def __init__(self, dev='cuda', single=None, pool=None):
        self.single = Single(single); self.pool_p = dict(POOL if pool is None else pool); self.dev = dev; self.pool = None; self.reset()
    def reset(self):
        self.locked = False; self.estimate = None; self.members = []; self.kind = None; self.single.reset(); self.nq = 0; self.nh = 0; self.last = None
        if self.pool is not None: self.pool.reset()
    def add(self, s):
        if self.locked: return self.estimate
        if s is None: return None
        if s.get('ok', 0) > 0 and self.single.accept(s):
            r = self.single.add(s)
            if r is not None:
                self.kind, self.members = r; self.estimate = fuse(self.members); self.locked = True; return self.estimate
        # the update schedule counts every solved request (as the replay's served list), also one without matches: the pool is updated
        # at the first request and then at every third request with >= min_own inliers, when that request has matches to push
        self.nq += 1; has = s.get('ninl', 0) >= self.pool_p['min_own'] or self.nq == 1; self.nh += int(has)
        do = has and (self.nh - 1) % int(self.pool_p['every']) == 0
        q = s.get('c1')
        if q is None or q.get('P') is None or not len(q['P']['camA']): return None
        if self.pool is None: self.pool = Pool(q['thr'], self.pool_p, self.dev)
        elif abs(self.pool.thr - q['thr']) > 1e-12: self.pool.set_thr(q['thr'])
        P = q['P']; W, C, ko, ks = pool_request(P, q['own'], q['peer'], s['i'], s['j'], q.get('v'))
        self.pool.push(q['tk'], W, C, q['peer'][3:6], q['own'][3:6], ko, ks, P['mk'])
        if not do: return None
        st = self.pool.update(); self.last = st
        if st.get('pass'):
            v = st['v']; self.estimate = np.array([float(np.degrees(np.arctan2(v[1], v[0]))), float(v[2]), float(v[3]), float(v[4])])
            self.kind = 'pool'; self.members = []; self.locked = True; return self.estimate
        return None


# ======================================================================================================== the sender's repeated bit
def unit_desc(codec, q, step):
    """the descriptors a receiver decodes from a packet's codes (codec.decode_v3 with reconstruct: fp16), as unit fp32 vectors (what C1's
    bit files were built from). step = the sender's float step (its camera dicts hold 1/s in fp16) or the one-byte code of the wire: a v3
    packet carries the code (encode_v3: step_code) and the receiver turns it back with step_value, so a float step goes through both.
    2026-12-10 fix: the float step went into step_value as if it were the code, so every step came out ~0.015 (the code's floor), the
    descriptors collapsed onto the PCA mean (pairwise cosine ~0.88 instead of ~0.4) and the sender marked EVERY 3-D keypoint repeated."""
    s = np.asarray(step); code = s if s.dtype == np.uint8 else _PC.step_code(s)
    d = ((np.asarray(q, np.float32) * _PC.step_value(code)[:, None]) @ codec.B + codec.mu).astype(np.float16).astype(np.float32)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
def _on(a, dt, dev):
    """a numpy array or a tensor as a tensor of dtype dt on dev (BitSender keeps its window there; the tests pass numpy)."""
    return a.to(device=dev, dtype=dt) if torch.is_tensor(a) else torch.from_numpy(np.ascontiguousarray(a, np.float32 if dt == torch.float32 else np.float64)).to(dev)
def repeated_codes(G, X, prev, dev='cuda', dist=BIT_DIST, rows=512):
    """round(255 * max(cos, 0)) of the best cosine of each current 3-D keypoint (unit descriptors G (n, 64), world points X (n, 3)) to any
    3-D keypoint >= dist m away among the current keyframe's and those of prev (a list of (G, X) of the previous keyframes; numpy arrays or
    tensors, the window is the same tensor either way: current first, then prev in its order). Only pairs with
    cosine >= 0.778 are looked at (255 x 0.778 = 198.39 < 198.5): codes >= BIT_U8 are exactly the dense form's, lower codes come out 0
    (a 198 is kept only from cosine 0.778 up); the sender uses only >= BIT_U8. The same 512-row matmuls as the dense form before 2026-12-10
    (written into one buffer), fp64 distances only for those pairs (~21 per keypoint on our drones instead of the whole window): the same
    bits, 6.0 instead of 42 ms of Orin GPU per drone keyframe."""
    n = len(G)
    if n == 0: return np.zeros(0, np.uint8)
    Gt = torch.cat([_on(G, torch.float32, dev)] + [_on(g, torch.float32, dev) for g, _ in prev])
    Xt = torch.cat([_on(X, torch.float64, dev)] + [_on(x, torch.float64, dev) for _, x in prev])
    C = torch.empty((n, Gt.shape[0]), dtype=torch.float32, device=dev); d2 = float(dist) ** 2
    for a in range(0, n, rows): torch.matmul(Gt[a:min(n, a + rows)], Gt.T, out=C[a:min(n, a + rows)])
    ii, jj = torch.nonzero(C >= 0.778, as_tuple=True)             # no indexing by a mask below: each would wait for the GPU
    v = torch.where(((Xt[ii] - Xt[jj]) ** 2).sum(1) >= d2, C[ii, jj], -1.0)
    out = torch.full((n,), -1.0, dtype=torch.float32, device=dev).scatter_reduce_(0, ii, v, reduce='amax')
    return np.clip(np.round(255.0 * out.clamp_min(0.0).cpu().numpy()), 0, 255).astype(np.uint8)


class BitSender:
    """the sender's state for the bit: the previous BIT_WIN keyframes' 3-D keypoints (unit descriptors, world points), kept as tensors on
    the device (since 2026-12-10: only the new keyframe goes up, -0.2 ms per drone keyframe on the Orin); reset on a VIO epoch change.
    bits(codec, cams, Xw_list) -> per camera uint8 0/1 over its 3-D keypoints in packet order."""
    def __init__(self, dev='cuda', win=BIT_WIN): self.dev = dev; self.win = win; self.prev = []; self.epoch = None
    def bits(self, codec, cams, Xw, epoch=None):
        if epoch is not None and epoch != self.epoch: self.prev = []; self.epoch = epoch
        Gs = []; n3 = []
        for c, cm in enumerate(cams):
            m = np.isfinite(np.asarray(cm['depth'], float)); k = int(m.sum()); n3.append(k)
            Gs.append(unit_desc(codec, np.asarray(cm['q'])[:k], np.asarray(cm['step'])[:k]) if k else np.zeros((0, codec.B.shape[1]), np.float32))
        G = np.concatenate(Gs) if Gs else np.zeros((0, 64), np.float32); X = np.concatenate([np.asarray(x, float).reshape(-1, 3) for x in Xw]) if Xw else np.zeros((0, 3))
        assert len(G) == len(X), (len(G), len(X))
        Gt = _on(G, torch.float32, self.dev); Xt = _on(X, torch.float64, self.dev)
        u8 = repeated_codes(Gt, Xt, self.prev[-self.win:] if self.win else [], self.dev)
        self.prev = (self.prev + [(Gt, Xt)])[-self.win:] if self.win else []
        out = []; a = 0
        for k in n3: out.append((u8[a:a + k] >= BIT_U8).astype(np.uint8)); a += k
        return out


def rep_of(dec_cams, bits):
    """per camera the repeated flag of every decoded keypoint (aligned with the decoded order through 'idx'): 1/0 for 3-D keypoints with a
    bit, 0 for 2-D ones; None for a camera without bits (they did not arrive)."""
    out = []
    for c, cm in enumerate(dec_cams):
        b = bits[c] if bits is not None and c < len(bits) else None
        if b is None: out.append(None); continue
        idx = np.asarray(cm.get('idx', np.arange(len(cm['kpts']))), np.int64); r = np.zeros(len(idx), np.uint8); m = idx < len(b); r[m] = np.asarray(b, np.uint8)[idx[m]]
        r[~np.isfinite(np.asarray(cm['depth'], float))] = 0; out.append(r)
    return out


def warmup(dev='cuda'):
    """one small count at start-up, so the first pool update in flight does not pay the loading of the count's CUDA kernels."""
    W = torch.zeros((8, 26), dtype=torch.float32, device=dev); W[:, 6] = 1.0; H = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]], device=dev)
    for _ in range(3): _pass(W, H, 1e-4, 0.0025)
    if str(dev).startswith('cuda'): torch.cuda.synchronize()
