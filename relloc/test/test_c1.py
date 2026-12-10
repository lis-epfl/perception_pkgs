#!/usr/bin/env python3
"""CPU tests of the C1 lock (core/c1.py, RELLOC_C1; no GPU, no ROS): python3 test_c1.py -> one line per check, exit 1 on a failure.
  bits    Codec.encode_bits / decode_bits round trip (cameras with 0, 1, 9 and 300 3-D keypoints); truncated or padded datagrams decode
          to None; the keyframe validator drops a bits datagram (receivers without C1 never store it)
  rep     rep_of puts each camera's bits on the decoded keypoints through 'idx' (2-D keypoints 0; a camera without bits None)
  marks   solve_payload: a row takes the sender's bit where it has the sender's 3-D point, else the own keypoint's; a sender camera whose
          bits did not arrive counts as repeated, an own camera without bits as not repeated
  world   pool_request rows and rig_to_world_many candidates place a match consistently (the candidate maps the sender's world point onto
          the own world point), and a rig-frame transform as rule15.vio_world_estimate does at zero relative tilt (independent formula)
  single  SOLO / PAIR / SEP / no lock on constructed solves at the thresholds' edges; accept needs cf_med >= 0.35
  sched   the pool is updated at the first request and at every third request with >= 8 inliers, counting requests without matches
  pool    a synthetic room (exact matches + 1 mm noise, both drones moving, 10 requests over 3 s, rival candidates): c1.Lock locks by the
          pool on the true transform
  codes   repeated_codes: the cosine of the best match >= 1 m away, in this keyframe or the window (CPU torch)
  desc    unit_desc on the sender's PCA codes and fp16 float steps = the descriptors a receiver decodes from the datagrams (encode_v3 ->
          decode_v3; the wire carries a one-byte step code), the input C1's bit files were built from
  modes   modes_idx (vectorised) picks the same candidate modes as the replay's loop (cdump.modes_idx)
  epoch   BitSender resets its keyframe window on a VIO epoch change"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live import paths   # noqa: F401  (puts core/ on sys.path)
import c1, rule15, packet_codec as PC
rng = np.random.default_rng(11); FAIL = []
def check(name, ok, info=''):
    print(f'{"ok  " if ok else "FAIL"} {name} {info}'); (None if ok else FAIL.append(name))
def Rz(y): c, s = np.cos(y), np.sin(y); return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

# ---------------------------------------------------------------------------------------------------------------- bits
bits = [rng.integers(0, 2, n).astype(np.uint8) for n in (0, 1, 9, 300)]
g = PC.Codec.encode_bits(5, 0xDEADBEEF, bits); d = PC.Codec.decode_bits(g)
ok = d is not None and d['drone'] == 5 and d['kf'] == 0xDEADBEEF and len(d['bits']) == 4 and all(np.array_equal(a, b) for a, b in zip(d['bits'], bits))
ok = ok and PC.Codec.decode_bits(g[:-1]) is None and PC.Codec.decode_bits(g + b'\0') is None
try:
    P_ = np.load(paths.PCA); codec = PC.Codec(P_['mu'], P_['basis'], 1280, 800); val = codec.validate(g); info = f'(validate -> {val})'
except Exception as ex:   # the PCA file is part of the package; report rather than skip silently
    val = None; info = f'(no codec: {ex!r})'
check('bits', ok and val is False, f'{len(g)} bytes for 310 bits {info}')

# ---------------------------------------------------------------------------------------------------------------- rep
b = np.array([1, 0, 1, 1], np.uint8); idx = np.array([2, 0, 4, 1, 5, 3]); dep = np.where(idx < 4, 2.0, np.nan)
cam = {'kpts': np.zeros((6, 2)), 'depth': dep, 'idx': idx}
r = c1.rep_of([cam, cam], [b, None]); r2 = c1.rep_of([cam], None); r3 = c1.rep_of([cam, cam], [b])
check('rep', np.array_equal(r[0], [1, 1, 0, 0, 0, 1]) and r[1] is None and r2 == [None] and r3[1] is None and np.array_equal(r3[0], r[0]))

# ---------------------------------------------------------------------------------------------------------------- marks
class Corr: pass
n = 12; corr = Corr(); corr.camA = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1]); corr.camB = np.array([0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0])
hb = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1], bool); ha = np.array([0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0], bool)
corr.XB = np.where(hb[:, None], rng.normal(size=(n, 3)), np.nan); corr.XA = np.where(ha[:, None], rng.normal(size=(n, 3)), np.nan)
for k in ('cA', 'dA', 'cB', 'dB'): setattr(corr, k, rng.normal(size=(n, 3)))
ia = rng.integers(0, 8, n); ib = rng.integers(0, 8, n)
A = {0: {'rep': rng.integers(0, 2, 8).astype(np.uint8)}, 1: {}}; B = {0: {'rep': rng.integers(0, 2, 8).astype(np.uint8)}, 1: {}}   # camera 1: no bits
P = c1.solve_payload(corr, rng.random(n).astype(np.float32), ia, ib, A, B, None, None)
exp = [(B[corr.camB[k]]['rep'][ib[k]] if 'rep' in B[corr.camB[k]] else 1) if hb[k] else ((A[corr.camA[k]]['rep'][ia[k]] if 'rep' in A[corr.camA[k]] else 0) if ha[k] else 0) for k in range(n)]
check('marks', np.array_equal(P['mk'], exp) and P['hyps'].shape == (0, 5), f'{int(P["mk"].sum())} of {n} rows marked')

# ---------------------------------------------------------------------------------------------------------------- world
e_pl = e_ve = 0.0
for _ in range(300):
    own = (*rng.normal(0, 0.05, 2), rng.uniform(-np.pi, np.pi), *rng.normal(0, 3, 3)); peer = (*rng.normal(0, 0.05, 2), rng.uniform(-np.pi, np.pi), *rng.normal(0, 3, 3))
    th = rng.uniform(-np.pi, np.pi); t = rng.normal(0, 3, 3); V = np.array([[np.cos(th), np.sin(th), *t]])
    XB = rng.normal(0, 3, (5, 3)); XA = XB @ Rz(th).T + t   # a match: rig-B point and its rig-A image under V
    Pq = {'XB': XB, 'XA': XA, 'cA': np.zeros((5, 3)), 'dA': np.tile([1.0, 0, 0], (5, 1)), 'cB': np.zeros((5, 3)), 'dB': np.tile([1.0, 0, 0], (5, 1)),
          'camA': np.zeros(5, np.int8), 'camB': np.zeros(5, np.int8), 'ia': np.arange(5, dtype=np.int32), 'ib': np.arange(5, dtype=np.int32), 'hyps': V}
    W, C, ko, ks = c1.pool_request(Pq, own, peer, 7, 9)
    e_pl = max(e_pl, float(np.abs(W[:, 0:3] @ Rz(np.arctan2(C[0, 1], C[0, 0])).T + C[0, 2:5] - W[:, 9:12]).max()))
    yw, *tw = rule15.vio_world_estimate((0.0, 0.0, *own[2:]), (0.0, 0.0, *peer[2:]), np.array([0.0, 0.0, th, *t]))
    Cw = c1.rig_to_world_many(own, peer, V)[0]; e_ve = max(e_ve, abs((np.degrees(np.arctan2(Cw[1], Cw[0])) - yw + 180.0) % 360.0 - 180.0) * 1e-3, float(np.abs(Cw[2:5] - tw).max()))
check('world', e_pl < 1e-9 and e_ve < 1e-9 and ko[3] == 7 * c1.KEY_I + 3 and ks[4] == 9 * c1.KEY_I + 4, f'(placement {e_pl:.1e} m, against vio_world_estimate {e_ve:.1e})')

# ---------------------------------------------------------------------------------------------------------------- single
def sv(i, st6, amb, yaw=10.0, x=1.0, tA=None, tB=None, cf=0.5, ninl_raw=100):
    return dict(ok=1, i=i, j=i, st6=st6, amb_8_03=amb, ninl=ninl_raw, ninl_raw=ninl_raw, cf_med=cf, v_yaw=yaw, v_x=x, v_y=2.0, v_z=0.1, tA=float(i if tA is None else tA), tB=float(i if tB is None else tB))
z = lambda amb, b=100: b * (1 - amb) / np.sqrt(b * (1 + amb))
res = {}
S = c1.Single(); thr = 0.0025 + 0.001 * z(0.5); res['solo'] = (S.add(sv(1, thr - 1e-5, 0.5)) or (None,))[0] == 'solo'
S = c1.Single(); res['solo_edge'] = S.add(sv(1, thr + 1e-5, 0.5)) is None
S = c1.Single(); S.add(sv(1, 0.007, 0.8)); r = S.add(sv(2, 0.007, 0.8, yaw=11.9, x=1.13)); res['pair'] = r is not None and r[0] == 'pair' and len(r[1]) == 2   # z 1.49: PAIR, no SOLO
S = c1.Single(); S.add(sv(1, 0.007, 0.8)); res['pair_same_kf'] = S.add(sv(1, 0.007, 0.8, tA=1.5, tB=1.5)) is None
S = c1.Single(); S.add(sv(1, 0.007, 0.8)); res['pair_yaw'] = S.add(sv(2, 0.007, 0.8, yaw=12.1)) is None
S = c1.Single(); S.add(sv(1, 0.007, 0.9)); res['pair_z'] = S.add(sv(2, 0.007, 0.9)) is None                                       # z 0.73 < 1
S = c1.Single(); S.add(sv(1, 0.012, 0.6)); r = S.add(sv(2, 0.012, 0.6, tA=1.3, tB=1.3)); res['sep'] = r is not None and r[0] == 'sep'   # z 3.16, st6 12 mm
S = c1.Single(); S.add(sv(1, 0.012, 0.6)); res['sep_close'] = S.add(sv(2, 0.012, 0.6, tA=1.3, tB=1.2)) is None                   # received 0.2 s apart
S = c1.Single(); S.add(sv(1, 0.016, 0.6)); res['sep_sigma'] = S.add(sv(2, 0.016, 0.6, tA=1.3, tB=1.3)) is None
res['accept'] = c1.Single().accept(sv(1, 0.002, 0.5)) and not c1.Single().accept(sv(1, 0.002, 0.5, cf=0.349)) and not c1.Single().accept(dict(sv(1, 0.002, 0.5), st6=np.nan))
check('single', all(res.values()), ' '.join(k for k, v in res.items() if not v) or f'({len(res)} cases)')

# ---------------------------------------------------------------------------------------------------------------- sched
class FakePool:
    def __init__(self, thr, p, dev): self.thr = thr; self.pushes = 0; self.updates = []
    def set_thr(self, thr): self.thr = thr
    def reset(self): pass
    def push(self, *a): self.pushes += 1
    def update(self): self.updates.append(self.pushes); return {}
real_pool = c1.Pool; c1.Pool = FakePool
try:
    L = c1.Lock(dev='cpu'); one = {k: v[:1] for k, v in Pq.items()}; one['mk'] = np.zeros(1, np.uint8)
    for k, (ninl, has_m) in enumerate([(0, False), (20, True), (20, True), (20, True), (5, True), (20, True), (20, True), (20, True)]):
        L.add({'ok': 0, 'ninl': ninl, 'i': k, 'j': k, 'c1': ({'P': one, 'thr': 0.5, 'own': (0.0,) * 6, 'peer': (0.0,) * 6, 'tk': 0.2 * k, 'v': None} if has_m else None)})
    # request 1: counted (first request: update due) but without matches -> nothing; then counted requests with >= 8 inliers 2, 3, 4 | 6, 7, 8
    check('sched', L.pool.pushes == 7 and L.pool.updates == [3, 7], f'(pushes {L.pool.pushes}, updates after push {L.pool.updates})')
finally:
    c1.Pool = real_pool

# ---------------------------------------------------------------------------------------------------------------- pool
psi = np.radians(37.0); tW = np.array([1.2, -0.7, 0.15])                 # truth: peer VIO world -> own VIO world
Pw = np.column_stack([rng.uniform(-3, 3, 600), rng.uniform(-3, 3, 600), rng.uniform(0, 2.5, 600)])   # room points, own world
PBw = (Pw - tW) @ Rz(psi)                                               # the same points in the peer's world (Rz^T applied row-wise)
L = c1.Lock(dev='cpu'); got = None; cam_c = np.array([0.05, 0.0, 0.0]); thr = 0.6
for k in range(10):
    yA = 0.3 * k; pA = np.array([0.5 * np.cos(k), 0.4 * np.sin(k), 1.0]); yB = -0.2 * k + 1.0; pB = np.array([-1.0 + 0.1 * k, 0.5, 1.1])
    sel = rng.choice(len(Pw), 150, replace=False); XAr = (Pw[sel] - pA) @ Rz(yA); XBr = (PBw[sel] - pB) @ Rz(yB)
    XBn = XBr + rng.normal(0, 0.001, XBr.shape); XAn = np.where((np.arange(150) % 2 == 0)[:, None], XAr + rng.normal(0, 0.001, XAr.shape), np.nan)
    dA = (XAr - cam_c) / np.linalg.norm(XAr - cam_c, axis=1, keepdims=True); dB = (XBr - cam_c) / np.linalg.norm(XBr - cam_c, axis=1, keepdims=True)
    th_k = psi + yB - yA; t_k = Rz(yA).T @ (Rz(psi) @ pB + tW - pA)        # the true transform between the two rig frames of this request
    riv = [[np.cos(a), np.sin(a), *rng.normal(0, 2, 3)] for a in rng.uniform(-np.pi, np.pi, 11)]
    Pq = {'XB': XBn, 'XA': XAn, 'cA': np.tile(cam_c, (150, 1)), 'dA': dA, 'cB': np.tile(cam_c, (150, 1)), 'dB': dB, 'camA': np.zeros(150, np.int8), 'camB': np.zeros(150, np.int8),
          'ia': np.arange(150, dtype=np.int32), 'ib': np.arange(150, dtype=np.int32), 'cf': np.full(150, 0.6, np.float32), 'mk': np.zeros(150, np.uint8),
          'hyps': np.array([[np.cos(th_k + 0.01), np.sin(th_k + 0.01), *(t_k + 0.02)]] + riv)}
    est = L.add({'ok': 0, 'ninl': 60, 'i': k, 'j': k, 'c1': {'P': Pq, 'thr': thr, 'own': (0.0, 0.0, yA, *pA), 'peer': (0.0, 0.0, yB, *pB), 'tk': 0.3 * k, 'v': None}})
    if est is not None: got = (k, est); break
st = L.last or {}
ok = got is not None and L.kind == 'pool' and abs((got[1][0] - np.degrees(psi) + 180.0) % 360.0 - 180.0) < 0.05 and np.abs(got[1][1:4] - tW).max() < 0.005
check('pool', ok, f'(locked at request {got[0] + 1 if got else None}, kind {L.kind}; zp8 {st.get("zp8", np.nan):.1f}, sigma {1e3 * st.get("st_da", np.nan):.2f} mm, '
                   f'extent {min(st.get("a80A", np.nan), st.get("a80B", np.nan)):.1f} deg / {st.get("r80", np.nan):.2f} m'
                   + (f'; error {abs(got[1][0] - np.degrees(psi)):.3f} deg / {1e3 * np.abs(got[1][1:4] - tW).max():.2f} mm)' if got else ')'))

# ---------------------------------------------------------------------------------------------------------------- codes
def unit(v): v = np.asarray(v, np.float32); return v / np.linalg.norm(v, axis=1, keepdims=True)
E = np.eye(64, dtype=np.float32)
G = unit([E[0], E[0], E[1], E[1] + 0.05 * E[2], E[3]]); X = np.array([[0, 0, 0], [2.0, 0, 0], [5, 0, 0], [5.5, 0, 0], [9, 0, 0]])
u = c1.repeated_codes(G, X, [], 'cpu')                                     # 0-1 alike 2 m apart; 2-3 alike but 0.5 m apart; 4 alone
Gp = unit([E[1]]); Xp = np.array([[8.0, 0, 0]]); u2 = c1.repeated_codes(G, X, [(Gp, Xp)], 'cpu')   # a previous keyframe repeats 2 and 3 from >= 1 m
ok = list(u[:2]) == [255, 255] and u[2] == 0 and u[3] == 0 and u[4] == 0 and u2[2] == 255 and u2[3] == round(255 * float(G[3] @ Gp[0]))
check('codes', ok, f'(alone {u.tolist()}, with the window {u2.tolist()})')
# ---------------------------------------------------------------------------------------------------------------- desc
P_ = np.load(paths.PCA); codec = PC.Codec(P_['mu'], P_['basis'], 1280, 800); K = 60
d64 = rng.normal(0, 0.13, (K, codec.D)).astype(np.float32) @ codec.B + codec.mu                         # descriptors around the PCA mean (spread as XFeat's)
zq = (d64 - codec.mu) @ codec.B.T; sc = 7.0 / np.maximum(np.abs(zq).max(1, keepdims=True), 1e-6)         # the sender's quantisation (build_packet)
q = np.clip(np.round(zq * sc), -7, 7).astype(np.int8); step = (1.0 / sc[:, 0]).astype(np.float16)      # its camera dicts hold the float step
dep = np.full(K, np.nan); dep[:40] = rng.uniform(1.0, 8.0, 40)
cam = {'kpts': np.column_stack([rng.uniform(0, 1279, K), rng.uniform(0, 799, K)]).astype(np.float32), 'q': q, 'step': step, 'depth': dep}
hdr = dict(t=1.0, roll=0.0, pitch=0.0, yaw=0.1, x=0.0, y=0.0, z=1.0, epoch=1, age_s=1.0, health=200, basis=0)
dec = codec.decode_v3(codec.encode_v3(3, 7, hdr, [cam]))['cams'][0]; Gu = c1.unit_desc(codec, q, step)
err = float(np.abs(unit(dec['desc'].astype(np.float32)) - Gu[np.asarray(dec['idx'])]).max()); cu = (Gu @ Gu.T)[np.triu_indices(K, 1)]
check('desc', err < 1e-6, f"(the sender's codes and fp16 steps through unit_desc = what a receiver decodes: max difference {err:.1e}; pairwise cosine median {np.median(cu):.2f})")
# ---------------------------------------------------------------------------------------------------------------- modes
def modes_loop(Hh, sc, nmax):   # cdump.modes_idx (the replay's candidate modes), the reference
    out = []; V = []
    for k in np.argsort(-sc, kind='stable'):
        if len(out) >= nmax or sc[k] <= 0: break
        h = Hh[k]
        if not np.isfinite(h).all(): continue
        if V:
            A_ = np.array(V); dy = np.abs(np.degrees(np.arctan2(A_[:, 1] * h[0] - A_[:, 0] * h[1], A_[:, 0] * h[0] + A_[:, 1] * h[1]))); dt = np.linalg.norm(A_[:, 2:5] - h[2:5], axis=1)
            if not ((dy > 3.0) | (dt > 0.3)).all(): continue
        V.append(h); out.append(int(k))
    return out
nb = 0
for t in range(1000):
    K = int(rng.integers(1, 1200)); nc = int(rng.integers(1, 12)); cen = rng.normal(0, 1, (nc, 4)); cen[:, 0] = rng.uniform(-np.pi, np.pi, nc); w = rng.integers(0, nc, K)
    a = cen[w, 0] + rng.normal(0, np.radians(rng.choice([0.5, 2.0, 4.0])), K); Hm = np.column_stack([np.cos(a), np.sin(a), cen[w, 1:] + rng.normal(0, rng.choice([0.05, 0.2, 0.5]), (K, 3))])
    scm = rng.integers(-5, 400, K).astype(float)
    if t % 7 == 0: Hm[rng.integers(0, K, 3)] = np.nan
    if t % 5 == 0: scm[rng.integers(0, K, K // 3)] = scm[0]
    nb += modes_loop(Hm, scm, 8) != c1.modes_idx(Hm, scm, 8)
check('modes', nb == 0, f'(vectorised = the replay loop on 1000 random candidate sets with clusters, ties and NaN rows; {nb} different)')

BS = c1.BitSender('cpu'); BS.epoch = 3; BS.prev = [(G, X)]
BS.bits(None, [], [], epoch=3); n_same = len(BS.prev); BS.bits(None, [], [], epoch=4); n_new = len(BS.prev)
check('epoch', n_same == 2 and n_new == 1 and len(BS.prev[0][0]) == 0, f'(window after a keyframe: same epoch {n_same}, new epoch {n_new})')

# ---------------------------------------------------------------------------------------------------------------- the SOLO rule (SoloLock)
def sv(st6, nraw=60, amb=0.6, ok=1, v=(30.0, 1.0, 2.0, 0.5), **kw):
    return dict(ok=ok, v_yaw=v[0], v_x=v[1], v_y=v[2], v_z=v[3], ninl=50, ninl_raw=nraw, amb_8_03=amb, st6=st6, i=3, j=26, t=0.0, **kw)
z0 = c1.zmargin8(sv(0.004)); line = 0.0025 + 0.001 * z0
L = c1.SoloLock(); r_above = L.add(sv(line + 1e-4)); r_on = L.add(sv(line - 1e-4, v=(31.0, 1.1, 2.1, 0.4)))
ok_lock = r_above is None and r_on is not None and L.kind == 'solo' and len(L.members) == 1 and np.allclose(r_on, [31.0, 1.1, 2.1, 0.4])
ok_final = L.add(sv(0.0, v=(50.0, 9.0, 9.0, 9.0))) is r_on or np.allclose(L.add(sv(0.0, v=(50.0, 9.0, 9.0, 9.0))), r_on)
L2 = c1.SoloLock(); bad = [L2.add(sv(0.001, ok=0)), L2.add(sv(0.001, v=(np.nan, 0, 0, 0))), L2.add({k: v for k, v in sv(0.001).items() if k != 'st6'}), L2.add(None)]
ok_gates = all(x is None for x in bad) and not L2.locked
L3 = c1.SoloLock(); ok_margin = L3.add(sv(0.0060, nraw=400, amb=0.2)) is not None          # a large margin raises the line (z ~ 14.6 -> 17.1 mm)
L.reset(); ok_reset = not L.locked and L.estimate is None and L.members == []
check('solo', ok_lock and ok_final and ok_gates and ok_margin and ok_reset,
      f'(line at z {z0:.1f}: {1000 * line:.2f} mm; above the line no lock, on it a lock with the solve\'s own estimate {ok_lock}; locked stays {ok_final}; '
      f'no pose / NaN / no sigma / None refused {ok_gates}; margin raises the line {ok_margin}; reset {ok_reset})')

print('ALL PASSED' if not FAIL else f'FAILED: {FAIL}'); sys.exit(1 if FAIL else 0)
