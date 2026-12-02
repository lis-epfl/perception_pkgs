"""A synthetic C-stage job (review24/latency): numpy only, so that tests can use it without a GPU. live/pipe.py warms the C worker with it
(RELLOC_C_WARM) and orin/gbench.py times the C stage on it."""
import numpy as np


def synth_job(seed=0, n_pair=160, pairs=((0, 0), (0, 1), (1, 1), (2, 2), (3, 3), (2, 3)), wrong=0.25, no3d=0.3, noise_deg=0.0):
    """a synthetic C-stage job (warm-up / tests; no GPU): two 4-camera rigs see the same random points, their frames related by a 4-DoF
    transform (p_A = Rz(yaw) p_B + t); most keypoints carry a 3-D point on either side, a quarter of the matches are wrong.
    Returns (A_np, B_np, st, g) as CWorker.call takes them."""
    rng = np.random.default_rng(seed); yaw = rng.uniform(-np.pi, np.pi); t = rng.uniform(-1.5, 1.5, 3) * np.array([1.0, 1.0, 0.2])
    cy, sy = np.cos(yaw), np.sin(yaw); Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    S_ = [{c: {'c': rng.uniform(-0.06, 0.06, 3), 'd': [], 'X': []} for c in range(4)} for _ in range(2)]; IDX = []; CONF = []; n_ = [dict.fromkeys(range(4), 0), dict.fromkeys(range(4), 0)]
    for (ca, cb) in pairs:
        PA = rng.uniform(-4.0, 4.0, (n_pair, 3)); PA[:, 2] = rng.uniform(-2.0, 0.5, n_pair); PB = (PA - t) @ Rz
        for side, c, P in ((0, ca, PA), (1, cb, PB)):
            v = P - S_[side][c]['c']; v = v / np.linalg.norm(v, axis=1, keepdims=True)
            if noise_deg > 0:   # tests: rays off by about noise_deg, so that many correspondences sit near the inlier threshold
                v = v + np.tan(np.radians(noise_deg)) * rng.normal(0, 1, v.shape); v = v / np.linalg.norm(v, axis=1, keepdims=True)
            S_[side][c]['d'].append(v)
            X = P.copy(); X[rng.random(n_pair) < no3d] = np.nan; S_[side][c]['X'].append(X)
        ia = n_[0][ca] + np.arange(n_pair); ib = n_[1][cb] + np.arange(n_pair); w = np.where(rng.random(n_pair) < wrong)[0]
        if len(w) > 1: ib[w] = ib[np.roll(w, 1)]
        n_[0][ca] += n_pair; n_[1][cb] += n_pair
        IDX.append(np.stack([ia, ib], 1).astype(np.int64)); CONF.append(rng.uniform(0.1, 1.0, n_pair).astype(np.float32))
    out = []
    for side in (0, 1):
        o = {}
        for c in range(4):
            if not S_[side][c]['d']: continue
            d = np.concatenate(S_[side][c]['d']); o[c] = {'c': S_[side][c]['c'], 'd': d, 'X': np.concatenate(S_[side][c]['X']), 'q': np.ones(len(d), np.float32)}
        out.append(o)
    st = {'pf_max': 0, 'pf_sum4': 0, 'npairs': len(pairs), 'corr_n': 0, 'ninl': 0, 'ninl_raw': 0, 'amb': np.nan, 'sy': np.nan, 'st': np.nan, 'spread': np.nan, 'ok': 0, 'v': None}
    return out[0], out[1], st, (list(pairs), IDX, CONF)
