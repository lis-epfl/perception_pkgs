#!/usr/bin/env python3
"""CPU tests of the low-latency paths (relloc2 review24/latency, README "Latency"): each fast path must give the numbers of the path it
replaces. No GPU, no ROS (torch on the CPU).  usage: python3 test/test_latency.py   (one line per check, exit 1 on a failure)
  dec     packet_codec.decode_v3_fast = decode_v3 (in order, shuffled, with lost datagrams, without header)
  twin    packet_codec.twin_v3 = decode_v3 of the packet just encoded
  side    node15.peer_side_fast = peer_side (torch on the CPU), with and without a ray table
  pose    vio.VioBuffer(bias_at_pose=True) asked 0-3 poses late = the default buffer asked as soon as the closing pose has arrived, for
          instants at a pose stamp, 1 us, 60 ms and 130 ms before it, and across a VIO restart
  out     lggraph.out_fast = the per-pair device loop of match_many (on CPU tensors)
  warm    pipe.synth_job is a consistent problem (the true transform explains the correct matches)
  graph   test_graph.py covers the event sharing"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', 'core'))
import numpy as np, torch
import packet_codec as PC, node15, solver as S
from live import paths, calib as CAL, vio as VIO
from scipy.spatial.transform import Rotation as Rot

FAILS = []; SKIPS = []
def check(name, ok, detail=''):
    print(('ok    ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({detail})')); (None if ok else FAILS.append(name))

def same_dec(a, b):
    if a['hdr'] != b['hdr'] or a['missing'] != b['missing'] or len(a['cams']) != len(b['cams']): return False
    return all(np.array_equal(x[k], y[k], equal_nan=True) and x[k].dtype == y[k].dtype and x[k].shape == y[k].shape for x, y in zip(a['cams'], b['cams']) for k in ('kpts', 'q', 'step', 'depth', 'idx'))

def keyframe(rng, trial):
    cams = []
    for c in range(4):
        n = int(rng.choice([0, 500, 500, 500, 137, 61])); n3 = int(rng.integers(0, n + 1)) if n else 0
        kp = np.stack([rng.integers(0, 1280, n), rng.integers(0, 800, n)], 1).astype(np.float32); dep = np.full(n, np.nan); dep[:n3] = np.exp(rng.uniform(np.log(0.25), np.log(18.0), n3))
        cams.append({'kpts': kp, 'q': rng.integers(-7, 8, (n, 32)).astype(np.int8), 'step': rng.uniform(0.016, 0.19, n).astype(np.float16), 'depth': dep})
    hdr = {'t': 1782232105.1 + trial, 'roll': 0.0123, 'pitch': -0.0456, 'yaw': 1.234, 'x': 0.5, 'y': -1.5, 'z': 0.9, 'epoch': 3, 'age_s': 12.3, 'health': 200, 'basis': 0}
    return hdr, cams

def main():
    P_ = np.load(paths.PCA); C = PC.Codec(P_['mu'], P_['basis'], 1280, 800); rng = np.random.default_rng(0)
    # dec / twin
    bad_d = 0; bad_t = 0; N = 240
    for trial in range(N):
        hdr, cams = keyframe(rng, trial); dg = C.encode_v3(3, trial, hdr, cams); full = dg
        if trial % 4 == 1: dg = [dg[i] for i in rng.permutation(len(dg))]
        if trial % 4 == 2: dg = [g for g in dg if rng.random() > 0.15]
        if trial % 4 == 3: dg = [dg[i] for i in rng.permutation(len(dg))][:max(1, len(dg) // 2)]
        bad_d += int(not same_dec(C.decode_v3(dg, reconstruct=False), C.decode_v3_fast(dg)))
        bad_t += int(not same_dec(C.decode_v3(full, reconstruct=False), C.twin_v3(full, cams)))
    check(f'dec: decode_v3_fast = decode_v3 on {N} keyframes (ordered, shuffled, 15 % lost, half lost)', bad_d == 0, bad_d)
    check(f'twin: twin_v3 = decode_v3 on {N} own packets (empty cameras, 0..n 3-D points)', bad_t == 0, bad_t)
    # side (needs a calibration: any flight folder; RELLOC_TEST_FLIGHT_DIR or relloc2's s3 nxt3)
    fd = os.environ.get('RELLOC_TEST_FLIGHT_DIR', '/home/toumieh/vio_dataset/relloc2/review22/inputs/runs_vio/V2R60y_s3_nxt3')
    if os.path.isdir(fd):
        cal = CAL.load_flight_folder(fd); pc = cal.peer_calib(node15); Cc = PC.Codec(P_['mu'], P_['basis'], cal.W, cal.H)
        vv, uu = np.mgrid[0:cal.H, 0:cal.W]; UV = np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float64)
        LUT = [np.concatenate([cal.unproject(c, UV[a:a + 65536]) for a in range(0, len(UV), 65536)]).reshape(cal.H, cal.W, 3) for c in range(cal.ncam)]
        def rays(c, kp):
            ki = np.round(np.asarray(kp, np.float64)).astype(np.int64); return LUT[c][ki[:, 1], ki[:, 0]]
        ii = rng.integers(0, len(UV), 20000)
        check('table: the ray table = the direct rays on 20,000 whole pixels per camera', all(np.array_equal(cal.unproject(c, UV[ii]), LUT[c].reshape(-1, 3)[ii], equal_nan=True) for c in range(cal.ncam)))
        bad = 0; M = 40
        for trial in range(M):
            hdr, cams = keyframe(rng, trial); dec = Cc.decode_v3(Cc.encode_v3(3, trial, hdr, cams), reconstruct=False)
            A = node15.peer_side(dec, pc, Cc, dev='cpu')
            bad += int(not (node15.side_equal(A, node15.peer_side_fast(dec, pc, Cc, dev='cpu')) and node15.side_equal(A, node15.peer_side_fast(dec, pc, Cc, dev='cpu', rays_fn=rays))))
        check(f'side: peer_side_fast = peer_side on {M} keyframes, with and without the ray table', bad == 0, bad)
    else: print(f'SKIP  side / table: no flight folder at {fd} (set RELLOC_TEST_FLIGHT_DIR)'); SKIPS.append('side / table')
    # pose
    r2 = np.random.default_rng(1); t = 100.0; R = Rot.identity(); w = np.zeros(3); gy = []; poses = []; bias = np.array([0.004, -0.003, 0.002])
    for k in range(190 * 20):
        w = 0.98 * w + r2.normal(0, 0.05, 3); dt = 1 / 190.0; R = R * Rot.from_rotvec(w * dt); t += dt; gy.append((t, w + bias + r2.normal(0, 0.002, 3)))
        if k % 26 == 0: poses.append((t, R.as_quat(), np.array([0.01 * k, 0.0, 1.0])))
    def run(flag, late, back, restart=None):
        """the pose at (stamp of pose i) - back, asked when `late` more poses than pose i have arrived; restart: the VIO starts over at that pose"""
        vb = VIO.VioBuffer(bias_at_pose=flag); out = {}; gi = 0; kfs = {i: poses[i][0] - back for i in range(5, len(poses) - 5)}
        for n, (tp, qq, pp) in enumerate(poses):
            while gi < len(gy) and gy[gi][0] <= tp + 0.03: vb.add_gyro(*gy[gi]); gi += 1
            if restart is not None and n == restart: vb.add(tp + 5.0, qq, pp); vb.add(tp, qq, pp)   # a jump ahead, then back in time: two epoch changes
            else: vb.add(tp, qq, pp)
            i = n - late
            if i in kfs:
                Pz = vb.pose(kfs[i])
                if Pz is not None: out[i] = (Pz[0].as_quat(), Pz[1], Pz[2])
        return out
    eq = lambda x, y: sum(int(np.array_equal(x[i][0], y[i][0]) and np.array_equal(x[i][1], y[i][1])) for i in x if i in y)
    ok = True; detail = []
    for back in (0.0, 1e-6, 0.06, 0.13):
        a0 = run(False, 0, back)
        for late in (0, 1, 2, 3):
            c0 = run(True, late, back); ok = ok and eq(a0, c0) == len(a0) and len(a0) > 100; detail.append((back, late, eq(a0, c0), len(a0)))
    b0 = run(False, 2, 0.06); a0 = run(False, 0, 0.06)
    check('pose: bias_at_pose asked 0-3 poses late = the default asked on time, at 0 / 1 us / 60 ms / 130 ms before a pose stamp', ok, detail)
    check(f'pose: the default asked two poses late differs ({eq(a0, b0)} of {len(a0)} equal): the fix is needed', eq(a0, b0) < len(a0))
    a1 = run(False, 0, 0.06, restart=60); c1 = run(True, 2, 0.06, restart=60)
    common = [i for i in a1 if i in c1 and a1[i][2] == c1[i][2]]   # same epoch at both asking times
    check(f'pose: across a VIO restart the bias history stays with its poses ({len(common)} keyframes compared)',
          len(common) > 60 and all(np.array_equal(a1[i][0], c1[i][0]) and np.array_equal(a1[i][1], c1[i][1]) for i in common))
    def first(flag, npose):
        """the pose at the stamp of the buffer's FIRST pose, asked when npose poses have arrived"""
        vb = VIO.VioBuffer(bias_at_pose=flag); gi = 0
        for tp, qq, pp in poses[:npose]:
            while gi < len(gy) and gy[gi][0] <= tp + 0.03: vb.add_gyro(*gy[gi]); gi += 1
            vb.add(tp, qq, pp)
        return vb.pose(poses[0][0])
    r = [first(True, n) is None for n in (1, 2, 3, 4)]
    check('pose: an instant on the stamp of the first pose after a VIO start has no answer, asked on time or 1-3 poses late', all(r), r)
    # out: the matcher's results taken in two copies
    try:
        import lggraph as LGG
        r3 = np.random.default_rng(3); bad = 0
        for trial in range(200):
            B_, M_ = int(r3.integers(1, 7)), int(r3.choice([0, 1, 37, 500])); m0 = r3.integers(-1, max(M_, 1), (B_, M_)); m0[r3.random((B_, M_)) < 0.6] = -1
            if trial % 20 == 0: m0[:] = -1
            m0 = torch.from_numpy(m0.astype(np.int64)); ms0 = torch.from_numpy(r3.random((B_, M_)).astype(np.float32)).half()
            o, cf = LGG.out_fast(m0.cpu().numpy(), ms0.float().cpu().numpy())
            for k in range(B_):
                valid = m0[k] > -1; i0 = torch.where(valid)[0]; i1 = m0[k][valid]; ra = torch.stack([i0, i1], -1).cpu().numpy(); rb = ms0[k][valid].float().cpu().numpy()
                bad += int(not (np.array_equal(ra, o[k]) and ra.dtype == o[k].dtype and ra.shape == o[k].shape and np.array_equal(rb, cf[k]) and rb.dtype == cf[k].dtype))
        check('out: lggraph.out_fast = the per-pair loop on 200 random match tables (also empty ones)', bad == 0, bad)
    except ImportError as ex: print(f'SKIP  out: lggraph not importable here ({ex})'); SKIPS.append('out')
    # warm
    from live import pipe_synth as PS
    ok = True
    for seed, n in ((1, 60), (2, 170), (3, 350)):
        A, B, st, (sel, IDX, CONF) = PS.synth_job(seed, n); L = [[] for _ in range(8)]
        for (ca, cb), idx in zip(sel, IDX):
            ia, ib = idx[:, 0], idx[:, 1]
            for l, x in zip(L, (np.repeat(A[ca]['c'][None], len(ia), 0), A[ca]['d'][ia], A[ca]['X'][ia], np.repeat(B[cb]['c'][None], len(ib), 0), B[cb]['d'][ib], B[cb]['X'][ib], np.full(len(ia), ca), np.full(len(ib), cb))): l.append(x)
        corr = S.Corr(*[np.concatenate(x) for x in L]); rg = np.random.default_rng(seed); yaw = rg.uniform(-np.pi, np.pi); tt = rg.uniform(-1.5, 1.5, 3) * np.array([1.0, 1.0, 0.2])
        ok = ok and float((corr.residuals(np.array([np.cos(yaw), np.sin(yaw), *tt])) < 0.01).mean()) > 0.6
    check('warm: the synthetic jobs are consistent (the true transform explains > 60 % of the matches)', ok)
    print(f'\n{len(FAILS)} failed' if FAILS else ('\nall latency checks passed' + (f' ({len(SKIPS)} SKIPPED: {", ".join(SKIPS)})' if SKIPS else ''))); return 1 if FAILS else 0

if __name__ == '__main__':
    sys.exit(main())
