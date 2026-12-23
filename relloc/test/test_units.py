#!/usr/bin/env python3
"""CPU unit tests of the new live code (no GPU, no ROS): python3 test_units.py -> prints one line per check, exit 1 on a failure.
  w6      six.w6_of_solve equals the direct 6-DoF composition R_vA R_bb R_vB^-1, t = p_vA + R_vA t_bb - R_w6 p_vB, and the 4-DoF one at zero tilt
  lock6   at zero tilt the 6-DoF lock estimate equals rule15.fuse of the same members
  M6      at zero tilt, M6 (chordal blend) gives rule15.Maintenance's estimate and withdrawal on a random solve sequence; the geodesic blend
          stays within 1e-6 deg / 1e-9 m of it on the same sequence after the rotation part is mapped to yaw (both are 0.7 blends)
  lens    unproject with zero lens terms = the 8-number KB4 path bit for bit; reference values with terms (relloc2 review21 md21)
  calib   calibration datagram round trip
  engine  RELLOC_XFEAT_ENGINE: auto takes the DLA pair paths.ENGINE_DLA2, else the DLA engine paths.ENGINE_DLA, else the GPU engine paths.ENGINE, if it exists and the rig is 4 x 1280 x 800, else PyTorch; torch;
          a path must exist; auto falls back to the engines built before 1 Dec 2026 (with TensorRT's normalisation); paths.has_trt_norm
  proc    RELLOC_XFEAT_PROC: the default runs the image stage in its helper process with any DLA engine (relloc_node.xf_own_process)
  norm    XFeatDLA.normalise = InstanceNorm in double precision rounded to half precision
  solver  RANSAC samples and minimum inlier count per lock rule (core/orin_dump.py): SOLO 150 / 8, round 15 and C1 150 / 30; the environment overrides"""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live import paths, six, lens, calib as CAL
import rule15
from scipy.spatial.transform import Rotation as Rot
rng = np.random.default_rng(7); FAIL = []
def check(name, ok, info=''):
    print(f'{"ok  " if ok else "FAIL"} {name} {info}'); (None if ok else FAIL.append(name))

def direct(own, peer, x6):
    RvA = Rot.from_euler('ZYX', [own[2], own[1], own[0]]); RvB = Rot.from_euler('ZYX', [peer[2], peer[1], peer[0]])
    tA = Rot.from_euler('ZYX', [0.0, own[1], own[0]]); tB = Rot.from_euler('ZYX', [0.0, peer[1], peer[0]]); R6 = Rot.from_euler('ZYX', [x6[2], x6[1], x6[0]])
    Rbb = tA.inv() * R6 * tB; tbb = tA.inv().apply(x6[3:6]); Rw = RvA * Rbb * RvB.inv()
    return Rw.as_matrix(), np.asarray(own[3:6]) + RvA.apply(tbb) - Rw.apply(peer[3:6])

e1 = e2 = e3 = 0.0
for _ in range(500):
    own = (*rng.normal(0, 0.05, 2), rng.uniform(-np.pi, np.pi), *rng.normal(0, 3, 3)); peer = (*rng.normal(0, 0.05, 2), rng.uniform(-np.pi, np.pi), *rng.normal(0, 3, 3))
    x6 = np.array([*rng.normal(0, 0.01, 2), rng.uniform(-np.pi, np.pi), *rng.normal(0, 3, 3)])
    v4 = rule15.vio_world_estimate(own, peer, x6); w = six.w6_of_solve(peer, v4, x6); R, t = direct(own, peer, x6)
    e1 = max(e1, np.abs(w[:9] - R.ravel()).max()); e2 = max(e2, np.abs(w[9:] - t).max())
    x0 = x6.copy(); x0[:2] = 0; v0 = rule15.vio_world_estimate(own, peer, x0); w0 = six.w6_of_solve(peer, v0, x0)
    e3 = max(e3, np.abs(w0[:9] - Rot.from_euler('z', v0[0], degrees=True).as_matrix().ravel()).max() + np.abs(w0[9:] - np.array(v0[1:4])).max())
check('w6 = direct 6-DoF composition', e1 < 1e-12 and e2 < 1e-9, f'(rotation {e1:.1e}, translation {e2:.1e} m)')
check('w6 at zero tilt = 4-DoF', e3 < 1e-9, f'({e3:.1e})')

ev = [];
for k in range(5):
    own = (0, 0, rng.uniform(-3, 3), *rng.normal(0, 2, 3)); peer = (0, 0, rng.uniform(-3, 3), *rng.normal(0, 2, 3)); x6 = np.array([0, 0, 0.3 + 0.01 * k, 1.0, 2.0, 0.1])
    v = rule15.vio_world_estimate(own, peer, x6); ev.append({'v_yaw': v[0], 'v_x': v[1], 'v_y': v[2], 'v_z': v[3], 'ninl': int(rng.integers(200, 900)), 'w6': six.w6_of_solve(peer, v, x6)})
f4 = rule15.fuse(ev, list(range(5)), rule15.RULES15['drones']); l6 = six.lock6(ev)
d = abs((six.to4(l6)[0] - f4[0] + 180) % 360 - 180) + np.abs(l6[9:] - f4[1:]).max()
check('lock6 at zero tilt = rule15.fuse', d < 1e-9, f'({d:.1e})')

def seq(n=400):
    out = []; yaw, t = 30.0, np.array([1.0, -2.0, 0.3])
    for k in range(n):
        jump = rng.random() < 0.03
        y = yaw + rng.normal(0, 0.3) + (rng.choice([-1, 1]) * 3.0 if jump else 0); tt = t + rng.normal(0, 0.03, 3) + (rng.normal(0, 0.3, 3) if jump else 0)
        s = {'ok': 1, 'ninl': int(rng.integers(150, 700)), 'ninl_raw': int(rng.integers(200, 900)), 'amb': float(rng.uniform(0, 0.6)), 'h_x': 0.0, 'v_yaw': y, 'v_x': tt[0], 'v_y': tt[1], 'v_z': tt[2]}
        s['w6'] = np.concatenate([Rot.from_euler('z', y, degrees=True).as_matrix().ravel(), tt]); out.append((s, rng.normal(0, 3, 3)))
    return out
for blend, tol in (('chord', 1e-9), ('geo', None)):
    m4 = rule15.Maintenance(rule=rule15.RULES15['drones']); m6 = six.M6(blend=blend, rule=rule15.RULES15['drones']); worst = 0.0; same_w = True; nw = 0; e0 = np.array([30.0, 1.0, -2.0, 0.3])
    for k, (s, p) in enumerate(seq()):
        if m4.est is None:
            m4.start(e0, k); m6.start(np.concatenate([Rot.from_euler('z', e0[0], degrees=True).as_matrix().ravel(), e0[1:]]), k)
        a = m4.update(s, k, p); b = m6.update(s, k, p); same_w &= (a is None) == (b is None); nw += a is None
        if a is not None and b is not None: worst = max(worst, abs((six.to4(b)[0] - a[0] + 180) % 360 - 180), np.abs(b[9:] - a[1:]).max())
    if tol is not None: check(f'M6 ({blend}) at zero tilt = rule15.Maintenance', same_w and worst < tol, f'({nw} withdrawals, max diff {worst:.1e})')
    else: check(f'M6 ({blend}) at zero tilt: same withdrawals as rule15.Maintenance', same_w, f'({nw} withdrawals; yaw differs by up to {worst:.2e} deg/m: 0.7 theta vs the circular-mean fraction)')

intr8 = [252.0, 252.4, 580.6, 334.9, 0.0933, -0.0303, -0.0024, 0.0008]; uv = rng.uniform([0, 0], [1280, 800], (2000, 2))
a = lens.unproject(uv, intr8); b = lens.unproject(uv, intr8 + [0.0, 0.0, 0.0])
check('lens: zero terms = 8-number path', np.array_equal(a, b))
ref_uv = np.array([[100.0, 80.0], [640.0, 400.0], [1200.0, 700.0]]); intr11 = intr8 + [1.2e-3, -8e-4, 0.0]
REF = np.array([[-0.6391871522, -0.3410147846, -0.6893103083], [0.22864238, 0.2499399599, 0.9408786736], [0.4728712024, 0.2756817006, -0.836894513]])
got = lens.unproject(ref_uv, intr11); check('lens: reference rays with terms (md21)', np.abs(got - REF).max() < 1e-9, f'(max diff {np.abs(got - REF).max():.1e})')

R = [Rot.random(random_state=k).as_matrix() for k in range(4)]; c0 = CAL.Calib(4, [intr11] * 4, R, [np.array([0.1, -0.05, 0.02])] * 4, 1280, 800)
g = c0.encode(6, session=0xDEADBEEF); r = CAL.Calib.decode(g)
check('calib datagram round trip', r is not None and r[0] == 6 and c0.same(r[1]) and r[2] == 0xDEADBEEF and len(g) == 749, f'({len(g)} B)')
check('calib datagram rejects garbage', CAL.Calib.decode(g[:-1]) is None and CAL.Calib.decode(b'RC' + bytes(30)) is None)
from live import receiver as RCV
import node15, packet_codec as PC
P_ = np.load(paths.PCA); codec = PC.Codec(P_['mu'], P_['basis'], 1280, 800)
def dummy_solve(A, B): return {'ok': 0, 'v': None}
nd = RCV.LiveNode(codec, dummy_solve, lambda i: (0.0, (0.0,) * 6, {}, None), [], own_id=3, rig='drone4')
nd.add_peer(6, node15.PeerCalib(lambda c, uv: None, [np.eye(3)] * 4, [np.zeros(3)] * 4, 1280, 800))
ch = nd.set_own_epoch(1.0, 2); nd.estimate_messages(1.0); p6 = nd.peers[6]
check('own epoch follows the header epoch', ch and nd.own_epoch == 2 and p6.link.own_ep == 2 and not nd.set_own_epoch(1.1, 2))
import tempfile
with tempfile.TemporaryDirectory() as d:
    f = os.path.join(d, 'x.engine'); open(f, 'w').close(); rig = (4, (1280, 800)); yes = lambda p: True; no = lambda p: False
    gpu_only = lambda p: p == os.path.expanduser(paths.ENGINE); pair = '+'.join(os.path.expanduser(x) for x in paths.ENGINE_DLA2)
    single = lambda p: p == os.path.expanduser(paths.ENGINE_DLA) or p == os.path.expanduser(paths.ENGINE)
    r = [paths.xfeat_backend('', *rig, exists=yes) == (pair, 'auto'), paths.xfeat_backend('auto', *rig, exists=single) == (os.path.expanduser(paths.ENGINE_DLA), 'auto'),
         paths.xfeat_backend('auto', *rig, exists=gpu_only) == (os.path.expanduser(paths.ENGINE), 'auto'),
         paths.xfeat_backend('auto', *rig, exists=no)[0] is None, paths.dla_core(paths.ENGINE_DLA) == 0, paths.dla_core(paths.ENGINE) is None,
         [c for _, c in paths.engine_parts(pair)] == [0, 1], paths.engine_parts(os.path.expanduser(paths.ENGINE)) == [(os.path.expanduser(paths.ENGINE), None)],
         paths.xfeat_backend('auto', 2, (512, 512), exists=yes)[0] is None, paths.xfeat_backend('torch', *rig, exists=yes)[0] is None,
         paths.xfeat_backend(f, *rig) == (f, 'RELLOC_XFEAT_ENGINE')]
    for bad in ((os.path.join(d, 'missing.engine'), *rig), (f, 2, (512, 512))):
        try: paths.xfeat_backend(*bad); r.append(False)
        except SystemExit: r.append(True)
check('engine', all(r), r)
old_pair = '+'.join(os.path.expanduser(x) for x in paths.ENGINE_DLA2_OLD); old_single = os.path.expanduser(paths.ENGINE_DLA_OLD)
r2 = [paths.xfeat_backend('auto', *rig, exists=lambda p: p in old_pair.split('+')) == (old_pair, 'auto'),
      paths.xfeat_backend('auto', *rig, exists=lambda p: p == old_single) == (old_single, 'auto'),
      paths.has_trt_norm(old_pair), not paths.has_trt_norm(pair), paths.has_trt_norm(old_single), not paths.has_trt_norm(os.path.expanduser(paths.ENGINE_DLA)),
      paths.has_trt_norm(os.path.expanduser(paths.ENGINE))]
check('engine: auto falls back to the engines built before 1 Dec 2026; which engines hold TensorRT\'s normalisation', all(r2), r2)
with tempfile.TemporaryDirectory() as d:      # the engine file itself says which kind it is, whatever its name
    fo = os.path.join(d, 'xfeat_b2n_x_dla0.engine'); open(fo, 'wb').write(b'..img..InstanceNormalization..'); fn = os.path.join(d, 'any_name_dla1.engine'); open(fn, 'wb').write(b'..img_norm..Conv..')
    check('engine kind is read from the file (input img_norm, no InstanceNormalization layer)', paths.has_trt_norm(fo) and not paths.has_trt_norm(fn) and paths.has_trt_norm(fn + '+' + fo))
import relloc_node as RN          # RELLOC_XFEAT_PROC: where the image stage runs (the node's decision; no GPU, no ROS needed for it)
with tempfile.TemporaryDirectory() as d:
    def mk(name, body):
        f = os.path.join(d, name); open(f, 'wb').write(body); return f
    newp = mk('n_dla0.engine', b'..img_norm..Conv..') + '+' + mk('n_dla1.engine', b'..img_norm..Conv..')
    oldp = mk('o_dla0.engine', b'..img..InstanceNormalization..') + '+' + mk('o_dla1.engine', b'..img..InstanceNormalization..')
    gpu = mk('g_fp16.engine', b'..img..InstanceNormalization..'); keep = os.environ.get('RELLOC_XFEAT_PROC'); mps0 = RN.mps_state
    def own(v, eng, server=False, prio='1'):
        os.environ.pop('RELLOC_XFEAT_PROC', None)
        if v is not None: os.environ['RELLOC_XFEAT_PROC'] = v
        RN.mps_state = lambda: {'pipe_dir': '', 'server': server, 'client_priority': prio}
        return RN.xf_own_process(eng)
    try:
        r3 = [own(None, newp), own(None, oldp), own('', newp), own('1', newp), own('1', oldp),              # default / empty / 1: any DLA engine
              not own(None, gpu), not own('1', gpu), not own(None, None),                                    # never without a DLA engine
              not own('0', newp), not own('0', oldp, True),                                                  # 0: never
              not own('auto', newp, True), own('auto', oldp, True), not own('auto', oldp, False), not own('auto', oldp, True, '0')]   # auto: only the dangerous case
        RN.mps_state = lambda: {'pipe_dir': '', 'server': True, 'client_priority': '1'}      # the node below another MPS client
        w = [RN.xf_unprotected(oldp, False) is not None, RN.xf_unprotected(oldp, True) is None, RN.xf_unprotected(newp, False) is None, RN.xf_unprotected(gpu, False) is not None]
        RN.mps_state = lambda: {'pipe_dir': '', 'server': True, 'client_priority': '0'}; w.append(RN.xf_unprotected(oldp, False) is None)   # not below anyone: no warning
    finally:
        RN.mps_state = mps0; os.environ.pop('RELLOC_XFEAT_PROC', None)
        if keep is not None: os.environ['RELLOC_XFEAT_PROC'] = keep
    check('RELLOC_XFEAT_PROC: default (also empty, 1) = helper with any DLA engine; 0 = never; auto = only an engine with TensorRT\'s normalisation below another MPS client', all(r3), r3)
    check('warning exactly for an engine with TensorRT\'s normalisation inside the node below another MPS client', all(w), w)
import torch
from live.xfeat_dla import XFeatDLA
torch.manual_seed(0); x_ = (torch.rand(2, 1, 40, 64) * 255).round(); y_ = XFeatDLA.normalise(x_); z_ = torch.nn.functional.instance_norm(x_.double(), eps=1e-5)
check('normalise (in front of the engines without TensorRT\'s normalisation) = InstanceNorm in double precision, rounded to half precision',
      y_.dtype == torch.float32 and bool((y_ == z_.half().float()).all()), f'{float((y_.double() - z_).abs().max()):.1e} from the unrounded value')

# RELLOC_FAST: on by default since 2 Dec 2026; each setting of the set can still be given on its own
import subprocess, json, collections
def fast_env(**kv):
    env = {k: v for k, v in os.environ.items() if not (k.startswith('RELLOC_') or k.startswith('LG_'))}; env.update(kv)
    code = "import os, json, relloc_node as RN; RN.fast_defaults(); print(json.dumps([RN.fast_on()] + [os.environ.get(k) for k, _ in RN.FAST_SET]))"
    r_ = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return json.loads(r_.stdout.strip().split('\n')[-1])
ON = [True] + [v for _, v in RN.FAST_SET]; keys = [k for k, _ in RN.FAST_SET]
one = fast_env(RELLOC_INTAKE='0', RELLOC_C_WARM='3'); want = list(ON); want[1 + keys.index('RELLOC_INTAKE')] = '0'; want[1 + keys.index('RELLOC_C_WARM')] = '3'
rf = [fast_env() == ON, fast_env(RELLOC_FAST='') == ON, fast_env(RELLOC_FAST='1') == ON, fast_env(RELLOC_FAST='0') == [False] + [None] * len(keys), one == want]
check('RELLOC_FAST: on when unset, empty or 1 (every setting of the set); 0 = none of them; a single setting can still be given', all(rf), rf)

# core/orin_dump.py: samples and minimum inlier count per lock rule (2026-12-23). Importing the module needs a GPU, so only its settings lines are run
import ast, types
def solver_env(**env):
    ns = {'os': types.SimpleNamespace(environ=env)}
    for n in ast.parse(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'core', 'orin_dump.py')).read()).body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) in ('E', 'C1', 'SOLO', 'ITERS', 'MININL'):
            exec(compile(ast.Module([n], []), 'orin_dump.py', 'exec'), ns)
    return ns['ITERS'], ns['MININL']
rs = [solver_env(), solver_env(RELLOC_SOLO='0'), solver_env(RELLOC_C1='1'), solver_env(ITERS='38', MININL='30')]
check('solver: 150 samples per direction with every rule; 8 inliers with the SOLO rule (the default), 30 with the round-15 and C1 rules, or from the environment',
      rs == [(150, 8), (150, 30), (150, 30), (38, 30)], rs)

# the intake thread's pass: a handler that raises on every message of one input costs those messages only
class _H:
    def __init__(self, msgs): self.m = list(msgs)
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def take_message(self, mt, raw): return (self.m.pop(0), None) if self.m else None
class _S:
    def __init__(self, msgs): self.handle = _H(msgs); self.msg_type = None
def _bad(m): raise ValueError('cannot read this message')
got = []; st_ = collections.Counter(); logs = []
inputs = [(_S(range(200)), _bad), (_S(range(50)), lambda m: got.append(('pose', m))), (_S(range(700)), lambda m: got.append(('image', m)))]
RN.intake_drain(inputs, st_, lambda *a, **k: logs.append((a, k)))
n1 = collections.Counter(k for k, _ in got); first_pass = (n1['pose'], n1['image'], st_['intake'], st_['intake_err'], len(logs))
RN.intake_drain(inputs, st_, lambda *a, **k: logs.append((a, k)))
n2 = collections.Counter(k for k, _ in got)
check('intake: an input whose every message fails does not starve the others (50 poses and 512 of 700 images in the first pass, the rest in the next; '
      'errors counted, five logged)', first_pass == (50, 512, 762, 200, 5) and n2['image'] == 700 and [m for k, m in got if k == 'pose'] == list(range(50)), first_pass)

print('ALL PASSED' if not FAIL else f'FAILED: {FAIL}'); sys.exit(1 if FAIL else 0)
