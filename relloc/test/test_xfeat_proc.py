#!/usr/bin/env python3
"""CPU tests of the helper-process protocol of live/xfeat_proc.py with a stand-in helper (test/fake_xfeat_helper.py: no GPU, no engines):
python3 test_xfeat_proc.py -> one line per check, exit 1 on a failure. What is checked: the numbers that come back and that they are
copies; an answer that comes late (requests raise meanwhile, then go on); a helper that exits (restart in the background); a start that
fails (tried again after a pause, and again); a stage that raises in the helper (the helper stays); close() (segments given back, no
signal to a helper that lingers, no crash with a request in flight); a first start that fails (no segment left behind); the helper's
own guards (SIGINT ignored, SIGTERM only between two requests, the end when the parent is gone)."""
import os, sys, time, signal, threading, tempfile, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live import xfeat_proc
FAKE = [sys.executable, '-u', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fake_xfeat_helper.py')]
FAIL = []; NC, H, W, TK = 4, 8, 16, 12; rng = np.random.default_rng(3)
def check(name, ok, info=''):
    print(f'{"ok  " if ok else "FAIL"} {name} {info}', flush=True); (None if ok else FAIL.append(name))
def alive(pid):
    try: os.kill(pid, 0)
    except OSError: return False
    try: return open(f'/proc/{pid}/stat').read().split(') ')[1][0] != 'Z'
    except OSError: return False
def make(fake='', timeout=1.0, **kw):
    os.environ['FAKE_XF'] = fake; L = []
    xp = xfeat_proc.XFeatProc('none', NC, H, W, TK, timeout=timeout, log=lambda kind, **k: L.append((kind, k)), cmd=FAKE, device='cpu', **kw)
    return xp, L
def ims(): return [rng.integers(0, 255, (H, W), dtype=np.uint8) for _ in range(NC)]
def good(o, im, seq, top_k=TK):
    ok = len(o) == NC
    for c in range(NC):
        n = min(top_k, 5 + c)
        ok = ok and o[c]['keypoints'].shape == (n, 2) and (o[c]['keypoints'][:, 0] == im[c][0, :n]).all() and (o[c]['keypoints'][:, 1] == seq).all()
        ok = ok and np.allclose(o[c]['scores'].numpy(), im[c][1, :n] / 255.0) and (o[c]['descriptors'].numpy() == im[c][2, :n, None] + np.arange(64, dtype=np.float32)).all()
    return bool(ok)
def err(f):
    try: f(); return None
    except RuntimeError as e: return str(e)
def wait_for(cond, s):
    t = time.monotonic()
    while time.monotonic() - t < s:
        if cond(): return True
        time.sleep(0.05)
    return cond()

# 1. the numbers, and that they are copies
xp, L = make(); a = ims(); o1 = xp.detect(a); b = ims(); o2 = xp.detect(b, top_k=6)
check('answers carry the right numbers for each camera, in order (two requests, two top_k)', good(o1, a, 1) and good(o2, b, 2, 6))
k1 = [o['keypoints'].copy() for o in o1]; xp.kp[:] = -1; xp.ds[:] = -1
check('what detect() returns is a copy of the shared segment', all((o['keypoints'] == k).all() for o, k in zip(o1, k1)) and good(o2, b, 2, 6))
names = (xp.shm_in.name, xp.shm_out.name); pid = xp.p.pid; xp.close()
check('close(): the helper has ended, both segments are gone, a later request raises', not alive(pid) and not any(os.path.exists('/dev/shm/' + n.lstrip('/')) for n in names)
      and 'closed' in (err(lambda: xp.detect(a)) or ''))

# 2. an answer that comes late
xp, L = make('slow=2:1.2', timeout=0.3); a = ims(); xp.detect(a); pid = xp.p.pid; b = ims(); t0 = time.monotonic(); e1 = err(lambda: xp.detect(b)); dt = time.monotonic() - t0
e2 = err(lambda: xp.detect(ims())); time.sleep(1.3); c = ims(); o3 = xp.detect(c)
check('no answer in time: raises after the timeout, the next request raises at once, and after the late answer requests go on (same helper, never signalled)',
      'no answer within' in (e1 or '') and 0.25 < dt < 0.6 and 'still busy' in (e2 or '') and good(o3, c, 3) and xp.p.pid == pid and xp.restarts == 0
      and any(k.get('state') == 'answered late' for _, k in L), f'{e1!r} / {e2!r}')
xp.close()

# 3. a helper that exits: restart in the background
xp, L = make('exit=2'); xp.detect(ims()); pid = xp.p.pid; e1 = err(lambda: xp.detect(ims())); os.environ['FAKE_XF'] = ''
e2 = err(lambda: xp.detect(ims())) if xp.p is None else 'restart was instant'
ok = wait_for(lambda: xp.p is not None, 5.0); c = ims(); o = xp.detect(c) if ok else None
check('the helper exits: that request raises, a new helper is started in the background, requests go on', 'exited' in (e1 or '') and ok and xp.p.pid != pid and good(o, c, 3) and xp.restarts == 1,
      f'{e1!r} / {e2!r}')
xp.close()

# 4. a restart that fails is tried again (after a pause), and again
with tempfile.TemporaryDirectory() as d:
    need = os.path.join(d, 'ok'); open(need, 'w').close()
    xp, L = make(f'exit=1;needs={need}'); os.remove(need); e1 = err(lambda: xp.detect(ims()))
    wait_for(lambda: xp.starting is None, 5.0); n1 = xp.failed_starts; t_next = xp.next_start - time.monotonic()
    e2 = err(lambda: xp.detect(ims())); n2 = xp.failed_starts                 # inside the pause: no new start
    xp.next_start = 0.0; e3 = err(lambda: xp.detect(ims())); wait_for(lambda: xp.starting is None and xp.failed_starts >= 2, 5.0); n3 = xp.failed_starts
    os.environ['FAKE_XF'] = ''; xp.next_start = 0.0; e4 = err(lambda: xp.detect(ims())); ok = wait_for(lambda: xp.p is not None, 5.0); c = ims(); o = xp.detect(c) if ok else None
    check('a restart that fails: requests raise, a new start is tried at a later request after a pause (2 s, then 4 s), and the helper comes back',
          n1 == 1 and 1.0 < t_next <= 2.0 and n2 == 1 and n3 == 2 and 'starting' in (e2 or '') and ok and good(o, c, xp.seq) and xp.failed_starts == 0, f'{n1} {t_next:.1f} {n2} {n3} {e2!r}')
    xp.close()

# 5. the stage raises inside the helper
xp, L = make('raise=2'); xp.detect(ims()); pid = xp.p.pid; e1 = err(lambda: xp.detect(ims())); c = ims(); o = xp.detect(c)
check('the stage raises in the helper: that request raises, the helper stays', 'raised in the helper' in (e1 or '') and xp.p.pid == pid and good(o, c, 3) and xp.restarts == 0, repr(e1))
xp.close()

# 6. close() and a helper that lingers: no signal, it ends by itself
xp, L = make('linger=1.5'); xp.detect(ims()); pid = xp.p.pid; t0 = time.monotonic(); xp.close(wait_s=0.3); dt = time.monotonic() - t0; still = alive(pid)
gone = wait_for(lambda: not alive(pid), 4.0)
check('close() with a helper that does not end at once: returns, the helper is left alone and ends by itself', dt < 1.0 and still and gone
      and any(k.get('state') == 'left running at close' for _, k in L), f'{dt:.2f} s')

# 7. close() with a request in flight (short and long): no crash, the request gets its answer or an error
for name, slow, tmo in (('short', 0.6, 3.0), ('long', 3.0, 5.0)):
    xp, L = make(f'slow=1:{slow}', timeout=tmo); R = {}; a = ims()
    def go():
        try: R['o'] = xp.detect(a)
        except RuntimeError as e: R['e'] = str(e)
    th = threading.Thread(target=go); th.start(); time.sleep(0.2); xp.close(); th.join(8.0)
    check(f'close() while a request is in flight ({name}): no crash; the request ends with its numbers or an error', not th.is_alive() and (good(R['o'], a, 1) if 'o' in R else 'e' in R), str(R.get('e', 'answered')))

# 8. a first start that fails leaves nothing behind
before = set(os.listdir('/dev/shm')); os.environ['FAKE_XF'] = 'needs=/nonexistent/file'; e = None
try: xfeat_proc.XFeatProc('none', NC, H, W, TK, cmd=FAKE, device='cpu')
except RuntimeError as ex: e = str(ex)
check('a first start that fails raises and leaves no shared-memory segment', 'did not start' in (e or '') and set(os.listdir('/dev/shm')) == before, repr(e))

# 9. the helper's own guards
with tempfile.TemporaryDirectory() as d:
    pf = os.path.join(d, 'pid')
    xp, L = make(f'pidfile={pf}'); pid = int(open(pf).read()); os.kill(pid, signal.SIGINT); time.sleep(0.3); c = ims(); o = xp.detect(c)
    ok1 = alive(pid) and good(o, c, 1); os.kill(pid, signal.SIGTERM); ok2 = wait_for(lambda: not alive(pid), 2.0); xp.close()
    check('the helper ignores SIGINT and ends at SIGTERM when it is idle', ok1 and ok2)
    xp, L = make(f'pidfile={pf};slow=1:0.8', timeout=3.0); pid = int(open(pf).read()); R = {}; a = ims()
    th = threading.Thread(target=lambda: R.update(o=xp.detect(a))); th.start(); time.sleep(0.2); os.kill(pid, signal.SIGTERM); th.join(4.0)
    check('SIGTERM in the middle of a request: the request is finished and answered, then the helper ends', 'o' in R and good(R['o'], a, 1) and wait_for(lambda: not alive(pid), 2.0))
    xp.close()
    code = (f"import os, sys, time; sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.abspath(__file__)))!r}); os.environ['FAKE_XF'] = 'pidfile={pf}'\n"
            f"from live import xfeat_proc\nxp = xfeat_proc.XFeatProc('none', {NC}, {H}, {W}, {TK}, cmd={FAKE!r}, device='cpu'); print('up', flush=True); time.sleep(30)\n")
    par = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE); par.stdout.readline(); pid = int(open(pf).read()); par.kill(); par.wait()
    check('the helper ends when its parent is gone (parent killed without closing anything)', wait_for(lambda: not alive(pid), 4.0))
    for n in set(os.listdir('/dev/shm')) - before:                             # the killed parent's two segments (its resource tracker removes them; make sure)
        if n.startswith('psm_'):
            try: os.remove('/dev/shm/' + n)
            except OSError: pass

# 10. the helper's MPS priority: 0 for engines that hold TensorRT's normalisation, the node's own for the others, RELLOC_XFEAT_PROC_PRIO by hand
with tempfile.TemporaryDirectory() as d:
    old = os.path.join(d, 'xfeat_b2_x_dla0_int8.engine'); open(old, 'wb').write(b'..img..InstanceNormalization..'); new = os.path.join(d, 'xfeat_b2n_x_dla0_int8.engine'); open(new, 'wb').write(b'..img_norm..Conv..')
    got = []; keep = {k: os.environ.get(k) for k in ('CUDA_MPS_CLIENT_PRIORITY', 'RELLOC_XFEAT_PROC_PRIO')}
    for spec, node_prio, by_hand in ((old, '1', None), (new, '1', None), (new, '0', None), (new, None, None), (new, '1', '0'), (old, '1', '1')):
        for k, v in (('CUDA_MPS_CLIENT_PRIORITY', node_prio), ('RELLOC_XFEAT_PROC_PRIO', by_hand)):
            if v is None: os.environ.pop(k, None)
            else: os.environ[k] = v
        os.environ['FAKE_XF'] = ''; xp = xfeat_proc.XFeatProc(spec, NC, H, W, TK, cmd=FAKE, device='cpu'); got.append(xp.prio); xp.close()
    for k, v in keep.items():
        if v is None: os.environ.pop(k, None)
        else: os.environ[k] = v
    check('helper priority: engines with the kernel 0; engines without it the node\'s own (1, 0, unset -> 0); RELLOC_XFEAT_PROC_PRIO overrides both', got == ['0', '1', '0', '0', '0', '1'], str(got))

print('ALL PASSED' if not FAIL else f'FAILED: {FAIL}'); sys.exit(1 if FAIL else 0)
