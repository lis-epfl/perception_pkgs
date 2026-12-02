"""XFeat's image stage (upload, backbone on the DLA, post-processing) in its own process (review24/latency/freeze, 1 Dec 2026).

Why. Beside the flight VIO under MPS, the node runs at MPS client priority 1 (below the VIO's 0) so that its GPU work yields to the VIO.
The DLA engines built before 1 Dec 2026 hold TensorRT's own image normalisation: one GPU kernel whose blocks wait for each other. In a
client that is BELOW another client it can stop the GPU for every client, the VIO included, for good (review24/latency/RESULT.txt
section 9). So, for those engines, the DLA stage moves into this small process, started at MPS client priority 0 with its kernels on
high-priority streams (the GPU's first launch group: nothing is served before them), and the node keeps priority 1 for everything else
(triangulation, matcher, solves: the GPU work that must yield to the VIO). The stage's own GPU work is small.
Engines built without that kernel (scripts/build_xfeat_engine.py --dla, from 1 Dec 2026) do not need this process for that. They run
in it all the same (RELLOC_XFEAT_PROC=1, the default: the arrangement chosen for flight on 1 Dec 2026), at the node's own MPS priority
(nothing to protect): the receiver no longer shares its process with the stage, and the first lock came 0.1 s earlier in the tests
(review24/latency/RESULT.txt 9e). RELLOC_XFEAT_PROC=0 keeps them in the node (live/xfeat_dla.py).
RELLOC_XFEAT_PROC_PRIO sets the helper's priority by hand.

What crosses the process boundary: the four 8-bit images go in through shared memory (4 MB); keypoints, scores and descriptors of
every camera come back through shared memory (about 3 MB). The numbers are the ones live/xfeat_dla.XFeatDLA.detect gives in-process:
the same engines, the same post-processing, exact copies.

Parent:  XP = XFeatProc(engine_spec, ncam, H, W); O = XP.detect(ims)     ims: list of ncam uint8 arrays (H, W)
         O[c] = {'keypoints': float32 array (K, 2) on the host, 'scores': tensor (K,), 'descriptors': tensor (K, 64)} (tensors on the GPU)
Failures (every one of them raises RuntimeError in detect(); the node then skips that camera set, as for an in-process error):
  - no answer within RELLOC_XFEAT_PROC_TIMEOUT s (3): the helper is NOT signalled (an MPS client killed with work on the GPU can take the
    MPS server and every other client with it). Requests raise at once until its late answer has arrived, then go on as before.
  - the stage raised inside the helper (its message is on the node's error output): that camera set is lost, the helper stays.
  - the helper has exited: a new one is started in the background (some seconds; requests raise at once meanwhile). A start that fails
    is tried again at the next request after a pause that doubles from 2 s up to 30 s.
This module never sends a signal to a helper: close() closes its pipe and waits; a helper that is still busy then is left to end by
itself (it ends as soon as it reads the closed pipe, and in any case when the node is gone).
Child:   python3 -u live/xfeat_proc.py --engine SPEC --shm-in NAME --shm-out NAME --ncam 4 --h 800 --w 1280 --topk 3000
         It ignores SIGINT (a service stop or Ctrl-C reaches the whole process group: the node stops and closes the pipe) and ends at
         SIGTERM only between two requests.
"""
import os, sys, time, struct, subprocess, threading, signal, select
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
REQ = struct.Struct('<IIf')            # sequence number, top_k, threshold
ANS = struct.Struct('<II')             # sequence number, 1 = done / 0 = the stage raised
DESC = 64


def _layout(ncam, top_k):
    """offsets in the output segment: counts (ncam int32), keypoints (ncam, top_k, 2) f4, scores (ncam, top_k) f4, descriptors (ncam, top_k, 64) f4"""
    o_kp = 64; o_sc = o_kp + ncam * top_k * 2 * 4; o_ds = o_sc + ncam * top_k * 4; size = o_ds + ncam * top_k * DESC * 4
    return o_kp, o_sc, o_ds, size


class XFeatProc:
    def __init__(self, engine_spec, ncam=4, H=800, W=1280, top_k=3000, prio=None, timeout=None, log=None, cmd=None, device='cuda'):
        """cmd / device: for test/test_xfeat_proc.py (a stand-in helper on the CPU); leave them alone otherwise."""
        from multiprocessing import shared_memory
        self.spec, self.ncam, self.H, self.W, self.top_k = engine_spec, int(ncam), int(H), int(W), int(top_k)
        if prio is None: prio = os.environ.get('RELLOC_XFEAT_PROC_PRIO', '').strip() or None
        if prio is None:        # 0 (above every other client) only for engines that hold TensorRT's waiting kernel; else the node's own priority
            from live import paths
            prio = '0' if paths.has_trt_norm(engine_spec) else (os.environ.get('CUDA_MPS_CLIENT_PRIORITY', '').strip() or '0')
        self.prio = str(prio)
        self.timeout = float(os.environ.get('RELLOC_XFEAT_PROC_TIMEOUT', '3.0') if timeout is None else timeout)
        self.start_timeout = float(os.environ.get('RELLOC_XFEAT_PROC_START_TIMEOUT', '300'))     # the first start only (the node waits for it)
        self.log = log or (lambda *a, **k: None); self.cmd = cmd; self.dev = device
        self.o_kp, self.o_sc, self.o_ds, size = _layout(self.ncam, self.top_k)
        self.shm_in = shared_memory.SharedMemory(create=True, size=self.ncam * self.H * self.W)
        self.shm_out = shared_memory.SharedMemory(create=True, size=size)
        self.vin = np.ndarray((self.ncam, self.H, self.W), np.uint8, buffer=self.shm_in.buf)
        self.cnt = np.ndarray((self.ncam,), np.int32, buffer=self.shm_out.buf)
        self.kp = np.ndarray((self.ncam, self.top_k, 2), np.float32, buffer=self.shm_out.buf, offset=self.o_kp)
        self.sc = np.ndarray((self.ncam, self.top_k), np.float32, buffer=self.shm_out.buf, offset=self.o_sc)
        self.ds = np.ndarray((self.ncam, self.top_k, DESC), np.float32, buffer=self.shm_out.buf, offset=self.o_ds)
        self.lock = threading.Lock()       # guards p, starting, closed, busy (detect() runs in the node's sender thread, close() in its main thread)
        self.seq = 0; self.p = None; self.starting = None; self.closed = False; self.busy = False; self.late = None; self.rbuf = b''
        self.restarts = 0; self.failed_starts = 0; self.next_start = 0.0; self.gone = []
        try: self._start(wait=True)
        except BaseException:
            self.close(); raise            # no helper: the two segments must not stay behind

    # ---- the helper process
    def _spawn(self, limit):
        env = dict(os.environ); env['CUDA_MPS_CLIENT_PRIORITY'] = self.prio; env['PYTHONUNBUFFERED'] = '1'
        cmd = list(self.cmd) if self.cmd else [sys.executable, '-u', os.path.abspath(__file__)]
        cmd += ['--engine', self.spec, '--shm-in', self.shm_in.name, '--shm-out', self.shm_out.name,
                '--ncam', str(self.ncam), '--h', str(self.H), '--w', str(self.W), '--topk', str(self.top_k)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0)
        t0 = time.monotonic(); line = b''; said = 0.0; fd = p.stdout.fileno(); why = None
        while not line.endswith(b'\n'):                 # 'READY <pid> ...' after the engines are loaded and warmed up
            w = time.monotonic() - t0
            if limit is not None and w > limit: why = f'not ready after {limit:g} s'; break
            if w - said >= 60: said = w; self.log('xfeat_proc', state='starting', pid=p.pid, waited_s=round(w))
            r, _, _ = select.select([fd], [], [], 0.5)
            if not r: continue
            c = os.read(fd, 256)
            if not c: why = f'ended at its start (rc {p.poll()}): {line[:200]!r}'; break
            line += c
        if why is None and not line.startswith(b'READY'): why = f'unexpected first line {line[:200]!r}'
        if why is not None:
            self._retire(p)                             # pipe closed, no signal: it ends by itself if it has not already
            raise RuntimeError(f'XFeat helper did not start: {why}')
        return p, line.decode(errors='replace').strip()

    def _retire(self, p):
        """a helper that is no longer used: close its pipe (it ends at the next read; a dead one is reaped) and remember it. No signal."""
        try: p.stdin.close()
        except Exception: pass
        try: p.wait(timeout=0.5)
        except Exception: pass
        self.gone = [q for q in self.gone if q.poll() is None]
        if p.poll() is None: self.gone.append(p)
        else:
            try: p.stdout.close()
            except Exception: pass

    def _start(self, wait):
        def run():
            try:
                p, line = self._spawn(self.start_timeout if wait else None)
                with self.lock:
                    keep = not self.closed
                    if keep: self.p = p; self.failed_starts = 0
                if not keep: self._retire(p); return                       # closed while it was starting
                self.log('xfeat_proc', state='ready', pid=p.pid, prio=self.prio, restarts=self.restarts, info=line)
            except Exception as ex:
                with self.lock: self.failed_starts += 1; self.next_start = time.monotonic() + min(30.0, 2.0 ** self.failed_starts)
                self.log('error', where='xfeat_proc_start', err=repr(ex), failed_starts=self.failed_starts)
                if wait: raise
            finally:
                with self.lock: self.starting = None
        if wait: run(); return
        t = threading.Thread(target=run, daemon=True, name='rl-xfproc-start')
        with self.lock:
            if self.starting is not None or self.closed or self.p is not None: return
            self.starting = t
        t.start()

    def _restart_if_due(self):
        with self.lock: due = self.p is None and self.starting is None and not self.closed and time.monotonic() >= self.next_start
        if due: self._start(wait=False)

    def _drop(self, why):
        """the helper has exited (or its pipe is broken): reap it and start a new one in the background. A helper that is alive is never
        signalled here (see the module text)."""
        with self.lock: p, self.p = self.p, None
        if p is not None: self._retire(p)
        self.late = None; self.rbuf = b''; self.restarts += 1; self.log('error', where='xfeat_proc', err=why, restarts=self.restarts)
        self._restart_if_due()

    def _read(self, p, n, deadline):
        """n bytes of the helper's answers: the bytes, None = not there by the deadline (what has come stays buffered), b'' = it has exited"""
        fd = p.stdout.fileno()
        while len(self.rbuf) < n:
            dt = deadline - time.monotonic()
            if dt <= 0: return None
            r, _, _ = select.select([fd], [], [], min(dt, 0.25))
            if not r:
                if p.poll() is not None: return b''
                continue
            c = os.read(fd, 4096)
            if not c: return b''
            self.rbuf += c
        a, self.rbuf = self.rbuf[:n], self.rbuf[n:]
        return a

    # ---- one camera set
    def detect(self, ims, top_k=None, thr=0.05):
        top_k = self.top_k if top_k is None else int(top_k)
        assert top_k <= self.top_k and len(ims) == self.ncam
        with self.lock:
            if self.closed: raise RuntimeError('XFeat helper is closed')
            p = self.p; self.busy = True       # close() does not unmap the segments while this is set
        try:
            if p is None:
                self._restart_if_due(); raise RuntimeError('XFeat helper is starting')
            return self._request(p, ims, top_k, thr)
        finally: self.busy = False

    def _request(self, p, ims, top_k, thr):
        import torch
        if self.late is not None:                              # an earlier request was not answered in time: has its answer arrived meanwhile?
            a = self._read(p, ANS.size, time.monotonic() + 0.001)
            if a == b'': self._drop(f'helper exited (rc {p.poll()})'); raise RuntimeError('XFeat helper exited')
            if a is None or ANS.unpack(a)[0] != self.late[0]: raise RuntimeError(f'XFeat helper still busy with a request sent {time.monotonic() - self.late[1]:.1f} s ago')
            self.log('xfeat_proc', state='answered late', after_s=round(time.monotonic() - self.late[1], 2)); self.late = None
        for c, im in enumerate(ims): np.copyto(self.vin[c], im)
        self.seq = (self.seq + 1) & 0xffffffff; t0 = time.monotonic()
        try: os.write(p.stdin.fileno(), REQ.pack(self.seq, top_k, float(thr)))
        except (OSError, ValueError) as ex: self._drop(f'write: {ex!r}'); raise RuntimeError('XFeat helper is gone') from ex
        while True:
            a = self._read(p, ANS.size, t0 + self.timeout)
            if a is None:
                self.late = (self.seq, t0); self.log('error', where='xfeat_proc', err=f'no answer within {self.timeout:g} s (helper alive: {p.poll() is None})')
                raise RuntimeError(f'XFeat helper: no answer within {self.timeout:g} s')
            if a == b'': self._drop(f'helper exited (rc {p.poll()})'); raise RuntimeError('XFeat helper exited')
            seq, ok = ANS.unpack(a)
            if seq == self.seq: break
            self.log('error', where='xfeat_proc', err=f'answer {seq} while waiting for {self.seq}: skipped')    # not possible in this protocol
        if ok != 1: raise RuntimeError("XFeat helper: the stage raised in the helper (its message is on the node's error output)")
        n = [int(v) for v in self.cnt]; out = []
        if not all(0 <= v <= self.top_k for v in n): raise RuntimeError(f'XFeat helper: keypoint counts {n}')
        ds = torch.from_numpy(np.concatenate([self.ds[c, :n[c]] for c in range(self.ncam)], 0)).to(self.dev)      # one upload (copies out of the segment)
        sc = torch.from_numpy(np.concatenate([self.sc[c, :n[c]] for c in range(self.ncam)], 0)).to(self.dev); b = 0
        for c in range(self.ncam):
            out.append({'keypoints': self.kp[c, :n[c]].copy(), 'scores': sc[b:b + n[c]], 'descriptors': ds[b:b + n[c]]}); b += n[c]
        return out

    def close(self, wait_s=5.0):
        """the node stops: close the helper's pipe (it ends at its next read) and give the two segments back. No signal is sent: a helper
        that has not ended after wait_s is left to end by itself (it also ends when the node is gone)."""
        with self.lock:
            if self.closed: return
            self.closed = True; p, self.p = self.p, None
        t_end = time.monotonic() + 2.0
        while self.busy and time.monotonic() < t_end: time.sleep(0.02)        # a request in flight still reads the segments
        if p is not None:
            try: p.stdin.close()
            except Exception: pass
            try: p.wait(timeout=wait_s)
            except Exception: self.log('xfeat_proc', state='left running at close', pid=p.pid)
        unmap = not self.busy
        if unmap: self.vin = self.cnt = self.kp = self.sc = self.ds = None     # the views first: an unmapped segment behind a live view is a crash
        for s in (self.shm_in, self.shm_out):
            if unmap:
                try: s.close()
                except Exception: pass
            try: s.unlink()                                                    # the name goes now; a mapping still in use goes with its process
            except Exception: pass


def _child_guards():
    """what every helper sets up first: SIGINT ignored (it goes to the whole process group: the node stops and closes the pipe), SIGTERM
    honoured only between two requests (never in the middle of GPU work), and an end when the node is gone. Returns the state the
    request loop keeps: busy = GPU work in progress (loading and warming up included), stop = SIGTERM seen."""
    st = {'busy': True, 'stop': False}
    def _term(sig, frm):
        st['stop'] = True
        if not st['busy']: os._exit(0)
    signal.signal(signal.SIGTERM, _term); signal.signal(signal.SIGINT, signal.SIG_IGN)
    ppid = os.getppid()
    def _watch_parent():                                               # the helper never outlives the node (also when it is busy and not reading its pipe)
        while True:
            time.sleep(1.0)
            if os.getppid() != ppid: os._exit(0)
    threading.Thread(target=_watch_parent, daemon=True).start()
    return st


def _child():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--engine', required=True); ap.add_argument('--shm-in', required=True); ap.add_argument('--shm-out', required=True)
    ap.add_argument('--ncam', type=int, default=4); ap.add_argument('--h', type=int, default=800); ap.add_argument('--w', type=int, default=1280); ap.add_argument('--topk', type=int, default=3000)
    A = ap.parse_args()
    st = _child_guards()
    out_fd = os.dup(1); os.dup2(2, 1)                                  # answers on the original stdout; anything a library prints goes to stderr
    from multiprocessing import shared_memory, resource_tracker
    si = shared_memory.SharedMemory(name=A.shm_in); so = shared_memory.SharedMemory(name=A.shm_out)
    for s in (si, so):                                                 # the parent owns the segments (Python < 3.13 would unlink them when this process ends)
        try: resource_tracker.unregister(s._name, 'shared_memory')
        except Exception: pass
    o_kp, o_sc, o_ds, size = _layout(A.ncam, A.topk)
    vin = np.ndarray((A.ncam, A.h, A.w), np.uint8, buffer=si.buf); cnt = np.ndarray((A.ncam,), np.int32, buffer=so.buf)
    kp = np.ndarray((A.ncam, A.topk, 2), np.float32, buffer=so.buf, offset=o_kp); sc = np.ndarray((A.ncam, A.topk), np.float32, buffer=so.buf, offset=o_sc)
    ds = np.ndarray((A.ncam, A.topk, DESC), np.float32, buffer=so.buf, offset=o_ds)
    code = os.path.dirname(_HERE); sys.path.insert(0, code)
    import torch
    from live import paths                                             # puts core/ and the vendored XFeat on the module path
    from modules.xfeat import XFeat
    from live import xfeat_dla
    dev = 'cuda'; xf = XFeat(top_k=A.topk); xf.dev = dev
    XT = xfeat_dla.XFeatDLA(xf, paths.engine_parts(A.engine))
    # stream priorities inside this process (RELLOC_XFEAT_PROC_STREAMS). The engines' GPU layers hold the kernel whose blocks wait for each
    # other; it must be in the GPU's first launch group (client priority 0 + a high-priority stream), so that nothing can be served before
    # its remaining blocks. high: everything of the stage there. engines: only the engines; the upload and the post-processing (ordinary
    # kernels) on a default-priority stream, the VIO's own level. default: everything at the default priority (for tests only).
    sm = os.environ.get('RELLOC_XFEAT_PROC_STREAMS', 'high').strip().lower()
    if sm == 'default' and XT.S is not None: XT.S = [torch.cuda.Stream() for _ in XT.E]
    hi = sm == 'high' or (sm == 'engines' and XT.S is None)
    hs = torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1]) if hi else torch.cuda.Stream()

    @torch.inference_mode()
    def run(top_k, thr):
        with torch.cuda.stream(hs):
            x = torch.from_numpy(vin).to(dev).float()[:, None]         # 8-bit upload (4 MB), converted on the GPU: the same values as a float upload
            O = XT.detect(x, top_k=top_k, thr=thr)
            for c, o in enumerate(O):
                k = o['keypoints'].cpu().numpy(); n = len(k); cnt[c] = n
                kp[c, :n] = k; sc[c, :n] = o['scores'].cpu().numpy(); ds[c, :n] = o['descriptors'].cpu().numpy()
        hs.synchronize()

    rng = np.random.default_rng(0); keep = vin.copy(); vin[:] = rng.integers(0, 255, vin.shape, dtype=np.uint8)
    for _ in range(3): run(A.topk, 0.05)
    vin[:] = keep
    os.write(out_fd, f"READY {os.getpid()} prio={os.environ.get('CUDA_MPS_CLIENT_PRIORITY', '')} engines={len(XT.E)} streams={sm}\n".encode())
    while True:
        st['busy'] = False
        if st['stop']: os._exit(0)
        b = b''
        while len(b) < REQ.size:
            c = os.read(0, REQ.size - len(b))
            if not c: os._exit(0)                                      # the node closed the pipe (or died)
            b += c
        st['busy'] = True
        seq, top_k, thr = REQ.unpack(b); ok = 1
        try: run(int(top_k), float(thr))
        except Exception as ex:
            ok = 0; print(f'[xfeat_proc] error: {ex!r}', file=sys.stderr, flush=True)
        os.write(out_fd, ANS.pack(seq, ok))


if __name__ == '__main__':
    _child()
