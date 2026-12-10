"""The pipelined receiver (review24 GL "C1P", measured on the Orin NX beside the flight VIO: relloc2/review24/explain/relloc_explained.txt
7.34 K-L, GL/orin/pipe and GL/orin/zse). One solve = orin_dump.solve split in three stages that run on their own threads, each on its own
CUDA stream, so that up to RELLOC_NFLIGHT (default 3) requests are in flight at once:
  P  the solve's inputs: the own keyframe's side A (node15.peer_side on the own packet, built once per own keyframe and cached) and the
     received keyframe's side B (node15.peer_side on the decoded keyframe)                                                  [GPU, small]
  G  solve_g: prefilter, camera-pair selection, LighterGlue on the selected pairs (CUDA graph)                                [GPU]
  C  solve_c: correspondences, RANSAC with the 4-DoF fit, sigma, 6-DoF refinement                                             [mostly CPU]
     in a worker PROCESS (live/cworker.py: own GIL, own CUDA context = its own MPS client) unless RELLOC_C_PROC=0.
solve_g and solve_c are orin_dump.solve line for line (copied unchanged from GL orin_dump_pipe.py / orin_dump_zse.py, whose gate
gate_pipe.py / gate_zse.py found every output field of 1,641 requests identical to orin_dump.solve). The node feeds the results to the lock
rule in the order the requests were popped (the C stage takes them in that order), as the serial loop did.
Module state of orin_dump: DIRSEL must be B (the deployed value: no per-solve direction state), PROFILE_SOLVE off; the test threshold is
set per job in the C stage (orin_dump.setup_rig(rig, fx), as node15.solve_pair does per peer) and nothing else reads it."""
import os, time, threading, queue, collections, traceback
import numpy as np, torch
import orin_dump as RX
S = RX.S
perf = time.perf_counter


def solve_g(A, B):
    st = {'pf_max': 0, 'pf_sum4': 0, 'npairs': 0, 'corr_n': 0, 'ninl': 0, 'ninl_raw': 0, 'amb': np.nan, 'sy': np.nan, 'st': np.nan, 'spread': np.nan, 'ok': 0, 'v': None}
    if RX.DIRSEL == 'auto':
        if RX.DIRSEL_WIN > 1 and RX._CUR[0] is not None: sa, sb = RX._share_roll('A', RX._CUR[0][0]), RX._share_roll('B', RX._CUR[0][1])
        else: sa, sb = RX._share3d(A), RX._share3d(B)
        RX._DIR[0] = 'A' if sb < RX.DIRSEL_R * sa else 'B'; st['dir'] = RX._DIR[0]; st['s3A'] = sa; st['s3B'] = sb
    if RX.DIRSEL == 'health':
        if RX._HLT[0] is not None or RX._HLT[1] is not None: ha, hb = RX._HLT
        elif RX._HL and RX._CUR[0] is not None: ha = float(RX._HL['A'][RX._CUR[0][0]]); hb = float(RX._HL['B'][RX._CUR[0][1]])
        else: ha = hb = np.nan
        RX._DIR[0] = 'A' if RX.use_receiver_depth(ha, hb) else 'B'; st['dir'] = RX._DIR[0]; st['s3A'] = np.nan if ha is None else ha; st['s3B'] = np.nan if hb is None else hb
    if not A or not B: return st, None
    cnt = RX.prefilter_counts(A, B); top = sorted(cnt.values(), reverse=True); st['pf_max'] = int(top[0]); st['pf_sum4'] = int(sum(top[:4]))
    sel = RX.select_pairs(cnt); st['npairs'] = len(sel)
    if not sel: return st, None
    IDX, CONF = RX.G.match_many([(A[ca]['dic'], B[cb]['dic']) for ca, cb in sel], min_conf=RX.MINCONF, return_conf=True)
    return st, (sel, IDX, CONF)


def solve_c(A, B, st, g):
    if g is None: return st
    sel, IDX, CONF = g
    L = [[] for _ in range(8)]; Wc = []; QA = []; QB = []; IA = []; IB = []
    for (ca, cb), idx, cf in zip(sel, IDX, CONF):
        if len(idx) == 0: continue
        ia, ib = idx[:, 0], idx[:, 1]
        okr = np.isfinite(A[ca]['d'][ia]).all(1) & np.isfinite(B[cb]['d'][ib]).all(1)
        if not okr.all(): ia, ib, cf = ia[okr], ib[okr], np.asarray(cf)[okr]
        if len(ia) == 0: continue
        Wc.append(cf); QA.append(A[ca]['q'][ia]); QB.append(B[cb]['q'][ib])
        if RX.C1: IA.append(np.asarray(ia)); IB.append(np.asarray(ib))
        for l, x in zip(L, (np.repeat(A[ca]['c'][None], len(ia), 0), A[ca]['d'][ia], A[ca]['X'][ia], np.repeat(B[cb]['c'][None], len(ib), 0), B[cb]['d'][ib], B[cb]['X'][ib], np.full(len(ia), ca), np.full(len(ib), cb))): l.append(x)
    if not L[0]: return st
    corr = S.Corr(*[np.concatenate(x) for x in L]); st['corr_n'] = int(corr.n)
    cap = {} if RX.C1 else None
    r = RX.ransac_amb(corr, np.concatenate(Wc), cap)
    if RX.C1: RX.c1_extras(st, corr, Wc, IA, IB, A, B, cap)
    if r is None: return st
    st['ninl_raw'] = r['ninl_raw']; st['amb'] = r['amb']; st.update(r.get('amb_x', {}))
    THR = RX.THR
    if RX.WQ < 1.0 and r['ninl'] >= 8 and RX.REFINE_Q:
        qA = np.concatenate(QA); qB = np.concatenate(QB); r['v'] = RX.refine_gn_q(corr, r['v'], r['inl'], THR, qA, qB); r['inl'] = corr.residuals(r['v']) < THR; r['ninl'] = int(r['inl'].sum())
    st['ninl'] = r['ninl']; st['v'] = r['v']; st['x6'] = None
    if r['ninl'] < RX.MININL: return st
    sy, s_t, sp = S.solution_sigma_fast(corr, r['v'], r['inl']); st.update(sy=float(sy), st=float(s_t), spread=float(sp), ok=1)
    if RX.REFINE6:
        qA = np.concatenate(QA); qB = np.concatenate(QB); st['x6'] = RX.refine6(corr, r['v'], r['inl'], THR, qA, qB, iters=RX.REF6_IT)
        for _ in range(RX.LO6):
            inl6 = RX.res6_all(corr, st['x6']) < THR
            if inl6.sum() < 8: break
            st['x6'] = RX.refine6(corr, r['v'], inl6, THR, qA, qB, x0=st['x6'], iters=RX.LO6_IT); st['ninl6'] = int(inl6.sum())
        st['sy6'], st['st6'] = RX.sigma6(); inlf = RX.res6_all(corr, st['x6']) < THR; st['lsr'], st['lsr_mad'], st['nboth'] = RX.depth_ratio(corr, st['x6'], inlf)
        if RX.C1: RX.c1_cf(st, Wc, inlf, r['inl'])
    elif RX.C1: RX.c1_cf(st, Wc, r['inl'])
    return st


def solve_serial(A, B):
    st, g = solve_g(A, B); return solve_c(A, B, st, g)


from .pipe_synth import synth_job   # noqa: E402,F401  (numpy only: tests import it without a GPU)


def warm_c(n=6, sync=None):
    """run n synthetic C-stage jobs of different sizes (the fused TorchScript scoring kernels compile on their first calls: two static
    shapes, then the dynamic-shape kernel; with this the first real solves do not pay for it). Returns the ms of each call."""
    out = []
    for k in range(n):
        A, B, st, g = synth_job(seed=1000 + k, n_pair=(60, 170, 290, 110, 230, 350)[k % 6], pairs=((0, 0), (0, 1), (1, 1), (2, 2), (3, 3), (2, 3))[:(6, 5, 6, 4, 6, 3)[k % 6]])
        t0 = perf(); RX.setup_rig(None, None); st = solve_c(A, B, st, g)
        if sync is not None: sync()
        out.append(round(1e3 * (perf() - t0), 1)); assert st.get('ok') == 1 and st['ninl'] > 0.5 * st['corr_n'], ('warm-up job did not solve', {k_: st.get(k_) for k_ in ('ok', 'ninl', 'corr_n')})
    return out


NP_KEYS = ('c', 'd', 'X', 'q')
def side_np(Side, cams):
    """the numpy part of a side (what solve_c reads) for the cameras in cams (+ the C1 repeated flags 'rep' where the side has them)."""
    return {c: {k: Side[c][k] for k in NP_KEYS + (('rep',) if 'rep' in Side[c] else ())} for c in cams}


from .pipe_cuda import sched_block   # noqa: E402,F401


def _name(nm):
    try:
        import ctypes; ctypes.CDLL(None).prctl(15, nm.encode()[:15], 0, 0, 0)
    except Exception: pass


class CWorker:
    """client side of live/cworker.py (one process). call(rig, fx, A_np, B_np, st, g) -> ('ok', st, wall_s, cpu_s) | ('err', traceback).
    Blocks in recv (GIL released)."""
    def __init__(self, prio):
        import socket, subprocess, sys as _s
        from multiprocessing.connection import Connection
        a, b = socket.socketpair()
        here = os.path.dirname(os.path.abspath(__file__))
        self.p = subprocess.Popen([_s.executable, '-u', os.path.join(here, 'cworker.py'), str(b.fileno())], pass_fds=(b.fileno(),), env=dict(os.environ))
        b.close(); self.conn = Connection(os.dup(a.fileno())); a.close(); self.lock = threading.Lock()
        self.conn.send({'prio': prio, 'sched_block': os.environ.get('RELLOC_SCHED_BLOCK', '1') == '1', 'warm': int(os.environ.get('RELLOC_C_WARM', '0'))}); self.hello = self.conn.recv()
        if not self.hello.get('ok'): raise RuntimeError('relloc C worker: ' + str(self.hello.get('err', self.hello))[-2000:])
    def call(self, rig, fx, A_np, B_np, st, g):
        with self.lock:
            self.conn.send(('job', rig, fx, A_np, B_np, st, g)); return self.conn.recv()
    def alive(self): return self.p.poll() is None
    def close(self):
        try: self.conn.send(None); self.p.wait(10)
        except Exception: pass
        if self.p.poll() is None: self.p.kill()


class LivePipe:
    """P -> G -> C stage threads (one each), per-stream syncs only, FIFO. A job is a dict with 'mk' (callable on the P thread returning
    (t_i, pose_i, A, B)), 'rig', 'fx'; the result fields are 'st' (orin_dump.solve's dict), 't_i', 'pose_i', the stage stamps s0 / p1 / g1 /
    c0 / c1 (perf_counter) and 'err' on failure. Completed jobs are appended to .done in submission order."""
    def __init__(self, prio=-1, cproc=True, check=False):
        # check (RELLOC_PIPE_CHECK=1, a test mode; needs RELLOC_NFLIGHT=1 so that the G thread is idle meanwhile): after each solve the C
        # thread also runs orin_dump.solve on the same inputs (the serial receiver's call, same matcher object) and compares every field
        self.check = bool(check); self.n_check = 0; self.n_diff = 0
        assert RX.DIRSEL == 'B', 'pipelined receiver: DIRSEL must be B (auto / health keep per-solve module state)'
        assert not RX.PROF, 'pipelined receiver: PROFILE_SOLVE writes shared module state'
        lo, hi = torch.cuda.Stream.priority_range(); self.prio = int(min(max(prio, hi), lo))   # lo = lowest (0), hi = highest (< 0)
        self.sP = torch.cuda.Stream(priority=self.prio); self.sG = torch.cuda.Stream(priority=self.prio); self.sC = torch.cuda.Stream(priority=self.prio)
        self.pq = queue.Queue(); self.gq = queue.Queue(); self.cq = queue.Queue(); self.done = collections.deque(); self.ev = threading.Event()
        self.n_sub = 0; self.n_ppass = 0; self.n_done = 0; self.errors = collections.deque(maxlen=20)
        self.cw = CWorker(self.prio) if cproc else None
        self.th = [threading.Thread(target=f, name=n, daemon=True) for f, n in ((self._p, 'relloc-solve-P'), (self._g, 'relloc-solve-G'), (self._c, 'relloc-solve-C'))]
        for t_ in self.th: t_.start()

    def first_free(self): return self.n_sub == self.n_ppass   # the P stage holds no job (GL PRE_STAGE: pop the next request only then)
    def in_flight(self): return self.n_sub - self.n_done
    def submit(self, job): job['seq'] = self.n_sub; self.n_sub += 1; self.pq.put(job)

    def _fail(self, job):
        job['err'] = traceback.format_exc()[-3000:]; self.errors.append(job['err'])

    def _p(self):
        _name('rl-P'); torch.cuda.set_stream(self.sP)
        while True:
            job = self.pq.get()
            if job is None: self.gq.put(None); return
            job['s0'] = perf(); c0 = time.thread_time()
            try:
                job['t_i'], job['pose_i'], job['A'], job['B'] = job.pop('mk')(); self.sP.synchronize()
            except Exception: self._fail(job)
            job['p1'] = perf(); job['cpu_p'] = time.thread_time() - c0; self.n_ppass += 1; self.gq.put(job); self.ev.set()

    def _g(self):
        _name('rl-G'); torch.cuda.set_stream(self.sG)
        while True:
            job = self.gq.get()
            if job is None: self.cq.put(None); return
            c0 = time.thread_time()
            if 'err' not in job:
                try:
                    job['st'], job['g'] = solve_g(job['A'], job['B']); self.sG.synchronize()
                except Exception: self._fail(job)
            job['g1'] = perf(); job['cpu_g'] = time.thread_time() - c0; self.cq.put(job)

    def _c(self):
        _name('rl-C'); torch.cuda.set_stream(self.sC)
        while True:
            job = self.cq.get()
            if job is None:
                if self.cw is not None: self.cw.close()
                return
            job['c0'] = perf(); c0 = time.thread_time()
            if 'err' not in job:
                try:
                    A, B, st, g = job['A'], job['B'], job['st'], job['g']
                    if g is not None:
                        if self.cw is not None:
                            cams = sorted({ca for ca, _ in g[0]}), sorted({cb for _, cb in g[0]})
                            r = self.cw.call(job['rig'], job['fx'], side_np(A, cams[0]), side_np(B, cams[1]), st, g)
                            if r[0] != 'ok': raise RuntimeError('C worker: ' + str(r[1])[-1500:])
                            job['st'], job['cw'], job['cpu_w'] = r[1], r[2], r[3]
                        else:
                            RX.setup_rig(job['rig'], job['fx'])
                            job['st'] = solve_c(A, B, st, g); self.sC.synchronize()
                except Exception: self._fail(job)
            if self.check and 'err' not in job:
                try: job['check'] = self._check(job)
                except Exception: job['check'] = {'error': traceback.format_exc()[-1500:]}
            job['A'] = job['B'] = job['g'] = None; job['c1'] = perf(); job['cpu_c'] = time.thread_time() - c0
            self.done.append(job); self.n_done += 1; self.ev.set()   # append before counting: in_flight() == 0 means every job is in .done

    def _check(self, job):
        """orin_dump.solve(A, B) at the job's threshold, field by field against the pipelined result (NaN == NaN, arrays exactly)."""
        RX.setup_rig(job['rig'], job['fx']); ref = RX.solve(job['A'], job['B']); self.sC.synchronize(); got = job['st']; diff = []
        for k in sorted(set(ref) | set(got)):
            a, b = ref.get(k, '<absent>'), got.get(k, '<absent>')
            if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
                same = isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
            elif isinstance(a, float) and isinstance(b, float): same = (a == b) or (np.isnan(a) and np.isnan(b))
            else:
                try: same = bool(a == b)
                except Exception: same = False
            if not same: diff.append(k)
        self.n_check += 1; self.n_diff += int(bool(diff))
        return {'same': not diff, 'fields': len(set(ref) | set(got)), 'diff': diff[:10]}

    def close(self, timeout=5.0):
        self.pq.put(None)
        for t_ in self.th: t_.join(timeout)
        if self.cw is not None and self.cw.alive(): self.cw.close()
