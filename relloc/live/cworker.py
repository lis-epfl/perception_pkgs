#!/usr/bin/env python3
"""The C stage of the pipelined receiver (live/pipe.py) in its own PROCESS: own GIL, own CUDA context (under the MPS server: its own MPS
client, with the node's CUDA_MPS_CLIENT_PRIORITY). Started by pipe.CWorker with one end of a socketpair (argv[1] = fd); it inherits the
node's environment and CPU affinity. Protocol (multiprocessing.connection, pickled):
  init {'prio': stream priority, 'sched_block': bool, 'warm': n}            -> {'ok': True, 'pid', 'thr', 'sched_block', 'warm_ms'} | {'ok': False, 'err'}
       (warm > 0, RELLOC_C_WARM: n synthetic jobs are solved first; warm_ms = their times, or 'failed: ...')
  ('job', rig, fx, A_np, B_np, st, g)                                       -> ('ok', st, wall_s, thread_cpu_s) | ('err', traceback)
  None                                                                      -> exit
A job runs orin_dump.setup_rig(rig, fx) (the peer's test threshold, as node15.solve_pair sets it per peer) and pipe.solve_c on the numpy
parts of both sides; solve_c never reads the GPU descriptor tensors, which stay in the node."""
import os, sys, time, traceback
from multiprocessing.connection import Connection


def main():
    conn = Connection(int(sys.argv[1])); init = conn.recv()
    try:
        try:
            import ctypes; ctypes.CDLL(None).prctl(15, b'rl-cworker', 0, 0, 0)
        except Exception: pass
        here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(here))
        from live import pipe_cuda
        sb = pipe_cuda.sched_block() if init.get('sched_block') else None   # before anything creates the CUDA context (importing orin_dump does)
        from live import paths   # noqa: F401  (core/ and the vendored XFeat on sys.path)
        import torch
        cwd = os.getcwd()
        try:
            from live import pipe as LP   # imports orin_dump, which changes to its own directory
        finally: os.chdir(cwd)
        RX = LP.RX
        stream = torch.cuda.Stream(priority=int(init.get('prio', 0))); torch.cuda.set_stream(stream)
        torch.zeros(1, device='cuda'); torch.cuda.synchronize()
        warm = None
        if int(init.get('warm', 0)) > 0:   # RELLOC_C_WARM: synthetic jobs before the first real one (compiles the fused scoring kernels)
            try: warm = LP.warm_c(int(init['warm']), stream.synchronize); RX.setup_rig()
            except Exception: warm = 'failed: ' + traceback.format_exc()[-800:]
        conn.send({'ok': True, 'pid': os.getpid(), 'thr': RX.THR, 'sched_block': sb, 'warm_ms': warm})
    except Exception:
        conn.send({'ok': False, 'err': traceback.format_exc()[-3000:]}); return
    while True:
        try: msg = conn.recv()
        except EOFError: return
        if msg is None: return
        _, rig, fx, A, B, st, g = msg; t0 = time.perf_counter(); c0 = time.thread_time()
        try:
            RX.setup_rig(rig, fx); st = LP.solve_c(A, B, st, g); stream.synchronize()
            conn.send(('ok', st, time.perf_counter() - t0, time.thread_time() - c0))
        except Exception:
            conn.send(('err', traceback.format_exc()[-3000:]))


if __name__ == '__main__':
    main()
