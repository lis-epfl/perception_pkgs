"""CUDA host-wait mode for the relloc processes, set BEFORE a process creates its CUDA context (no torch import here; review24 GL
zse_cuda.py). sched_block(): CU_CTX_SCHED_BLOCKING_SYNC (4) on the primary context of device 0: a host thread that waits for the GPU
(stream / event / device synchronise, blocking copies) sleeps instead of spinning on a core. Timing only: no kernel or result changes."""
import ctypes


def sched_block(flag=4):
    try:
        cu = ctypes.CDLL('libcuda.so.1'); d = ctypes.c_int(); fl = ctypes.c_uint(); act = ctypes.c_int()
        r = [cu.cuInit(0), cu.cuDeviceGet(ctypes.byref(d), 0), cu.cuDevicePrimaryCtxSetFlags(d, flag), cu.cuDevicePrimaryCtxGetState(d, ctypes.byref(fl), ctypes.byref(act))]
        return {'rc': r, 'flags': fl.value, 'active': act.value}
    except Exception as ex:
        return {'error': repr(ex)}
