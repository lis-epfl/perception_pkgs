"""XFeat with its backbone on a DLA (review24 GL "DLA setup", relloc_explained.txt 7.35 G): the TensorRT engine from
scripts/build_xfeat_engine.py --dla (INT8 on DLA core 0; the layers the DLA cannot run, the first and last ones, fall back to the GPU) and
the original post-processing in torch (core/xfeat_trt.XFeatTRT.post, unchanged). detect(x) returns what XFeatTRT.detect returns.
How the host waits (GL A2r XF_WAIT=evpoll): after the engine is queued the host polls a CUDA event (1-ms sleeps) and queues the
post-processing only once the backbone is done. A stream sync or a GPU-side wait during a DLA task keeps the GPU's load counter busy
(~55 % in GL A2r) and holds the stream; the poll leaves the GPU free for the VIO and the receiver meanwhile. Results do not depend on it."""
import os, sys, time
import torch
_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.join(os.path.dirname(_HERE), 'core') not in sys.path: sys.path.insert(0, os.path.join(os.path.dirname(_HERE), 'core'))


class DLAEngine:
    """core/lg_trt.TRTEngine with the DLA core set on the runtime before deserialisation (GL tx_stack.TRTE); the inputs of the last call
    are kept until the next one (the DLA reads them asynchronously)."""
    def __init__(self, path, core=0):
        import tensorrt as trt
        self.trt = trt; rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        if core is not None: rt.DLA_core = int(core)
        with open(path, 'rb') as f: self.engine = rt.deserialize_cuda_engine(f.read())
        if self.engine is None: raise RuntimeError(f'{path}: not deserialisable on DLA core {core} with TensorRT {trt.__version__}')
        self.ctx = self.engine.create_execution_context(); self.core = core
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self._DT = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64, trt.bool: torch.bool, trt.int8: torch.int8}
        self._keep = None

    def __call__(self, **kw):
        keep = {}
        for n in self.inputs:
            t = kw[n].to(self._DT[self.engine.get_tensor_dtype(n)]).contiguous(); keep[n] = t
            self.ctx.set_input_shape(n, tuple(t.shape)); self.ctx.set_tensor_address(n, t.data_ptr())
        outs = {}
        for n in self.outputs:
            o = torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=self._DT[self.engine.get_tensor_dtype(n)], device='cuda'); outs[n] = o
            self.ctx.set_tensor_address(n, o.data_ptr())
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream): raise RuntimeError('DLA engine: enqueue failed')
        self._keep = keep
        return outs


class XFeatDLA:
    def __init__(self, xf, engine, core=0, poll_s=0.001):
        cwd = os.getcwd()
        try: import xfeat_trt   # changes to its own directory
        finally: os.chdir(cwd)
        self.base = xfeat_trt.XFeatTRT.__new__(xfeat_trt.XFeatTRT)   # its post-processing, without loading an engine
        from modules.interpolator import InterpolateSparse2d
        self.base.xf = xf; self.base.interp = InterpolateSparse2d('bicubic'); self.base.near = InterpolateSparse2d('nearest'); self.base.bil = InterpolateSparse2d('bilinear')
        self.E = DLAEngine(engine, core); self.poll_s = float(poll_s); self.xf = xf

    @torch.inference_mode()
    def detect(self, x, top_k=3000, thr=0.05):
        B, _, H1, W1 = x.shape
        o = self.E(img=x.float())
        ev = torch.cuda.Event(); ev.record()
        while not ev.query(): time.sleep(self.poll_s)
        M1, K1, Hr = o['feats'].float(), o['kpts'].float(), o['heat'].float()
        return self.base.post(M1, K1, Hr, H1, W1, top_k, thr)
