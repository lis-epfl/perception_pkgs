"""XFeat with its backbone on the DLA (review24 GL "DLA setup", relloc_explained.txt 7.35 G, 7.38): TensorRT engines from
scripts/build_xfeat_engine.py --dla (INT8; the layers a DLA cannot run, the first and last ones, fall back to the GPU) and the original
post-processing in torch (core/xfeat_trt.XFeatTRT.post, unchanged). detect(x) returns what XFeatTRT.detect returns.
One engine (four images on one DLA core) or two (two images on each DLA core, run at the same time on their own CUDA streams: GL A2r
Table 6 measured the backbone at 50 instead of 91 ms per keyframe, with the single engine's keypoints and descriptors). The outputs of the
engines are joined in camera order before the post-processing.
How the host waits (GL A2r XF_WAIT=evpoll): after the engines are queued the host polls a CUDA event per engine (1-ms sleeps) and queues
the post-processing only once every backbone is done. A stream sync or a GPU-side wait during a DLA task keeps the GPU's load counter busy
(~55 % in GL A2r) and holds the stream; the poll leaves the GPU free for the VIO and the receiver meanwhile. Results do not depend on it.
Engines whose input is called 'img_norm' (scripts/build_xfeat_engine.py --dla since 1 Dec 2026: file names xfeat_b2n_...) take the
NORMALISED image: the normalisation (per image: subtract the mean, divide by the standard deviation) is done here in torch, in front
of them. TensorRT's own normalisation kernel, which the older engines (input 'img') run on the GPU in front of the DLA, has thread
blocks that wait for each other and can stop the GPU for every MPS client when relloc is below another client
(review24/latency/RESULT.txt section 9); with those engines the node runs this stage in a helper process (live/xfeat_proc.py)."""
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
    def __init__(self, xf, parts, poll_s=0.001):
        """parts: [(engine file, DLA core)], one or two engines; their static batch sizes must add up to the cameras."""
        cwd = os.getcwd()
        try: import xfeat_trt   # changes to its own directory
        finally: os.chdir(cwd)
        self.base = xfeat_trt.XFeatTRT.__new__(xfeat_trt.XFeatTRT)   # its post-processing, without loading an engine
        from modules.interpolator import InterpolateSparse2d
        self.base.xf = xf; self.base.interp = InterpolateSparse2d('bicubic'); self.base.near = InterpolateSparse2d('nearest'); self.base.bil = InterpolateSparse2d('bilinear')
        if isinstance(parts, str): parts = [(parts, 0)]
        self.E = [DLAEngine(p, c) for p, c in parts]; self.nb = [int(e.engine.get_tensor_shape(e.inputs[0])[0]) for e in self.E]
        self.pre_norm = [e.inputs[0] == 'img_norm' for e in self.E]
        if any(self.pre_norm) != all(self.pre_norm): raise RuntimeError('XFeat engines of two kinds (with and without the normalisation)')
        self.pre_norm = self.pre_norm[0]
        self.S = [torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1]) for _ in self.E] if len(self.E) > 1 else None
        self.poll_s = float(poll_s); self.xf = xf

    @staticmethod
    def normalise(x):
        """ONNX InstanceNormalization of a one-channel image batch (N, 1, H, W): per image over all pixels, (x - mean) / sqrt(var + 1e-5),
        var = mean of squares of (x - mean); what the engines with input 'img' do inside. Computed in double precision and rounded to
        half precision: that is what TensorRT's own kernel (engines built with --fp16) hands to the DLA's input conversion. With it
        the engines without the kernel give the keypoints, scores and descriptors of the engines with it in 6,611 of 6,616 images
        (two whole flights, review24/latency G3/nk6 and G3b/nk3b; in the other 5 images 2-4 % of the keypoints differ; the engines
        with the kernel against themselves: 7,340 of 7,340). Single precision without the rounding moves
        3 % of the keypoints in nine images of ten."""
        xd = x.double(); mu = xd.mean((2, 3), keepdim=True); xc = xd - mu; var = (xc * xc).mean((2, 3), keepdim=True)
        return (xc / torch.sqrt(var + 1e-5)).half().float()

    @torch.inference_mode()
    def detect(self, x, top_k=3000, thr=0.05):
        B, _, H1, W1 = x.shape
        assert B == sum(self.nb), f'{B} images for engines of batch {self.nb}'
        xs = x.float()
        if self.pre_norm: xs = self.normalise(xs)
        if self.S is None:
            o = self.E[0](**{self.E[0].inputs[0]: xs}); evs = [torch.cuda.Event()]; evs[0].record()
        else:
            cur = torch.cuda.current_stream(); outs = []; evs = []; b0 = 0
            for e, s_, nb in zip(self.E, self.S, self.nb):
                s_.wait_stream(cur)                                    # the input upload (and the normalisation) is on the current stream
                with torch.cuda.stream(s_):
                    outs.append(e(**{e.inputs[0]: xs[b0:b0 + nb]})); ev = torch.cuda.Event(); ev.record(s_); evs.append(ev)
                b0 += nb
        while not all(ev.query() for ev in evs): time.sleep(self.poll_s)
        if self.S is not None:
            for s_ in self.S: torch.cuda.current_stream().wait_stream(s_)   # already done (polled): orders the allocator's reuse, costs nothing
            o = {k: torch.cat([oo[k] for oo in outs], 0) for k in outs[0]}
        M1, K1, Hr = o['feats'].float(), o['kpts'].float(), o['heat'].float()
        return self.base.post(M1, K1, Hr, H1, W1, top_k, thr)
