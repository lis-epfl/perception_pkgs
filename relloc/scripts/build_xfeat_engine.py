#!/usr/bin/env python3
"""Build the TensorRT engines of the XFeat backbone for this device (an engine runs only on the GPU / DLA and TensorRT version it was
built with), from core/data/xfeat_b4_800x1280.onnx / xfeat_b2_800x1280.onnx (relloc2 xfeat_export.py: static batch 4 / 2, 800 x 1280).
  default        the backbone on the GPU in fp16 (four images) -> ~/relloc_engines/xfeat_b4_800x1280_fp16.engine
                 (= trtexec --onnx=core/data/xfeat_b4_800x1280.onnx --fp16 --saveEngine=<out>)
  --dla          the backbone in INT8 on BOTH DLA cores, two images on each, run at the same time (the node's default when both exist):
                 ~/relloc_engines/xfeat_b2n_800x1280_dla0_int8.engine and ..._dla1_int8.engine (~1.5 min each)
  --dla --single four images in INT8 on one DLA core (--core K, default 0): ~/relloc_engines/xfeat_b4n_800x1280_dla<K>_int8.engine
  DLA builds since 1 Dec 2026 use the graphs WITHOUT the image normalisation (core/data/xfeat_b2n_800x1280.onnx / xfeat_b4n_800x1280.onnx:
  the same graphs cut after ReduceMean + InstanceNormalization, input 'img_norm'; engine names xfeat_b2n_... / xfeat_b4n_...): the node
  normalises the image in torch in front of them (live/xfeat_dla.py). TensorRT would run the normalisation on the GPU as a kernel whose
  thread blocks wait for each other, and that kernel can stop the GPU for every MPS client when relloc is below another client
  (review24/latency/RESULT.txt section 9). --trt-norm builds the engines as before (names xfeat_b2_... / xfeat_b4_...); with those
  the helper process of the image stage (RELLOC_XFEAT_PROC) runs at MPS client priority 0, above the VIO.
  DLA builds: the layers a DLA cannot run (the first and last ones) fall back to the GPU; the INT8 scales come from
  core/data/xfeat_b4_int8.calib (TensorRT 10.3 entropy calibration on recorded drone frames, relloc2 review24 GL A2; the tensors of the
  batch-2 and batch-4 exports have the same names). The same as trtexec --onnx=... --int8 --fp16 --calib=core/data/xfeat_b4_int8.calib
  --useDLACore=K --allowGPUFallback --saveEngine=<out>; trtexec runs when /usr/src/tensorrt/bin/trtexec exists (as the measured engines
  were built), else the same settings through the TensorRT python API.
The node takes the DLA pair, else the single DLA engine, else the GPU engine (RELLOC_XFEAT_ENGINE=auto); for another path set
RELLOC_XFEAT_ENGINE=<file> or <file>+<file> (a file name with _dla<k> runs on DLA core k). Never overwrites an existing engine.
usage: python3 build_xfeat_engine.py [--dla [--single [--core K]] [--trt-norm]] [--dir DIR] [out]   (DIR instead of ~/relloc_engines; out: one file,
not with the pair)"""
import os, sys, time, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DATA = os.path.join(ROOT, 'core', 'data')
CALIB = os.path.join(DATA, 'xfeat_b4_int8.calib'); TRTEXEC = '/usr/src/tensorrt/bin/trtexec'
CALIB_N = os.path.join(DATA, 'xfeat_b4n_int8.calib')     # the same scales + the one of the cut graphs' input (img_norm = the normalised image)
argv = sys.argv[1:]; dla = '--dla' in argv; single = '--single' in argv; core = 0; D = '~/relloc_engines'
if '--core' in argv: core = int(argv[argv.index('--core') + 1]); del argv[argv.index('--core'):argv.index('--core') + 2]
if '--dir' in argv: D = argv[argv.index('--dir') + 1]; del argv[argv.index('--dir'):argv.index('--dir') + 2]
trt_norm = '--trt-norm' in argv
argv = [a for a in argv if a not in ('--dla', '--single', '--trt-norm')]
if dla and not single and argv: raise SystemExit('--dla builds two engines at their default paths: no output path (or use --single)')


def build(onnx, out, dla_core=None, calib=None):
    """one engine: fp16 on the GPU (dla_core None) or INT8 on DLA core dla_core with GPU fallback."""
    if os.path.exists(out): raise SystemExit(f'{out} exists: remove it first to rebuild')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True); t0 = time.time()
    if dla_core is not None and os.path.exists(TRTEXEC):
        cmd = [TRTEXEC, f'--onnx={onnx}', '--int8', '--fp16', f'--calib={calib or CALIB}', f'--useDLACore={dla_core}', '--allowGPUFallback', f'--saveEngine={out}']
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out): raise SystemExit('trtexec failed:\n' + (r.stdout + r.stderr)[-3000:])
        import tensorrt as trt
    else:
        import tensorrt as trt
        log = trt.Logger(trt.Logger.WARNING); b = trt.Builder(log)
        try: net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))   # TensorRT 8; deprecated (ignored) in 10
        except Exception: net = b.create_network(0)
        p = trt.OnnxParser(net, log)
        if not p.parse(open(onnx, 'rb').read()): raise SystemExit('ONNX parse failed: ' + '; '.join(str(p.get_error(i)) for i in range(p.num_errors)))
        cfg = b.create_builder_config(); cfg.set_flag(trt.BuilderFlag.FP16); cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        if dla_core is not None:
            if b.num_DLA_cores <= dla_core: raise SystemExit(f'this device has {b.num_DLA_cores} DLA cores: no core {dla_core}')

            class CacheOnly(trt.IInt8EntropyCalibrator2):   # the scales of the cache; no calibration data needed
                def __init__(self, path): super().__init__(); self.c = open(path, 'rb').read()
                def get_batch_size(self): return 1
                def get_batch(self, names): return None
                def read_calibration_cache(self): return self.c
                def write_calibration_cache(self, c): pass
            cfg.set_flag(trt.BuilderFlag.INT8); cfg.set_flag(trt.BuilderFlag.GPU_FALLBACK); cfg.default_device_type = trt.DeviceType.DLA; cfg.DLA_core = dla_core
            cfg.int8_calibrator = CacheOnly(calib or CALIB)
        ser = b.build_serialized_network(net, cfg)
        if ser is None: raise SystemExit('engine build failed')
        open(out, 'wb').write(ser)
    what = f'INT8 DLA core {dla_core} + GPU fallback' if dla_core is not None else 'fp16 GPU'
    print(f'{out}: {os.path.getsize(out) // 1024} KB, {what}, TensorRT {trt.__version__}, built in {time.time() - t0:.0f} s', flush=True)


n = '' if trt_norm else 'n'; cal = CALIB if trt_norm else CALIB_N
if dla and not single:
    for c in (0, 1):
        build(os.path.join(DATA, f'xfeat_b2{n}_800x1280.onnx'), os.path.expanduser(f'{D}/xfeat_b2{n}_800x1280_dla{c}_int8.engine'), c, cal)
elif dla:
    build(os.path.join(DATA, f'xfeat_b4{n}_800x1280.onnx'), os.path.expanduser(argv[0] if argv else f'{D}/xfeat_b4{n}_800x1280_dla{core}_int8.engine'), core, cal)
else:
    build(os.path.join(DATA, 'xfeat_b4_800x1280.onnx'), os.path.expanduser(argv[0] if argv else f'{D}/xfeat_b4_800x1280_fp16.engine'))
