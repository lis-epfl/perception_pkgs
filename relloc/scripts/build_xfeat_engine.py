#!/usr/bin/env python3
"""Build a TensorRT engine of the XFeat backbone for this device (an engine runs only on the GPU / DLA and TensorRT version it was built
with): core/data/xfeat_b4_800x1280.onnx (relloc2 xfeat_export.py: static batch 4 = the four cameras, 800 x 1280).
  default  the backbone on the GPU in fp16 -> ~/relloc_engines/xfeat_b4_800x1280_fp16.engine
           (= trtexec --onnx=core/data/xfeat_b4_800x1280.onnx --fp16 --saveEngine=<out>)
  --dla    the backbone in INT8 on DLA core 0 (--core K for another), the layers the DLA cannot run (the first and last ones) on the GPU
           -> ~/relloc_engines/xfeat_b4_800x1280_dla0_int8.engine; the INT8 scales come from core/data/xfeat_b4_int8.calib (TensorRT
           10.3 entropy calibration on recorded drone frames, review24 GL A2: the cache of the DLA setup measured in relloc_explained 7.35 G)
           (= trtexec --onnx=... --int8 --fp16 --calib=core/data/xfeat_b4_int8.calib --useDLACore=0 --allowGPUFallback --saveEngine=<out>;
           trtexec runs when /usr/src/tensorrt/bin/trtexec exists, as the measured engine was built; else the same settings through the
           TensorRT python API)
The node uses the DLA engine at its default path, else the GPU engine (RELLOC_XFEAT_ENGINE=auto); for another path set
RELLOC_XFEAT_ENGINE=<out> (a file name with _dla<k> runs on DLA core k; RELLOC_DLA_CORE overrides). Never overwrites an existing engine.
usage: python3 build_xfeat_engine.py [--dla [--core K]] [out]"""
import os, sys, time, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ONNX = os.path.join(ROOT, 'core', 'data', 'xfeat_b4_800x1280.onnx')
CALIB = os.path.join(ROOT, 'core', 'data', 'xfeat_b4_int8.calib'); TRTEXEC = '/usr/src/tensorrt/bin/trtexec'
argv = sys.argv[1:]; dla = '--dla' in argv; core = 0
if '--core' in argv: core = int(argv[argv.index('--core') + 1]); del argv[argv.index('--core'):argv.index('--core') + 2]
argv = [a for a in argv if a != '--dla']
out = os.path.expanduser(argv[0] if argv else (f'~/relloc_engines/xfeat_b4_800x1280_dla{core}_int8.engine' if dla else '~/relloc_engines/xfeat_b4_800x1280_fp16.engine'))
if os.path.exists(out): raise SystemExit(f'{out} exists: remove it first to rebuild')
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
t0 = time.time()
if dla and os.path.exists(TRTEXEC):
    cmd = [TRTEXEC, f'--onnx={ONNX}', '--int8', '--fp16', f'--calib={CALIB}', f'--useDLACore={core}', '--allowGPUFallback', f'--saveEngine={out}']
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out): raise SystemExit('trtexec failed:\n' + (r.stdout + r.stderr)[-3000:])
    import tensorrt as trt
else:
    import tensorrt as trt
    log = trt.Logger(trt.Logger.WARNING); b = trt.Builder(log)
    try: net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))   # TensorRT 8; deprecated (ignored) in 10
    except Exception: net = b.create_network(0)
    p = trt.OnnxParser(net, log)
    if not p.parse(open(ONNX, 'rb').read()): raise SystemExit('ONNX parse failed: ' + '; '.join(str(p.get_error(i)) for i in range(p.num_errors)))
    cfg = b.create_builder_config(); cfg.set_flag(trt.BuilderFlag.FP16); cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if dla:
        if b.num_DLA_cores <= core: raise SystemExit(f'this device has {b.num_DLA_cores} DLA cores: no core {core}')

        class CacheOnly(trt.IInt8EntropyCalibrator2):   # the scales of the cache; no calibration data needed
            def __init__(self, path): super().__init__(); self.c = open(path, 'rb').read()
            def get_batch_size(self): return 4
            def get_batch(self, names): return None
            def read_calibration_cache(self): return self.c
            def write_calibration_cache(self, c): pass
        cfg.set_flag(trt.BuilderFlag.INT8); cfg.set_flag(trt.BuilderFlag.GPU_FALLBACK); cfg.default_device_type = trt.DeviceType.DLA; cfg.DLA_core = core
        cfg.int8_calibrator = CacheOnly(CALIB)
    ser = b.build_serialized_network(net, cfg)
    if ser is None: raise SystemExit('engine build failed')
    open(out, 'wb').write(ser)
print(f"{out}: {os.path.getsize(out) // 1024} KB, {'INT8 DLA core %d + GPU fallback' % core if dla else 'fp16 GPU'}, TensorRT {trt.__version__}, built in {time.time() - t0:.0f} s")
