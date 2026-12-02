"""Where relloc's files are; importing this puts core/ (the evaluated relloc2 modules) and the vendored XFeat / LighterGlue on sys.path."""
import os, sys
LIVE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(LIVE)
CORE = os.path.join(ROOT, 'core'); AF = os.path.join(ROOT, 'third_party', 'accelerated_features')
PCA = os.path.join(CORE, 'data', 'desc_pca_tumvi.npz')
for _p in (AF, CORE):
    if _p not in sys.path: sys.path.insert(0, _p)
ENGINE = '~/relloc_engines/xfeat_b4_800x1280_fp16.engine'           # scripts/build_xfeat_engine.py: the backbone on the GPU (fp16)
ENGINE_DLA = '~/relloc_engines/xfeat_b4n_800x1280_dla0_int8.engine'  # build_xfeat_engine.py --dla --single: INT8, four images on DLA core 0
ENGINE_DLA_OLD = '~/relloc_engines/xfeat_b4_800x1280_dla0_int8.engine'  # the same built before 1 Dec 2026 (--trt-norm)
ENGINE_DLA2 = ('~/relloc_engines/xfeat_b2n_800x1280_dla0_int8.engine',  # build_xfeat_engine.py --dla: INT8, two images on each DLA core, in
               '~/relloc_engines/xfeat_b2n_800x1280_dla1_int8.engine')  # parallel; 'n' = without TensorRT's normalisation (the default once built)
ENGINE_DLA2_OLD = ('~/relloc_engines/xfeat_b2_800x1280_dla0_int8.engine',  # the pair built before 1 Dec 2026 (--trt-norm): with TensorRT's normalisation
                   '~/relloc_engines/xfeat_b2_800x1280_dla1_int8.engine')  # kernel; the node then runs the image stage in a helper process


def xfeat_backend(value, ncam, wh, exists=os.path.exists):
    """RELLOC_XFEAT_ENGINE -> (engine spec, how it was chosen), or (None, why XFeat runs in PyTorch). A spec is one engine file or two
    joined by '+' (the backbone split over both DLA cores). auto (the default; also empty), for 4 cameras of 1280 x 800: the DLA pair
    ENGINE_DLA2 when both exist, else the single-core DLA engine ENGINE_DLA, else the GPU engine ENGINE, else PyTorch.
    (auto prefers the engines without TensorRT's normalisation, xfeat_b2n_... / xfeat_b4n_..., and falls back to the ones built before
    1 Dec 2026.) dla2 / dla / gpu: that default engine (required; dla2 / dla take the one built before 1 Dec 2026 when the new one is not
    there). torch: PyTorch. Any other value: that engine file, or two joined by '+', which must
    exist (the node exits otherwise). engine_parts() tells which DLA core each file runs on."""
    v = (value or '').strip(); rig = ncam == 4 and tuple(wh) == (1280, 800)
    if v.lower() == 'torch': return None, 'RELLOC_XFEAT_ENGINE=torch'
    pair = '+'.join(os.path.expanduser(x) for x in ENGINE_DLA2); pair_old = '+'.join(os.path.expanduser(x) for x in ENGINE_DLA2_OLD)
    if v.lower() in ('', 'auto'):
        pd = os.path.expanduser(ENGINE_DLA); pd_old = os.path.expanduser(ENGINE_DLA_OLD); p = os.path.expanduser(ENGINE)
        if not rig: return None, f'auto: the engines are built for 4 cameras of 1280 x 800, not {ncam} of {wh[0]} x {wh[1]}'
        for cand in (pair, pair_old, pd, pd_old):          # the new pair, the pair built before 1 Dec 2026, then the single-core engines
            if all(exists(x) for x in cand.split('+')): return cand, 'auto'
        if not exists(p): return None, f'auto: no engine at {pair}, {pd} or {p} (build them on this drone: python3 relloc/scripts/build_xfeat_engine.py --dla)'
        return p, 'auto'
    if v.lower() in ('dla2', 'dla', 'gpu'):
        new, old = {'dla2': (pair, pair_old), 'dla': (os.path.expanduser(ENGINE_DLA), os.path.expanduser(ENGINE_DLA_OLD)), 'gpu': (ENGINE, None)}[v.lower()]
        v = old if old and not all(exists(x) for x in new.split('+')) and all(exists(x) for x in old.split('+')) else new
    ps = [os.path.abspath(os.path.expanduser(x)) for x in v.split('+')]
    for x in ps:
        if not exists(x): raise SystemExit(f'RELLOC_XFEAT_ENGINE {v}: no such file {x} (scripts/build_xfeat_engine.py)')
    if not rig: raise SystemExit('RELLOC_XFEAT_ENGINE: the engine is built for 4 cameras of 1280 x 800')
    return '+'.join(ps), 'RELLOC_XFEAT_ENGINE'


def has_trt_norm(spec):
    """does an engine spec hold TensorRT's own image normalisation (the kernel whose blocks wait for each other: live/xfeat_dla.py)?
    Read from the engine file itself: an engine built from the graph cut after the normalisation has the input tensor 'img_norm' and
    no InstanceNormalization layer. A file that cannot be read is judged by its name (xfeat_b<N>n_... = without)."""
    import re
    for x in (spec or '').split('+'):
        if not x: continue
        try:
            with open(os.path.expanduser(x), 'rb') as f: b = f.read()
            inside = b'InstanceNormalization' in b or b'img_norm' not in b
        except OSError: inside = re.search(r'xfeat_b\d+n_', os.path.basename(x)) is None
        if inside: return True
    return False


def dla_core(engine):
    """the DLA core of ONE engine file: RELLOC_DLA_CORE when set (single engines only), else the '_dla<k>' in its name (build_xfeat_engine.py
    names them so), else None (a GPU engine)."""
    import re
    env = os.environ.get('RELLOC_DLA_CORE', '').strip()
    if env and '+' not in (engine or ''): return int(env)
    m = re.search(r'_dla(\d)', os.path.basename(engine or ''))
    return int(m.group(1)) if m else None


def engine_parts(spec):
    """an engine spec -> [(file, DLA core or None)]: one entry for a single engine, two for the DLA pair."""
    parts = (spec or '').split('+')
    if len(parts) == 1: return [(parts[0], dla_core(parts[0]))]
    import re
    return [(x, (int(re.search(r'_dla(\d)', os.path.basename(x)).group(1)) if re.search(r'_dla(\d)', os.path.basename(x)) else None)) for x in parts]
