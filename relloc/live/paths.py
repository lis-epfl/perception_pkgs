"""Where relloc's files are; importing this puts core/ (the evaluated relloc2 modules) and the vendored XFeat / LighterGlue on sys.path."""
import os, sys
LIVE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(LIVE)
CORE = os.path.join(ROOT, 'core'); AF = os.path.join(ROOT, 'third_party', 'accelerated_features')
PCA = os.path.join(CORE, 'data', 'desc_pca_tumvi.npz')
for _p in (AF, CORE):
    if _p not in sys.path: sys.path.insert(0, _p)
ENGINE = '~/relloc_engines/xfeat_b4_800x1280_fp16.engine'           # scripts/build_xfeat_engine.py: the backbone on the GPU (fp16)
ENGINE_DLA = '~/relloc_engines/xfeat_b4_800x1280_dla0_int8.engine'  # scripts/build_xfeat_engine.py --dla: INT8 on DLA core 0, first / last layers on the GPU


def xfeat_backend(value, ncam, wh, exists=os.path.exists):
    """RELLOC_XFEAT_ENGINE -> (engine file, how it was chosen), or (None, why XFeat runs in PyTorch). auto (the default; also empty): the
    DLA engine at ENGINE_DLA when it exists, else the GPU engine at ENGINE, when the rig is 4 cameras of 1280 x 800; else PyTorch.
    dla / gpu: that default engine, which must exist. torch: PyTorch. Any other value: that engine file, which must exist (the node exits
    otherwise). dla_core() tells whether a chosen engine runs on a DLA."""
    v = (value or '').strip(); rig = ncam == 4 and tuple(wh) == (1280, 800)
    if v.lower() == 'torch': return None, 'RELLOC_XFEAT_ENGINE=torch'
    if v.lower() in ('', 'auto'):
        pd = os.path.expanduser(ENGINE_DLA); p = os.path.expanduser(ENGINE)
        if not rig: return None, f'auto: the engines are built for 4 cameras of 1280 x 800, not {ncam} of {wh[0]} x {wh[1]}'
        if exists(pd): return pd, 'auto'
        if not exists(p): return None, f'auto: no engine at {pd} or {p} (build one on this drone: python3 relloc/scripts/build_xfeat_engine.py --dla)'
        return p, 'auto'
    if v.lower() in ('dla', 'gpu'): v = ENGINE_DLA if v.lower() == 'dla' else ENGINE
    p = os.path.abspath(os.path.expanduser(v))
    if not exists(p): raise SystemExit(f'RELLOC_XFEAT_ENGINE {v}: no such file (scripts/build_xfeat_engine.py)')
    if not rig: raise SystemExit('RELLOC_XFEAT_ENGINE: the engine is built for 4 cameras of 1280 x 800')
    return p, 'RELLOC_XFEAT_ENGINE'


def dla_core(engine):
    """the DLA core an engine file runs on: RELLOC_DLA_CORE when set, else the '_dla<k>' in its name (build_xfeat_engine.py --dla names
    it so), else None (a GPU engine)."""
    import re
    env = os.environ.get('RELLOC_DLA_CORE', '').strip()
    if env: return int(env)
    m = re.search(r'_dla(\d)', os.path.basename(engine or ''))
    return int(m.group(1)) if m else None
