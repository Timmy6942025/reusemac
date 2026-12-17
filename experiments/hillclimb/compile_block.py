"""Hill-climb: does mx.compile at block level (vs scan level) help?

Also checks output equality so we know a win is not a numerics change.
"""
import sys, time
import numpy as np, soundfile as sf
sys.path.insert(0, "/Users/Timothy/reusemac")
from scipy.signal import resample_poly
import mlx.core as mx
from reusemac.backends_mlx import MLXEnhancer
from reusemac import mlx_model

y, sr = sf.read("/tmp/slice8.wav", dtype="float32")
mono16 = resample_poly(y.mean(axis=1), 16000, 48000).astype(np.float32)[:32000]


def bench(enh, n=3):
    enh(mono16, 16000)  # warm
    t0 = time.time()
    for _ in range(n):
        out = enh(mono16, 16000)
    return (time.time() - t0) / n, out


base = MLXEnhancer(dtype="fp32", scan_dtype="fp16")
t_base, o_base = bench(base)
print(f"baseline (scan compiled):      {t_base:.2f}s", flush=True)

# block-level compile
orig = mlx_model.TFMambaBlock.__call__
mlx_model.TFMambaBlock.__call__ = lambda self, x: self._compiled(x) if hasattr(self, "_compiled") else orig(self, x)
for blk_holder in [base.model.blocks]:
    for blk in blk_holder:
        blk._compiled = mx.compile(orig.__get__(blk))
t_blk, o_blk = bench(base)
print(f"block-level compiled:          {t_blk:.2f}s  maxdiff vs base={np.abs(o_blk-o_base).max():.2g}", flush=True)
