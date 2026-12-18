"""Hill-climb: does mx.compile at block level (vs per-op) help?

Also checks output equality so a win is not a numerics change.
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
print(f"baseline:                      {t_base:.2f}s", flush=True)

# block-level compile: compile each TFMambaBlock call (shapes repeat per window)
orig = mlx_model.TFMambaBlock.__call__
compiled = {}
for blk in base.model.blocks:
    compiled[id(blk)] = mx.compile(lambda x, fn=orig.__get__(blk): fn(x))


def fast(self, x):
    fn = compiled.get(id(self))
    return fn(x) if fn is not None else orig(self, x)


mlx_model.TFMambaBlock.__call__ = fast
t_blk, o_blk = bench(base)
print(f"block-level compiled:          {t_blk:.2f}s  maxdiff={np.abs(o_blk - o_base).max():.2g}", flush=True)
