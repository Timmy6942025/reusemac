"""Compare OLA window sizes and scan precision against a single-pass reference.

SI-SDR (scale-invariant SDR) of each variant vs the single-pass output is the
honest measure of 'how much does the streaming engine change the result'.
"""
import sys, time
import numpy as np, soundfile as sf
sys.path.insert(0, "/Users/Timothy/reusemac")
from scipy.signal import resample_poly
from reusemac.backends_mlx import MLXEnhancer
from reusemac.chunking import plan_windows, run_ola_engine


def si_sdr(x, ref):
    n = min(len(x), len(ref))
    x, ref = x[:n].astype(np.float64), ref[:n].astype(np.float64)
    a = np.dot(x, ref) / max(np.dot(ref, ref), 1e-12)
    e = x - a * ref
    return 10 * np.log10(max(np.sum((a * ref) ** 2), 1e-12) / max(np.sum(e ** 2), 1e-12))


y, sr = sf.read("/tmp/slice8.wav", dtype="float32")
mono16 = resample_poly(y[:, 0], 16000, 48000).astype(np.float32)
# 12 s slice (repeat 8 s sample if needed)
mono16 = np.tile(mono16, 3)[:16000 * 12]
n = len(mono16)
env = np.sqrt(np.convolve(mono16 ** 2, np.ones(1600) / 1600, mode="same"))[::1600]

me = MLXEnhancer(dtype="fp32", scan_dtype="fp32")
t0 = time.time()
ref = me(mono16, 16000)
print(f"single-pass ref (12s): {time.time()-t0:.1f}s", flush=True)

variants = [("OLA 6s/3s fp32", 6.0, 3.0, "fp32"), ("OLA 12s/6s fp32", 12.0, 6.0, "fp32"),
            ("OLA 6s/3s fp16-scan", 6.0, 3.0, "fp16")]
for name, w, hop, sdt in variants:
    enh = MLXEnhancer(dtype="fp32", scan_dtype=sdt)
    windows = plan_windows(env, 16000, n, window_s=w, hop_s=hop)
    out = np.memmap("/tmp/qw.raw", dtype=np.float32, mode="w+", shape=n)
    t0 = time.time()
    run_ola_engine(mono16, out, 16000, windows, enh)
    dt = time.time() - t0
    o = np.asarray(out).copy()
    print(f"{name}: {dt:.1f}s  SI-SDR vs single-pass = {si_sdr(o, ref):.2f} dB", flush=True)
    del enh
