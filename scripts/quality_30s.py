"""12 s vs 24 s OLA windows on a 30 s slice (16 kHz) vs single-pass reference."""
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
base = resample_poly(y[:, 0], 16000, 48000).astype(np.float32)
mono16 = np.tile(base, 5)[:16000 * 30]
n = len(mono16)
env = np.sqrt(np.convolve(mono16 ** 2, np.ones(1600) / 1600, mode="same"))[::1600]
enh = MLXEnhancer(dtype="fp32", scan_dtype="fp16")
t0 = time.time()
ref = enh(mono16, 16000)
print(f"single-pass ref (30s): {time.time()-t0:.1f}s", flush=True)
for w, hop in [(12.0, 6.0), (24.0, 12.0)]:
    windows = plan_windows(env, 16000, n, window_s=w, hop_s=hop)
    out = np.memmap(f"/tmp/qw30_{int(w)}.raw", dtype=np.float32, mode="w+", shape=n)
    t0 = time.time()
    run_ola_engine(mono16, out, 16000, windows, enh)
    dt = time.time() - t0
    print(f"OLA {w:g}s/{hop:g}s: {dt:.1f}s ({len(windows)} windows) "
          f"SI-SDR = {si_sdr(np.asarray(out), ref):.2f} dB", flush=True)
