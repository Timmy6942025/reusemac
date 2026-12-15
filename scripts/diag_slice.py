import sys, time
import numpy as np, soundfile as sf
sys.path.insert(0, "/Users/Timothy/reusemac")
from scipy.signal import resample_poly

y, sr = sf.read("/tmp/sermon20.wav", dtype="float32")  # 48k stereo slice
mono48 = y.mean(axis=1).astype(np.float32)
mono16 = resample_poly(mono48, 16000, 48000).astype(np.float32)
print("slice len", len(mono48), "rms48", np.sqrt((mono48**2).mean()))

def stats(name, x):
    print(f"{name}: rms={np.sqrt((x**2).mean()):.4f} peak={np.abs(x).max():.3f} len={len(x)}")

from reusemac.backends_mlx import MLXEnhancer
from reusemac.backends_torch import TorchEnhancer

outs = {}
t0 = time.time(); m = MLXEnhancer(dtype="fp32", scan_dtype="fp32")
outs["mlx16_fp32"] = m(mono16, 16000); print(f"mlx16 fp32 {time.time()-t0:.1f}s")
t0 = time.time(); outs["mlx16_fp16"] = MLXEnhancer(dtype="fp32", scan_dtype="fp16")(mono16, 16000); print(f"mlx16 fp16scan {time.time()-t0:.1f}s")
t0 = time.time(); outs["mlx48_fp32"] = m(mono48, 48000); print(f"mlx48 fp32 {time.time()-t0:.1f}s")
t0 = time.time(); te = TorchEnhancer(scan_dtype="fp32")
outs["torch16_fp32"] = te(mono16, 16000); print(f"torch16 fp32 {time.time()-t0:.1f}s")

for k, v in outs.items():
    stats(k, v)
    sf.write(f"/tmp/diag_{k}.wav", v, 16000 if "16" in k else 48000)

keys = list(outs)
def corr(a, b):
    n = min(len(a), len(b))
    return np.corrcoef(a[:n], b[:n])[0, 1]
print("corr mlx16_fp32 vs torch16_fp32:", corr(outs["mlx16_fp32"], outs["torch16_fp32"]))
print("corr mlx16_fp16 vs mlx16_fp32:", corr(outs["mlx16_fp16"], outs["mlx16_fp32"]))
# compare bandlimited mlx48 vs mlx16 (downsample mlx48 to 16k)
m48d = resample_poly(outs["mlx48_fp32"], 16000, 48000).astype(np.float32)
print("corr mlx48(down->16k) vs mlx16_fp32:", corr(m48d, outs["mlx16_fp32"]))
# spectral centroid-ish: energy above 4kHz fraction for 48k out vs input
def hf_frac(x, sr):
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return float((X[f > 4000] ** 2).sum() / (X ** 2).sum())
print("HF>4k frac: in48", hf_frac(mono48, 48000), " mlx48out", hf_frac(outs["mlx48_fp32"], 48000))
