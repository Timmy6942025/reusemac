import json, time, sys
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/Users/Timothy/reusemac")
from reusemac.pytorch_model import SEMamba, associative_scan, loop_scan
from reusemac.stft import mag_phase_stft, mag_phase_istft

# 1) scan equivalence
rng = torch.randn(3, 5, 4, 37)
a = torch.sigmoid(rng)
b = torch.randn(3, 5, 4, 37)
print("scan max err (chunked vs loop):", (associative_scan(a, b, chunk=7) - loop_scan(a, b)).abs().max().item())

cfg = json.load(open("weights/config.json"))
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = SEMamba(cfg)
from safetensors.torch import load_file
sd = load_file("weights/model.safetensors")
missing, unexpected = model.load_state_dict(sd, strict=False)
print("missing:", missing[:5], "... total", len(missing))
print("unexpected:", unexpected[:5], "... total", len(unexpected))
model = model.to(dev).eval()
print("params:", sum(p.numel() for p in model.parameters()) / 1e6, "M")

y, sr = sf.read("testdata/mic_test2.wav", dtype="float32")
print("sample:", y.shape, sr, "dur", len(y) / sr)

def enhance(wav_np, sr):
    t = torch.tensor(wav_np[None, :], device=dev)
    mag, pha = mag_phase_stft(t, sr)
    with torch.no_grad():
        amp, ph, _ = model(mag, pha)
        # upstream sweep-artifact suppression
        m = torch.expm1(torch.relu(amp))
        zp = (m == 0).float().mean(dim=1)
        amp[:, :, (zp > 0.5)[0]] = 0
        out = mag_phase_istft(amp, ph, sr, length=t.shape[1])
    return out[0].cpu().numpy()

for target_sr, label in [(None, "native"), (16000, "16k")]:
    w, s = y, sr
    if target_sr and sr != target_sr:
        import torchaudio
    t0 = time.time()
    out = enhance(w, s) if target_sr is None else None
    if target_sr is None:
        print(f"[{label}] sr={s} out={out.shape} rms={np.sqrt((out**2).mean()):.4f} "
              f"peak={np.abs(out).max():.3f} nan={np.isnan(out).any()} time={time.time()-t0:.2f}s")

# synthetic SNR test @16k: sample as pseudo-clean + white noise
from scipy.signal import resample_poly
clean16 = resample_poly(y, 16000, sr).astype(np.float32)
rng = np.random.default_rng(0)
noise = rng.standard_normal(len(clean16)).astype(np.float32)
noise *= np.sqrt((clean16**2).mean() / (noise**2).mean()) * 10 ** (-0 / 20)  # 0 dB SNR
noisy = clean16 + noise
t0 = time.time()
enh = enhance(noisy[:16000 * 4], 16000)
dt = time.time() - t0
ref = clean16[:16000 * 4]
def snr(a, b): return 10 * np.log10((a**2).sum() / max(((a - b) ** 2).sum(), 1e-12))
print(f"SNR noisy={snr(ref, noisy[:len(ref)]):.2f}dB enhanced={snr(ref, enh):.2f}dB  (4s @16k in {dt:.2f}s on {dev})")
sf.write("/tmp/smoke_noisy.wav", noisy[:len(ref)], 16000)
sf.write("/tmp/smoke_enh.wav", enh, 16000)
