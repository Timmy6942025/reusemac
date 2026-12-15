import json, time, sys
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/Users/Timothy/reusemac")
from reusemac.pytorch_model import SEMamba, associative_scan, loop_scan, cumsum_scan
from reusemac.stft import mag_phase_stft, mag_phase_istft
from scipy.signal import resample_poly
from safetensors.torch import load_file

cfg = json.load(open("weights/config.json"))
sd = load_file("weights/model.safetensors")
y, sr = sf.read("testdata/mic_test2.wav", dtype="float32")
clean16 = resample_poly(y, 16000, sr).astype(np.float32)[:16000 * 2]

# --- SSM-level scan shapes: time (B=162*, L=200*after/4=50?) use realistic post-encoder: T'=Tb
# 2s@16k: frames=400, T'=100, F'=162 -> time scan B=162 L=100 ; freq scan B=100 L=162
for (B, L) in [(162, 100), (100, 162)]:
    a = torch.rand(B, 256, 16, L, device="mps") * 0.9 + 0.05
    b = torch.randn(B, 256, 16, L, device="mps")
    loga = torch.log(a)
    for name, fn in [("assoc64", lambda: associative_scan(a, b, chunk=24)),
                     ("loop", lambda: loop_scan(a, b)),
                     ("cumsum16", lambda: cumsum_scan(loga, b, chunk=16)),
                     ("cumsum32", lambda: cumsum_scan(loga, b, chunk=32))]:
        fn(); torch.mps.synchronize()
        t0 = time.time()
        for _ in range(5): fn()
        torch.mps.synchronize()
        print(f"scan B={B} L={L} {name}: {(time.time()-t0)/5*1000:.1f} ms")

# correctness cumsum vs loop on random decaying a
a = torch.exp(-torch.rand(4, 8, 3, 50, device="mps") * 1.5)
b = torch.randn(4, 8, 3, 50, device="mps")
print("cumsum32 vs loop maxerr:", (cumsum_scan(torch.log(a), b, chunk=32) - loop_scan(a, b)).abs().max().item())

def run(mode, chunk, dtype=torch.float32):
    m = SEMamba(cfg, scan_chunk=chunk, scan_mode=mode).eval(); m.load_state_dict(sd)
    m = m.to("mps", dtype)
    t = torch.tensor(clean16[None, :], device="mps")
    mag, pha = mag_phase_stft(t, 16000)
    mag, pha = mag.to(dtype), pha.to(dtype)
    with torch.no_grad():
        amp, ph, _ = m(mag, pha)
        out = mag_phase_istft(amp.float(), ph.float(), 16000, length=t.shape[1])
    torch.mps.synchronize()
    return out[0].cpu().numpy()

refs = {}
for mode, chunk in [("loop", 64), ("assoc", 64), ("cumsum", 8), ("cumsum", 16), ("cumsum", 32)]:
    t0 = time.time(); out = run(mode, chunk); dt = time.time() - t0
    refs[mode + str(chunk)] = out
    print(f"model 2s@16k {mode} chunk={chunk}: {dt:.2f}s rms={np.sqrt((out**2).mean()):.4f}")
base = refs["loop64"]
for k, v in refs.items():
    print(k, "vs loop: maxabsdiff", np.abs(v - base).max(), "corr", np.corrcoef(v.ravel(), base.ravel())[0, 1])
