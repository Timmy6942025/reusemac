import json, time, sys, resource
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/Users/Timothy/reusemac")
from reusemac.pytorch_model import SEMamba
from reusemac.stft import mag_phase_stft, mag_phase_istft
from scipy.signal import resample_poly
from safetensors.torch import load_file

cfg = json.load(open("weights/config.json"))
y, sr = sf.read("testdata/mic_test2.wav", dtype="float32")
clean16 = resample_poly(y, 16000, sr).astype(np.float32)[:16000 * 4]

def run(model, wav, s, dev):
    t = torch.tensor(wav[None, :], device=dev)
    mag, pha = mag_phase_stft(t, s)
    with torch.no_grad():
        amp, ph, _ = model(mag, pha)
        out = mag_phase_istft(amp, ph, s, length=t.shape[1])
    if dev.type == "mps": torch.mps.synchronize()
    return out[0].cpu().numpy()

def sync(dev):
    if dev.type == "mps": torch.mps.synchronize()

sd = load_file("weights/model.safetensors")
for devname in ["mps", "cpu"]:
    dev = torch.device(devname)
    for dtype, label in [(torch.float32, "fp32"), (torch.float16, "fp16")]:
        if devname == "cpu" and dtype == torch.float16: continue
        m = SEMamba(cfg).eval()
        m.load_state_dict(sd)
        m = m.to(dev, dtype)
        if devname == "cpu" and dtype == torch.float32:
            pass
        # warmup short
        try:
            run(m, clean16[:16000], 16000, dev); sync(dev)
        except Exception as e:
            print(devname, label, "warmup fail", e); continue
        t0 = time.time(); out = run(m, clean16, 16000, dev); sync(dev)
        dt = time.time() - t0
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"{devname} {label} 16k 4s: {dt:.2f}s  RTF={dt/4:.2f}  rms_out={np.sqrt((out**2).mean()):.4f} peakRSS={rss:.2f}GB")
        del m, out
        if devname == "mps": torch.mps.empty_cache()
