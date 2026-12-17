"""Independent check of the MLX port against NVIDIA's model exported to ONNX."""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import onnxruntime as ort

ROOT = Path("/Users/Timothy/reusemac")
sys.path.insert(0, str(ROOT))
from scipy.signal import resample_poly
from reusemac.stft import mag_phase_stft_np, mag_phase_istft_np


def si_sdr(x, ref):
    x, ref = np.asarray(x, np.float64).ravel(), np.asarray(ref, np.float64).ravel()
    n = min(len(x), len(ref))
    x, ref = x[:n], ref[:n]
    a = np.dot(x, ref) / max(np.dot(ref, ref), 1e-12)
    e = x - a * ref
    return 10 * np.log10(max(np.sum((a * ref) ** 2), 1e-12) / max(np.sum(e ** 2), 1e-12))


y, sr = sf.read("/tmp/slice8.wav", dtype="float32")
mono16 = resample_poly(y.mean(axis=1), 16000, 48000).astype(np.float32)
w = mono16[: 16000 * 5]
mag, pha = mag_phase_stft_np(w, 16000)
out = Path(__file__).parent / "outputs"
out.mkdir(exist_ok=True)

sess = ort.InferenceSession(str(Path(__file__).parent / "reuse.onnx"), providers=["CPUExecutionProvider"])
t0 = time.time()
amp_g, pha_g = sess.run(None, {"mag": mag[None].astype(np.float32), "pha": pha[None].astype(np.float32)})
print(f"onnx cpu: {time.time() - t0:.1f}s", flush=True)
np.save(out / "onnx_mag.npy", amp_g[0])
np.save(out / "onnx_pha.npy", pha_g[0])

from reusemac.backends_mlx import MLXEnhancer  # noqa: E402
me = MLXEnhancer(dtype="fp32", scan_dtype="fp32")
amp, ph = me.enhance_mag_pha(mag, pha)
np.save(out / "ours_mag.npy", amp)
np.save(out / "ours_pha.npy", ph)

amp_g, pha_g = amp_g[0], pha_g[0]
print(f"mag  SI-SDR ours vs onnx: {si_sdr(amp, amp_g):.2f} dB  maxdiff={np.abs(amp - amp_g).max():.4f}")
print(f"phase corr: {np.corrcoef(ph.ravel(), pha_g.ravel())[0, 1]:.6f}")
w_onnx = mag_phase_istft_np(amp_g, pha_g, 16000, length=len(w))
w_ours = mag_phase_istft_np(amp, ph, 16000, length=len(w))
print(f"waveform SI-SDR ours vs onnx: {si_sdr(w_ours, w_onnx):.2f} dB")
sf.write(out / "ref_onnx.wav", w_onnx, 16000)
sf.write(out / "ref_ours.wav", w_ours, 16000)
