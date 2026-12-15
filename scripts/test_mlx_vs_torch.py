import json, sys, time
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/Users/Timothy/reusemac")
from reusemac.pytorch_model import SEMamba
from reusemac.stft import mag_phase_stft, mag_phase_istft, mag_phase_stft_np, mag_phase_istft_np
from reusemac.backends_torch import TorchEnhancer
from reusemac.backends_mlx import MLXEnhancer
from scipy.signal import resample_poly

y, sr = sf.read("testdata/mic_test2.wav", dtype="float32")
c16 = resample_poly(y, 16000, sr).astype(np.float32)
w = c16[:16000 * 2]

# numpy STFT sanity vs torch
mag_n, pha_n = mag_phase_stft_np(w, 16000)
t = torch.tensor(w[None, :])
mag_t, pha_t = mag_phase_stft(t, 16000)
print("stft mag maxdiff:", np.abs(mag_n - mag_t[0].numpy()).max(),
      "pha maxdiff:", np.abs(pha_n - pha_t[0].numpy()).max())
rec = mag_phase_istft_np(np.expm1(np.maximum(mag_n, 0)) * 0 + mag_n, pha_n, 16000, length=len(w))
# (istft_np expects compressed mag like torch path: pass mag_n through its expm1(relu))
rec2 = mag_phase_istft_np(mag_n, pha_n, 16000, length=len(w))
print("numpy stft->istft corr:", np.corrcoef(rec2, w)[0, 1])

te = TorchEnhancer(scan_dtype="fp32")
t0 = time.time(); out_t = te(w, 16000); print(f"torch 2s: {time.time()-t0:.2f}s")

for dtype, sdt in [("fp32", "fp32"), ("fp32", "fp16"), ("fp16", "fp16")]:
    me = MLXEnhancer(dtype=dtype, scan_dtype=sdt)
    t0 = time.time(); out_m = me(w, 16000); dt = time.time() - t0
    t0 = time.time(); out_m = me(w, 16000); dt = time.time() - t0
    print(f"mlx w={dtype} scan={sdt}: {dt:.2f}s corr_vs_torch={np.corrcoef(out_m, out_t)[0,1]:.6f} "
          f"maxdiff={np.abs(out_m-out_t).max():.5f} rms={np.sqrt((out_m**2).mean()):.4f}")
    del me
