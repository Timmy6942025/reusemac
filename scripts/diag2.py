import sys, time
import numpy as np, soundfile as sf
sys.path.insert(0, "/Users/Timothy/reusemac")
from scipy.signal import resample_poly

y, sr = sf.read("/tmp/slice8.wav", dtype="float32")  # 48k stereo
mono48 = y.mean(axis=1).astype(np.float32)
mono16 = resample_poly(mono48, 16000, 48000).astype(np.float32)

from reusemac.backends_torch import TorchEnhancer
te = TorchEnhancer(scan_dtype="fp32")
t0 = time.time(); c48 = te(mono48, 48000); print(f"C torch48 single: {time.time()-t0:.1f}s", flush=True)
sf.write("/tmp/diagC.wav", c48, 48000)
t0 = time.time(); d16 = te(mono16, 16000); print(f"D torch16 single: {time.time()-t0:.1f}s", flush=True)
d48 = resample_poly(d16, 48000, 16000).astype(np.float32)
sf.write("/tmp/diagD.wav", d48, 48000)
print("done")
