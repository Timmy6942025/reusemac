"""Core ML backend (experimental).

Loads a fixed-shape .mlpackage produced by scripts/export_coreml.py and runs
one chunk per predict() call (zero-padded/trimmed to the package's frame
count). Conversion is slow (the 120-scan graph is large) and the selective
scan cannot run on the ANE, so this backend is provided for completeness —
MLX is the recommended path. See README "Core ML / ANE notes".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .stft import mag_phase_istft_np, mag_phase_stft_np


class CoreMLEnhancer:
    def __init__(self, model_path: str | None = None, sr_hint: int | None = None):
        self.model_path = model_path
        self.sr = sr_hint
        self.model = None
        self.T_fixed = None
        self.F_expected = None
        if model_path:
            self.set_sr(sr_hint or 16000)

    def set_sr(self, sr: int):
        self.sr = sr
        if self.model_path:
            path = Path(self.model_path)
        else:
            here = Path(__file__).resolve().parent.parent
            cands = sorted((here / "models").glob(f"reuse_{sr}hz_*.mlpackage")) + \
                    sorted(Path.cwd().glob(f"models/reuse_{sr}hz_*.mlpackage"))
            if not cands:
                raise FileNotFoundError(
                    f"No Core ML package for {sr} Hz found. Export one with:\n"
                    f"  python scripts/export_coreml.py --sr {sr} --seconds 6\n"
                    "(conversion takes a while — see README)")
            path = cands[0]
        import coremltools as ct
        self.model = ct.models.MLModel(str(path))
        # fixed input shapes from spec: mag [1, F, T]
        try:
            inp = self.model.get_spec().description.input[0]
            shape = inp.type.multiArray.shape
            self.F_expected, self.T_fixed = int(shape[1]), int(shape[2])
        except Exception:
            self.T_fixed = int(6 * 200)
        self.n_chunks = 0
        self.seconds_done = 0.0

    def __call__(self, wav: np.ndarray, sr: int) -> np.ndarray:
        if self.model is None or self.sr != sr:
            self.set_sr(sr)
        wav = np.ascontiguousarray(wav, dtype=np.float32)
        mag, pha = mag_phase_stft_np(wav, sr)
        T = mag.shape[1]
        if T < self.T_fixed:
            mag = np.pad(mag, ((0, 0), (0, self.T_fixed - T)))
            pha = np.pad(pha, ((0, 0), (0, self.T_fixed - T)))
        elif T > self.T_fixed:
            mag, pha = mag[:, :self.T_fixed], pha[:, :self.T_fixed]
        out = self.model.predict({
            "mag": mag[None].astype(np.float32),
            "pha": pha[None].astype(np.float32),
        })
        amp = np.asarray(out["amp"])[0][:, :T]
        ph = np.asarray(out["pha"])[0][:, :T]
        m = np.expm1(np.maximum(amp, 0.0))
        amp[:, (m == 0).mean(axis=0) > 0.5] = 0
        self.n_chunks += 1
        self.seconds_done += len(wav) / sr
        return mag_phase_istft_np(amp, ph, sr, length=len(wav))
