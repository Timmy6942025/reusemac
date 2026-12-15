"""MLX backend. Numpy STFT frontend (identical scaling to torch path) + MLX model."""
from __future__ import annotations

import os
from pathlib import Path

import mlx.core as mx
import numpy as np

from .mlx_model import SEMambaMLX, load_params
from .stft import mag_phase_istft_np, mag_phase_stft_np


def _weights_path() -> Path:
    env = os.environ.get("REUSEMAC_WEIGHTS")
    here = Path(__file__).resolve().parent.parent
    for c in ([Path(env)] if env else []) + [Path.cwd() / "weights", here / "weights"]:
        if (c / "model.safetensors").exists():
            return c / "model.safetensors"
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download("nvidia/NVIDIA-NemotronLabs-RE-USE", "model.safetensors"))


class MLXEnhancer:
    def __init__(self, dtype: str = "fp32", scan_dtype: str = "fp16"):
        # dtype: weight precision. scan_dtype: precision of scan tensors a/b/h.
        wdt = mx.float16 if dtype == "fp16" else mx.float32
        sdt = mx.float16 if scan_dtype == "fp16" else mx.float32
        P = load_params(str(_weights_path()), dtype=wdt)
        self.model = SEMambaMLX(P, scan_dtype=sdt)
        self.n_chunks = 0
        self.seconds_done = 0.0

    def enhance_mag_pha(self, mag: np.ndarray, pha: np.ndarray):
        return self.model(mag, pha)

    def __call__(self, wav: np.ndarray, sr: int) -> np.ndarray:
        wav = np.ascontiguousarray(wav, dtype=np.float32)
        mag, pha = mag_phase_stft_np(wav, sr)
        amp, ph = self.model(mag, pha)
        # upstream sweep-artifact suppression (numpy)
        m = np.expm1(np.maximum(amp, 0.0))
        zp = (m == 0).mean(axis=0)
        amp[:, zp > 0.5] = 0
        out = mag_phase_istft_np(amp, ph, sr, length=len(wav))
        self.n_chunks += 1
        self.seconds_done += len(wav) / sr
        return out
