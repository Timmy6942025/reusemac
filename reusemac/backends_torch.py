"""PyTorch backend (MPS on Apple Silicon, CPU fallback). Reference implementation.

Peak memory for one chunk at 16 kHz / 6 s window: ~150-300 MB total RSS on top
of the OS — comfortable in 8 GB. Weights fp32 (19 MB fp16 would break
InstanceNorm2d on MPS; scan tensors may be fp16 via scan_dtype).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from .pytorch_model import SEMamba
from .stft import mag_phase_istft, mag_phase_stft


def _weights_dir() -> Path:
    env = os.environ.get("REUSEMAC_WEIGHTS")
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve().parent.parent
    candidates += [Path.cwd() / "weights", here / "weights"]
    for c in candidates:
        if (c / "model.safetensors").exists():
            return c
    # fall back to HF cache / download
    from huggingface_hub import hf_hub_download
    d = Path(hf_hub_download("nvidia/NVIDIA-NemotronLabs-RE-USE", "model.safetensors")).parent
    return d


class TorchEnhancer:
    def __init__(self, device: str = "auto", scan_dtype: str = "fp32", weights_dir: str | None = None):
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)
        wd = Path(weights_dir) if weights_dir else _weights_dir()
        with open(wd / "config.json") as f:
            cfg = json.load(f)
        from safetensors.torch import load_file
        sd = load_file(str(wd / "model.safetensors"))
        sdt = torch.float16 if scan_dtype == "fp16" else torch.float32
        self.model = SEMamba(cfg, scan_mode="loop", scan_dtype=sdt)
        self.model.load_state_dict(sd, strict=True)
        self.model = self.model.to(self.device).eval()
        self.n_chunks = 0
        self.seconds_done = 0.0

    @torch.no_grad()
    def __call__(self, wav: np.ndarray, sr: int) -> np.ndarray:
        t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device=self.device)
        mag, pha = mag_phase_stft(t, sr)
        amp, ph, _ = self.model(mag, pha)
        # upstream "strange sweep artifact" suppression: zero frames that are
        # >50% exactly-zero magnitude bins.
        m = torch.expm1(torch.relu(amp))
        zp = (m == 0).float().mean(dim=1)
        amp[:, :, (zp > 0.5)[0]] = 0
        out = mag_phase_istft(amp, ph, sr, length=t.shape[1])
        self.n_chunks += 1
        self.seconds_done += len(wav) / sr
        return out[0].cpu().numpy().astype(np.float32)
