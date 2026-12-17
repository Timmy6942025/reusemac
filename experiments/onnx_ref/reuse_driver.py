# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
#
# Numpy driver for the RE-USE ONNX exports. The STFT/iSTFT settings, the "sweep artifact" fix and the chunked
# overlap-add follow NVIDIA's RE-USE inference code (models/stfts.py and inference_chunk.py in
# nvidia/NVIDIA-NemotronLabs-RE-USE), rewritten in numpy so that no PyTorch is needed.
"""Run the RE-USE ONNX export on audio of any length with numpy + ONNX Runtime.

    import soundfile as sf, onnxruntime as ort
    from reuse_driver import ReuseOnnx, pick_model
    path = pick_model(".")          # reuse_la.onnx on ONNX Runtime >= 1.25, else reuse.onnx
    model = ReuseOnnx(ort.InferenceSession(path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]))
    noisy, sr = sf.read("noisy.wav", dtype="float32")      # mono, 16 kHz
    sf.write("enhanced.wav", model.enhance(noisy), 16000)

Per chunk (fixed length, 5 s = 80000 samples by default, read from the model's metadata):
  1. STFT: n_fft = win = 640, hop 80, periodic Hann window, centred with reflect padding (torch.stft
     defaults used by NVIDIA's code); magnitude compressed with log1p.
  2. the model (reuse_la.onnx, reuse.onnx or reuse_mamba2.onnx; all have the same interface):
     (mag, pha) -> (amp_g, pha_g), each [1, 321, frames].
  3. Silence frames in which more than half the bins are exactly zero after expm1(relu(amp_g)) (NVIDIA's
     fix for a "strange sweep artifact").
  4. iSTFT (torch.istft semantics), trimmed or padded with 1e-8 to the chunk length.
Chunks start every ``hop_portion`` x chunk samples (default 0.5); the last chunk is aligned to the end of the
audio. Chunks are weighted with a Hann window (clamped at 1e-7), summed and divided by the summed window.
Audio shorter than one chunk is zero-padded to a chunk and trimmed back.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

META_KEY = "lanspeech.reuse"
MIN_ORT_LINEAR_ATTENTION = (1, 25)  # com.microsoft::LinearAttention (CPU and CUDA kernels): 1.24 cannot load it, 1.25 can


def ort_has_linear_attention() -> bool:
    """True if the installed ONNX Runtime can load graphs that use com.microsoft::LinearAttention."""
    import onnxruntime as ort
    try:
        major, minor = (int(v) for v in ort.__version__.split(".")[:2])
    except ValueError:
        return False
    return (major, minor) >= MIN_ORT_LINEAR_ATTENTION


def pick_model(repo_dir: str, fast: str = "reuse_la.onnx", portable: str = "reuse.onnx") -> str:
    """Path of the fast LinearAttention export if this ONNX Runtime supports it, else of the portable export
    (same network and outputs, standard operators only, much slower)."""
    fast_path, portable_path = os.path.join(repo_dir, fast), os.path.join(repo_dir, portable)
    if ort_has_linear_attention() and os.path.exists(fast_path):
        return fast_path
    return portable_path


def hann(n: int) -> np.ndarray:
    """Periodic Hann window, identical to torch.hann_window(n)."""
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)


def stft(x: np.ndarray, n_fft: int, hop: int, window: np.ndarray) -> np.ndarray:
    """torch.stft(center=True, pad_mode='reflect', onesided=True) of 1-D x -> complex [n_fft//2+1, frames]."""
    xp = np.pad(x, n_fft // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop]
    return np.fft.rfft(frames * window, axis=1).T


def istft(spec: np.ndarray, n_fft: int, hop: int, window: np.ndarray) -> np.ndarray:
    """torch.istft(center=True), no ``length``: windowed overlap-add divided by the summed squared window."""
    frames = np.fft.irfft(spec.T, n=n_fft, axis=1) * window
    n = n_fft + hop * (frames.shape[0] - 1)
    out = np.zeros(n, np.float64)
    wsum = np.zeros(n, np.float64)
    w2 = window.astype(np.float64) ** 2
    for i, f in enumerate(frames):
        out[i * hop:i * hop + n_fft] += f
        wsum[i * hop:i * hop + n_fft] += w2
    half = n_fft // 2
    out, wsum = out[half:n - half], wsum[half:n - half]
    return (out / np.where(wsum > 1e-11, wsum, 1.0)).astype(np.float32)


class ReuseOnnx:
    """RE-USE speech enhancement with an onnxruntime.InferenceSession of reuse.onnx (16 kHz, mono)."""

    def __init__(self, session, hop_portion: float = 0.5):
        self.session = session
        meta = json.loads(session.get_modelmeta().custom_metadata_map.get(META_KEY, "{}"))
        self.sample_rate = meta.get("sample_rate", 16000)
        self.n_fft, self.hop = meta.get("n_fft", 640), meta.get("hop", 80)
        self.window = hann(meta.get("win", 640))
        self.chunk = meta.get("chunk_samples", 80000)
        self.hop_portion = hop_portion

    def enhance_chunk(self, x: np.ndarray) -> np.ndarray:
        """Enhance exactly one chunk (len(x) == self.chunk)."""
        spec = stft(x, self.n_fft, self.hop, self.window)
        mag = np.log1p(np.abs(spec)).astype(np.float32)[None]
        pha = np.angle(spec).astype(np.float32)[None]
        amp_g, pha_g = self.session.run(["amp_g", "pha_g"], {"mag": mag, "pha": pha})
        lin = np.expm1(np.maximum(amp_g[0], 0.0))
        lin[:, (lin == 0).mean(0) > 0.5] = 0.0
        y = istft(lin * np.exp(1j * pha_g[0]), self.n_fft, self.hop, self.window)
        if len(y) >= len(x):
            return y[: len(x)]
        return np.concatenate([y, np.full(len(x) - len(y), 1e-8, np.float32)])

    def enhance(self, audio: np.ndarray) -> np.ndarray:
        """Enhance mono float32 audio at 16 kHz of any length; returns the same length."""
        x = np.ascontiguousarray(audio, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("pass mono audio (1-D array)")
        total, chunk = len(x), self.chunk
        if total < chunk:
            return self.enhance_chunk(np.pad(x, (0, chunk - total)))[:total]
        step = int(self.hop_portion * chunk)
        weight = np.maximum(hann(chunk), 1e-7)
        out = np.zeros(total, np.float32)
        wsum = np.zeros(total, np.float32)
        n_chunks = max(1, math.ceil((total - chunk) / step) + 1)
        for i in range(n_chunks):
            sl = slice(i * step, i * step + chunk) if i < n_chunks - 1 else slice(total - chunk, total)
            out[sl] += self.enhance_chunk(x[sl]) * weight
            wsum[sl] += weight
        return out / wsum
