"""Modal GPU app for REUSEmac.

Runs the same RE-USE pipeline on server GPUs with NVIDIA's fused mamba_ssm
kernel. The local side (your Mac) decodes input audio to raw float32, ships it
to the GPU function, and encodes the returned samples with ffmpeg.

    modal run modal_app.py --input in.wav --output out.wav
    modal run modal_app.py --input in.wav --output out.wav --gpu A100-40GB
    modal run modal_app.py --input in.wav --output out.wav --window 24 --hop 12

The first run builds the image (~10 min, cached afterwards).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import modal

app = modal.App("reusemac-server")

CUDA_VERSION = "12.4.1"
TORCH_VERSION = "2.5.1"

image = (
    modal.Image.from_registry(f"nvidia/cuda:{CUDA_VERSION}-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy<2", "safetensors", "huggingface_hub", "soundfile", "scipy", "einops", "ninja", "packaging", "wheel", "setuptools")
    # Prebuilt wheels (pip-installed torch -> cxx11abiFALSE). Compiling from
    # source in the image failed repeatedly; these match cu124/torch2.5/cp311.
    .pip_install(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
        "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
    )
    .pip_install("transformers==4.44.2")
    .run_commands('python -c "import causal_conv1d, mamba_ssm; print(\'mamba ok\', mamba_ssm.__version__)"')
    .add_local_python_source("reusemac")
    .add_local_file("weights/model.safetensors", remote_path="/root/weights/model.safetensors")
    .add_local_file("weights/config.json", remote_path="/root/weights/config.json")
)


@app.function(image=image, gpu="L4", timeout=1800, scaledown_window=240)
def enhance_remote(raw: bytes, sr: int, window: float = 24.0, hop: float = 12.0,
                   silence_skip: bool = True, amp: str = "none", compile: bool = False) -> bytes:
    """raw float32 mono samples @ sr -> enhanced float32 mono samples @ sr."""
    import numpy as np

    from reusemac.backends_cuda import CudaEnhancer
    from reusemac.chunking import plan_windows, run_ola_engine

    wav = np.frombuffer(raw, dtype=np.float32)
    enhancer = CudaEnhancer(weights_dir="/root/weights", amp=amp, compile=compile)
    f = int(0.1 * sr)
    m = len(wav) // f
    env = np.sqrt((wav[: m * f].reshape(m, f) ** 2).mean(axis=1)) if m else np.array([1.0], np.float32)
    windows = plan_windows(env, sr, len(wav), window_s=window, hop_s=hop,
                           silence_dbfs=-55.0 if silence_skip else -200.0)
    out = np.empty(len(wav), dtype=np.float32)
    run_ola_engine(wav, out, sr, windows, enhancer)
    return out.tobytes()


@app.function(image=image, gpu="L40S", timeout=900)
def probe_batch() -> str:
    """Does batching multiple windows per forward improve GPU utilization?"""
    import time

    import numpy as np
    import torch

    from reusemac.backends_cuda import CudaEnhancer

    enh = CudaEnhancer(weights_dir="/root/weights")
    F, T = 961, 1440  # one 12 s window at 48 kHz
    lines = []
    for bs in (1, 2, 4):
        try:
            mag = torch.randn(bs, F, T, device="cuda")
            pha = torch.randn(bs, F, T, device="cuda")
            with torch.no_grad():
                for _ in range(2):
                    enh.model(mag, pha)
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(3):
                    enh.model(mag, pha)
                torch.cuda.synchronize()
            dt = (time.time() - t0) / 3
            lines.append(f"batch={bs}: {dt*1000:.0f} ms ({dt/bs*1000:.0f} ms/window)")
            del mag, pha
            torch.cuda.empty_cache()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            lines.append(f"batch={bs}: OOM")
    for ln in lines:
        print(ln, flush=True)
    return None


@app.local_entrypoint()
def main(
    input: str,
    output: str,
    sr: int = 48000,
    window: float = 24.0,
    hop: float = 12.0,
    gpu: str = "L4",
    mono: bool = False,
    silence_skip: bool = True,
    amp: str = "none",
    compile: bool = False,
):
    import time

    from reusemac.audio import decode_to_raw, encode_from_raw, probe, temp_raw_path

    info = probe(input)
    raw_in = temp_raw_path("in")
    try:
        # v1: mono on the server (per-channel stereo = two calls)
        _, _, n = decode_to_raw(input, raw_in, sr, channels=1)
        data = Path(raw_in).read_bytes()
        t0 = time.time()
        fn = enhance_remote.with_options(gpu=gpu) if gpu != "L4" else enhance_remote
        res = fn.remote(data, sr, window, hop, silence_skip, amp, compile)
        dt = time.time() - t0
        raw_out = temp_raw_path("out")
        Path(raw_out).write_bytes(res)
        encode_from_raw(raw_out, output, sample_rate=sr, channels=1,
                        out_sample_rate=info.sample_rate)
        dur = n / sr
        print(f"done: {dur:.1f}s audio in {dt:.1f}s wall (RTF {dt/dur:.3f}) on {gpu} -> {output}")
    finally:
        for p in (raw_in,):
            try:
                os.unlink(p)
            except OSError:
                pass
