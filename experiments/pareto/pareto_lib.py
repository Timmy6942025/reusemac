"""Shared helpers for the chunked speech-enhancement Pareto experiments.

Everything here lives under experiments/pareto/ and only *reads* the main
reusemac package. GOP: quality is SI-SDR against a single-pass 12 s reference;
compute is wall-clock seconds per 12 s of audio.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

ROOT = "/Users/Timothy/reusemac"
EXP = os.path.join(ROOT, "experiments", "pareto")
SR = 16000
DUR = 12.0
N = int(SR * DUR)
SLICE = os.path.join(EXP, "slice12s_16k.wav")
OUTDIR = os.path.join(EXP, "outputs")

os.makedirs(OUTDIR, exist_ok=True)


# ------------------------------------------------------------------ input
def make_slice():
    """12 s, 16 kHz mono speech slice from /tmp/slice8.wav (tiled)."""
    if os.path.exists(SLICE):
        return
    import soundfile as sf
    from scipy.signal import resample_poly

    if os.path.exists("/tmp/slice8.wav"):
        x, sr = sf.read("/tmp/slice8.wav", always_2d=True)
        x = x.mean(axis=1).astype(np.float64)
    else:  # synthesized fallback: voiced-ish AM chirp
        t = np.arange(int(8 * SR)) / SR
        x = 0.2 * np.sin(2 * np.pi * (150 + 40 * np.sin(2 * np.pi * 3 * t)) * t)
        x *= 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t) ** 2
        sr = SR
    if sr != SR:
        g = np.gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g)
    x = np.tile(x, int(np.ceil(N / len(x))))[:N].astype(np.float32)
    import soundfile as sf
    sf.write(SLICE, x, SR)


def load_slice() -> np.ndarray:
    make_slice()
    import soundfile as sf
    x, sr = sf.read(SLICE, dtype="float32")
    assert sr == SR and len(x) == N
    return x


def env_rms(x: np.ndarray, frame_s: float = 0.1) -> np.ndarray:
    fr = int(frame_s * SR)
    k = len(x) // fr
    return np.sqrt(np.mean(x[: k * fr].reshape(k, fr) ** 2, axis=1))


# ------------------------------------------------------------------ enhancer
_ENH: dict = {}


def get_enhancer(dtype: str, scan_dtype: str):
    key = (dtype, scan_dtype)
    if key not in _ENH:
        os.environ.setdefault("REUSEMAC_WEIGHTS", os.path.join(ROOT, "weights"))
        sys_path_add()
        from reusemac.backends_mlx import MLXEnhancer

        _ENH[key] = MLXEnhancer(dtype=dtype, scan_dtype=scan_dtype)
    return _ENH[key]


def sys_path_add():
    import sys

    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)


# ------------------------------------------------------------------ OLA
def hann(W: int) -> np.ndarray:
    return np.hanning(W).astype(np.float32)


def hann_clamped(W: int, floor: float = 1e-3) -> np.ndarray:
    return np.maximum(hann(W), np.float32(floor))


def make_weight_fn(kind: str, W: int, hop: int):
    """Return f(W) -> per-window weight array, or a positional variant.

    kind:
      'hann'      np.hanning(W) (what run_ola_engine uses)
      'hann_clamp' max(hann, 1e-3)
      'xf'        no averaging in the interior, linear crossfade only over
                  the hop overlap (requires hop < W; caller sets hop = W - X)
    """
    if kind == "hann":
        return hann
    if kind == "hann_clamp":
        return lambda w: hann_clamped(w)
    if kind == "xf":
        return None  # positional weights built inside ola()
    raise ValueError(kind)


def ola(inp: np.ndarray, windows, enhancer, sr: int, weight_kind: str,
        xfade: int = 0):
    """Copy of run_ola_engine with pluggable window weighting.

    Returns (out float32 [n], stats dict). Model calls are timed individually.
    """
    n = len(inp)
    W = windows[0].end - windows[0].start
    out = np.zeros(n, dtype=np.float32)
    wsum = np.zeros(n, dtype=np.float32)
    call_times = []
    skipped = 0
    for wi, win in enumerate(windows):
        a, b = max(win.start, 0), min(win.end, n)
        if b <= a:
            continue
        chunk = np.asarray(inp[a:b], dtype=np.float32)
        if win.skip:
            enhanced = chunk
            skipped += 1
        else:
            t0 = time.perf_counter()
            enhanced = np.asarray(enhancer(chunk, sr), dtype=np.float32)
            call_times.append(time.perf_counter() - t0)
            if len(enhanced) < len(chunk):
                enhanced = np.pad(enhanced, (0, len(chunk) - len(enhanced)))
            elif len(enhanced) > len(chunk):
                enhanced = enhanced[: len(chunk)]
        off = a - win.start
        if weight_kind == "xf":
            w = np.ones(b - a, dtype=np.float32)
            # head overlap with previous window
            if wi > 0:
                m = min(xfade, b - a)
                w[:m] = (np.arange(m, dtype=np.float32) + 0.5) / xfade
            # tail overlap with next window
            if wi < len(windows) - 1:
                m = min(xfade, b - a)
                w[b - a - m:] = (np.arange(m, 0, -1, dtype=np.float32) - 0.5) / xfade
        else:
            wf = hann(W) if weight_kind == "hann" else hann_clamped(W)
            w = wf[off: off + (b - a)]
        out[a:b] += enhanced * w
        wsum[a:b] += w
    out = (out / np.maximum(wsum, 1e-8)).astype(np.float32)
    return out, {
        "n_calls": len(call_times),
        "skipped": skipped,
        "call_times": call_times,
        "wsum_min": float(wsum.min()),
        "wsum_zero_frac": float((wsum == 0).mean()),
    }


# ------------------------------------------------------------------ runner
def variant_specs() -> dict:
    """name -> spec. window/hop in seconds; single=True bypasses OLA."""
    V = {}
    # single-pass references (whole 12 s in one model call)
    V["sp12_w32_s32"] = dict(single=True, dtype="fp32", scan="fp32")
    V["sp12_w32_s16"] = dict(single=True, dtype="fp32", scan="fp16")
    # 1) hop sweep at max precision
    for h in (12, 9, 6):
        V[f"ola_w12_h{h}_w32_s32"] = dict(window=12, hop=h, dtype="fp32", scan="fp32", weight="hann")
    # default precision (MLXEnhancer defaults: fp32 weights, fp16 scan)
    for h in (12, 9, 6):
        V[f"ola_w12_h{h}_w32_s16"] = dict(window=12, hop=h, dtype="fp32", scan="fp16", weight="hann")
    # 2) + 3) scan and weight dtype at w12/h6 (2x2; two already above)
    V["ola_w12_h6_w16_s32"] = dict(window=12, hop=6, dtype="fp16", scan="fp32", weight="hann")
    V["ola_w12_h6_w16_s16"] = dict(window=12, hop=6, dtype="fp16", scan="fp16", weight="hann")
    # 4) big-window reference
    V["ola_w24_h12_w32_s32"] = dict(window=24, hop=12, dtype="fp32", scan="fp32", weight="hann")
    # edge handling: Hann floor vs hop=window crossfade
    V["ola_w12_h12_clamp1e-3_w32_s32"] = dict(window=12, hop=12, dtype="fp32", scan="fp32", weight="hann_clamp")
    V["ola_w12_h12_xf50ms_w32_s32"] = dict(window=12, hop=11.95, dtype="fp32", scan="fp32", weight="xf", xfade=0.05)
    V["ola_w12_h6_clamp1e-3_w32_s32"] = dict(window=12, hop=6, dtype="fp32", scan="fp32", weight="hann_clamp")
    return V


def run_variant(name: str, reps: int = 1, silence_dbfs: float = -55.0) -> dict:
    sys_path_add()
    from reusemac.chunking import plan_windows

    spec = variant_specs()[name]
    x = load_slice()
    enh = get_enhancer(spec["dtype"], spec["scan"])
    times = []
    out = None
    stats = {}
    for _ in range(reps):
        t0 = time.perf_counter()
        if spec.get("single"):
            out = np.asarray(enh(x, SR), dtype=np.float32)
            stats = {"n_calls": 1, "skipped": 0, "call_times": [time.perf_counter() - t0],
                     "wsum_min": None, "wsum_zero_frac": None}
        else:
            W = int(round(spec["window"] * SR))
            hop = int(round(spec["hop"] * SR))
            wins = plan_windows(env_rms(x), SR, N, window_s=spec["window"],
                                hop_s=spec["hop"], silence_dbfs=silence_dbfs)
            xfade = int(round(spec.get("xfade", 0) * SR))
            out, stats = ola(x, wins, enh, SR, spec["weight"], xfade=xfade)
            stats["n_windows"] = len(wins)
        times.append(time.perf_counter() - t0)
    rec = dict(name=name, spec=spec, times=times,
               median_s=float(np.median(times)), reps=reps,
               audio_s=DUR, stats=stats, silence_dbfs=silence_dbfs)
    np.save(os.path.join(OUTDIR, name + ".npy"), out)
    with open(os.path.join(OUTDIR, name + ".json"), "w") as f:
        json.dump(rec, f, indent=1, default=str)
    return rec


# ------------------------------------------------------------------ metrics
def si_sdr(est: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SDR (zero-mean, optimal scale), dB."""
    e = np.asarray(est, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    e = e - e.mean()
    r = r - r.mean()
    a = np.dot(e, r) / (np.dot(r, r) + 1e-12)
    t = a * r
    noise = e - t
    return float(10 * np.log10((np.dot(t, t) + 1e-12) / (np.dot(noise, noise) + 1e-12)))
