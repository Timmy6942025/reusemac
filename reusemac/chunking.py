"""Long-file engine: silence-aware chunk planning + streaming overlap handling.

Strategy (why not NVIDIA's chunk script):
- The model was trained on <10 s clips, so we never feed it more than
  `core + 2*ctx` seconds (≈6 s by default) — peak RAM is *independent* of file
  length (a 3-hour file uses the same memory as a 5-second one).
- Each chunk is enhanced with real audio context on both sides, then only the
  core is kept; a 30 ms raised-cosine blend at each boundary hides the seam.
- Nominal cut points are moved to nearby RMS minima (quietest 100 ms frame
  within ±0.75 s) so seams land in low-energy moments, not mid-phoneme.
- Near-silent cores (below a conservative −55 dBFS RMS) skip the model
  entirely and pass through — huge saving on real recordings with pauses,
  and ∞-safe because the model outputs ≈silence there anyway.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Segment:
    start: int        # processing window start (incl. left context)
    end: int          # processing window end (incl. right context)
    core_start: int
    core_end: int
    skip: bool = False


def plan_segments(env_rms: np.ndarray, sr: int, n_samples: int,
                  core_s: float = 4.0, ctx_s: float = 1.0,
                  env_frame_s: float = 0.1,
                  silence_dbfs: float = -55.0,
                  search_s: float = 0.75) -> list[Segment]:
    env_per_frame = max(1, int(round(env_frame_s * sr)))
    core = int(core_s * sr)
    ctx = int(ctx_s * sr)
    search = int(search_s * sr)

    def rms_at(sample_pos: int) -> float:
        f = min(max(sample_pos // env_per_frame, 0), len(env_rms) - 1) if len(env_rms) else 0
        return float(env_rms[f]) if len(env_rms) else 0.0

    def find_minima(lo: int, hi: int, nominal: int) -> int:
        """Move a boundary to the quietest nearby frame — but only if it is
        significantly quieter than the nominal position. (Always moving to the
        minimum makes boundaries migrate into pauses, contaminating both
        neighbouring segments with speech edges and defeating silence-skip.)"""
        if not len(env_rms):
            return nominal
        def smoothed(f: int) -> float:
            return float(np.min(env_rms[max(0, f - 1):f + 2]))

        f0 = max(lo // env_per_frame, 0)
        f1 = min(hi // env_per_frame, len(env_rms) - 1)
        fn = min(max(nominal // env_per_frame, 0), len(env_rms) - 1)
        if smoothed(fn) <= 1e-12:
            return nominal
        best_pos, best_val = nominal, np.inf
        for f in range(f0, f1 + 1):
            v = smoothed(f)
            if v < best_val:
                best_val, best_pos = v, f * env_per_frame
        if best_val >= 0.5 * smoothed(fn):
            return nominal
        return min(max(best_pos, lo), hi)

    bounds = [0]
    pos = core
    while pos < n_samples - sr // 4:  # last core at least 0.25 s, else merge into prev
        bounds.append(find_minima(max(pos - search, bounds[-1] + sr // 2),
                                  min(pos + search, n_samples), pos))
        pos += core
    bounds.append(n_samples)

    thr = 10 ** (silence_dbfs / 20.0)
    segs: list[Segment] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if len(env_rms):
            f0 = min(a // env_per_frame, len(env_rms) - 1)
            f1 = min(max((b - 1) // env_per_frame, f0), len(env_rms) - 1)
            core_rms = float(np.max(env_rms[f0:f1 + 1]))
        else:
            core_rms = 0.0
        segs.append(Segment(
            start=max(0, a - ctx), end=min(n_samples, b + ctx),
            core_start=a, core_end=b, skip=core_rms < thr,
        ))
    return segs


@dataclass
class Window:
    start: int   # may be negative (virtual padding at file head)
    end: int     # may exceed n_samples
    skip: bool = False


def plan_windows(env_rms: np.ndarray, sr: int, n_samples: int,
                 window_s: float = 6.0, hop_s: float = 3.0,
                 env_frame_s: float = 0.1,
                 silence_dbfs: float = -55.0) -> list[Window]:
    """50%-overlap Hann windows covering [0, n_samples] (with virtual head/tail
    windows so coverage weight is ~1 everywhere, including the edges)."""
    W = int(round(window_s * sr))
    hop = max(1, int(round(hop_s * sr)))
    env_per_frame = max(1, int(round(env_frame_s * sr)))
    thr = 10 ** (silence_dbfs / 20.0)
    windows: list[Window] = []
    s = -(W // 2)
    while s < n_samples:
        a, b = max(s, 0), min(s + W, n_samples)
        skip = False
        if len(env_rms) and b > a:
            f0 = min(a // env_per_frame, len(env_rms) - 1)
            f1 = min(max((b - 1) // env_per_frame, f0), len(env_rms) - 1)
            skip = float(np.max(env_rms[f0:f1 + 1])) < thr
        windows.append(Window(start=s, end=s + W, skip=skip))
        s += hop
    return windows


def run_ola_engine(inp, out: np.memmap, sr: int, windows: list[Window],
                   enhancer, progress=None):
    """Hann overlap-add accumulation (upstream inference_chunk style).

    inp/out: 1-D float32 array-like of length n (memmap). Window-sum lives in a
    temp memmap so RAM stays bounded for multi-hour files.
    """
    import os
    import tempfile

    n = len(out)
    W = windows[0].end - windows[0].start if windows else 0
    hann_full = np.hanning(W).astype(np.float32) if W > 1 else np.ones(1, dtype=np.float32)
    # np.hanning has zero endpoints; the half-window head offset keeps coverage ~1.
    fd, wsum_path = tempfile.mkstemp(prefix="reusemac_wsum_", suffix=".raw")
    os.close(fd)
    wsum = np.memmap(wsum_path, dtype=np.float32, mode="w+", shape=n)
    try:
        out[:] = 0
        covered = 0
        for win in windows:
            a, b = max(win.start, 0), min(win.end, n)
            if b <= a:
                continue
            chunk = np.asarray(inp[a:b], dtype=np.float32)
            if win.skip:
                enhanced = chunk
            else:
                enhanced = np.asarray(enhancer(chunk, sr), dtype=np.float32)
                if len(enhanced) < len(chunk):
                    enhanced = np.pad(enhanced, (0, len(chunk) - len(enhanced)))
                elif len(enhanced) > len(chunk):
                    enhanced = enhanced[:len(chunk)]
            off = a - win.start
            w = hann_full[off:off + (b - a)]
            out[a:b] += enhanced * w
            wsum[a:b] += w
            covered = max(covered, b)
            if progress is not None:
                progress(min(covered / max(n, 1), 1.0))
        out.flush()
        # finalize: divide by window sum in blocks (bounded RAM)
        blk = 1 << 20
        for s0 in range(0, n, blk):
            s1 = min(n, s0 + blk)
            ws = np.asarray(wsum[s0:s1])
            out[s0:s1] = (np.asarray(out[s0:s1]) / np.maximum(ws, 1e-8)).astype(np.float32)
        out.flush()
    finally:
        del wsum
        try:
            os.unlink(wsum_path)
        except OSError:
            pass
    return out


def run_engine(inp: np.memmap, out: np.memmap, sr: int,
               segments: list[Segment], enhancer, progress=None):
    """Enhance memmap'd mono float32 `inp` into `out` (same length), streaming."""
    n = len(inp)
    xf = min(int(0.03 * sr), int(0.5 * sr))  # 30 ms blend
    w = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 2 * xf))).astype(np.float32) if xf > 0 else None

    for i, seg in enumerate(segments):
        chunk = np.asarray(inp[seg.start:seg.end], dtype=np.float32)
        if seg.skip:
            enhanced = chunk
        else:
            enhanced = np.asarray(enhancer(chunk, sr), dtype=np.float32)
            if len(enhanced) < len(chunk):
                enhanced = np.pad(enhanced, (0, len(chunk) - len(enhanced)))
            elif len(enhanced) > len(chunk):
                enhanced = enhanced[:len(chunk)]
        lo = seg.core_start - seg.start
        hi = seg.core_end - seg.start
        out[seg.core_start:seg.core_end] = enhanced[lo:hi]
        out.flush()
        # Blend zone straddling the left boundary with previous segment's output.
        if i > 0 and xf > 0 and seg.core_start - xf >= 0:
            zs, ze = seg.core_start - xf, seg.core_start + xf
            prev = np.asarray(out[zs:ze], dtype=np.float32)
            cur = enhanced[zs - seg.start:ze - seg.start]
            out[zs:ze] = (prev * (1 - w) + cur * w).astype(np.float32)
            out.flush()
        if progress is not None:
            progress(seg.core_end / max(n, 1))
    return out
