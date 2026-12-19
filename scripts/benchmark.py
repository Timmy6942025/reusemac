"""Benchmark backends on a fixed window; report RTF and peak RSS.

Usage: python scripts/benchmark.py [--seconds 6] [--sr 16000] [--file testdata/mic_test2.wav]
Run each backend in its own process for honest RSS (pass --backend).
"""
import argparse
import sys
import time
from pathlib import Path

try:
    import resource  # not available on Windows
except ImportError:  # pragma: no cover
    resource = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np


def rss_gb():
    if resource is None:  # Windows
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mlx", "torch"], default="mlx")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--file", default="testdata/mic_test2.wav")
    ap.add_argument("--fp16-scan", action="store_true", default=True)
    args = ap.parse_args()

    import soundfile as sf
    from scipy.signal import resample_poly
    y, sr = sf.read(args.file, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != args.sr:
        y = resample_poly(y, args.sr, sr).astype(np.float32)
    n = int(args.seconds * args.sr)
    wav = np.tile(y, int(np.ceil(n / len(y))))[:n].astype(np.float32)

    if args.backend == "mlx":
        from reusemac.backends_mlx import MLXEnhancer
        enh = MLXEnhancer(dtype="fp32", scan_dtype="fp16" if args.fp16_scan else "fp32")
    else:
        from reusemac.backends_torch import TorchEnhancer
        enh = TorchEnhancer(scan_dtype="fp16" if args.fp16_scan else "fp32")

    base = rss_gb()
    enh(wav[:args.sr], args.sr)  # warmup (kernel compile / graph build)
    t0 = time.time()
    out = enh(wav, args.sr)
    dt = time.time() - t0
    print(f"backend={args.backend} sr={args.sr} window={args.seconds}s time={dt:.2f}s "
          f"RTF={dt/args.seconds:.2f} peakRSS={rss_gb():.2f}GB (delta {rss_gb()-base:.2f}GB) "
          f"out_rms={np.sqrt((out**2).mean()):.4f} finite={np.isfinite(out).all()}")


if __name__ == "__main__":
    main()
