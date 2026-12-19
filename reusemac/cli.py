"""REUSEmac CLI: `reusemac enhance in.wav out.wav` (any ffmpeg-readable input)."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from . import __version__
from .audio import analyze, decode_to_raw, encode_from_raw, probe, recommend_sr, temp_raw_path
from .chunking import plan_windows, run_ola_engine

PRESETS = {
    # Window size is the quality knob (SI-SDR vs single-pass, 16 kHz speech):
    # 6 s -> 25.0 dB, 12 s -> 32.7 dB, 24 s -> 37.6 dB on a 30 s file.
    # quality: adaptive sr (native, or 48 kHz for band-limited input so
    # bandwidth extension can restore air) + 24 s windows.
    "quality": dict(sr="adaptive", window=24.0, hop=12.0, silence=True),
    # laptop: 8 GB-friendly / speed — 16 kHz (~3x cheaper than 48 kHz), 12 s.
    "laptop": dict(sr="auto", window=12.0, hop=6.0, silence=True),
    "fast": dict(sr="8000", window=12.0, hop=6.0, silence=True),
}


def _resolve_sr(spec: str, native_sr: int, path: str | None = None) -> int:
    if spec == "adaptive":
        if path is None:
            return native_sr
        sr, why = recommend_sr(analyze(path))
        print(f"analyze: {why}", file=sys.stderr)
        return sr
    if spec == "native":
        return native_sr
    if spec == "auto":
        return 16000 if native_sr > 24000 else native_sr
    return int(spec)


def _make_enhancer(backend: str, args):
    if backend == "torch":
        from .backends_torch import TorchEnhancer
        return TorchEnhancer(device=args.device, scan_dtype=args.scan_dtype)
    if backend == "mlx":
        from .backends_mlx import MLXEnhancer
        return MLXEnhancer(dtype=getattr(args, "mlx_dtype", "fp32"), scan_dtype=args.scan_dtype)
    if backend == "coreml":
        from .backends_coreml import CoreMLEnhancer
        return CoreMLEnhancer(model_path=args.coreml_model, sr_hint=None)
    raise ValueError(f"unknown backend {backend!r}")


def cmd_enhance(args) -> int:
    preset = dict(PRESETS[args.preset])
    if args.sr:
        preset["sr"] = args.sr
    if args.chunk:
        preset["window"] = args.chunk
    if getattr(args, "window", None):
        preset["window"] = args.window
    if args.hop:
        preset["hop"] = args.hop
    if args.no_silence_skip:
        preset["silence"] = False

    info = probe(args.input)
    target_sr = _resolve_sr(str(preset["sr"]), info.sample_rate, args.input)
    # Upstream/HF-Space behaviour for stereo input is per-channel processing
    # (channels become a batch). --mono forces a mean mixdown instead.
    if args.mono:
        dual = False
    elif args.dual:
        dual = info.channels > 1
    else:
        dual = info.channels > 1
    nch = info.channels if dual else 1

    t0 = time.time()
    raw_in = temp_raw_path("in")
    raw_out = temp_raw_path("out")
    col_temps: list[str] = []
    try:
        _, env, n_frames = decode_to_raw(args.input, raw_in, target_sr, channels=nch)
        if n_frames == 0:
            print("error: input decoded to zero samples", file=sys.stderr)
            return 1
        if args.verbose:
            print(f"input: {info.sample_rate} Hz x{info.channels}ch -> processing at "
                  f"{target_sr} Hz x{nch}ch, {n_frames/target_sr:.1f}s", file=sys.stderr)

        silence_db = -55.0 if preset["silence"] else -200.0
        windows = plan_windows(env, target_sr, n_frames, window_s=preset["window"],
                               hop_s=preset["hop"], silence_dbfs=silence_db)
        skipped = sum(1 for w in windows if w.skip)
        if args.verbose:
            print(f"windows: {len(windows)} (window {preset['window']}s hop {preset['hop']}s), "
                  f"silence-skipped: {skipped}", file=sys.stderr)

        enhancer = _make_enhancer(args.backend, args)
        # CoreML enhancer needs the target sr to pick/build its chunk model:
        if args.backend == "coreml" and hasattr(enhancer, "set_sr"):
            enhancer.set_sr(target_sr)

        progress_path = args.output + ".progress"

        def progress(frac: float):
            # visible in Finder while a long run is in flight
            try:
                with open(progress_path, "w") as fh:
                    fh.write(f"{frac*100:.1f}%\n")
            except OSError:
                pass
            if args.verbose:
                print(f"\r  {frac*100:5.1f}%", end="", file=sys.stderr, flush=True)

        inp = np.memmap(raw_in, dtype=np.float32, mode="r")
        out = None
        if dual:
            inp = inp.reshape(n_frames, nch)
            out = np.memmap(raw_out, dtype=np.float32, mode="w+", shape=inp.shape)
            for c in range(nch):
                col_in = np.array(inp[:, c], dtype=np.float32)
                col_tmp = temp_raw_path(f"out_c{c}")
                col_temps.append(col_tmp)
                col_out = np.memmap(col_tmp, dtype=np.float32, mode="w+", shape=n_frames)
                run_ola_engine(col_in, col_out, target_sr, windows, enhancer,
                               lambda frac, c=c: progress((c + frac) / nch))
                out[:, c] = col_out
                del col_out
            out.flush()
            del out
        else:
            out = np.memmap(raw_out, dtype=np.float32, mode="w+", shape=n_frames)
            run_ola_engine(inp, out, target_sr, windows, enhancer, progress)
            out.flush()
            del out
        if args.verbose:
            print(file=sys.stderr)

        encode_from_raw(raw_out, args.output, sample_rate=target_sr, channels=nch,
                        n_frames=n_frames, out_sample_rate=info.sample_rate,
                        expected_out_frames=int(round(n_frames * info.sample_rate / target_sr)))
        del inp, out  # release memmaps before the finally-block cleanup (Windows locks open files)
        dt = time.time() - t0
        dur = n_frames / target_sr
        if args.verbose:
            print(f"done in {dt:.1f}s for {dur:.1f}s audio (RTF {dt/max(dur,1e-9):.2f}) "
                  f"backend={args.backend}", file=sys.stderr)
        return 0
    finally:
        cleanup = (raw_in, raw_out, *col_temps, args.output + ".progress")
        for attempt in range(2):
            failed = []
            for p in cleanup:
                try:
                    os.unlink(p)
                except FileNotFoundError:
                    pass
                except OSError:
                    failed.append(p)
            cleanup = tuple(failed)
            if not cleanup:
                break
            # Windows keeps files locked until the last memmap is garbage collected
            import gc
            gc.collect()
            if attempt == 1:
                for p in cleanup:
                    print(f"warning: could not remove temp file {p}", file=sys.stderr)


def cmd_analyze(args) -> int:
    a = analyze(args.input)
    sr, why = recommend_sr(a)
    print(f"file:        {args.input}")
    print(f"duration:    {a['duration_s']:.1f} s")
    print(f"sample rate: {a['sample_rate']} Hz")
    print(f"bandwidth:   {a['bandwidth_hz']:.0f} Hz (99.5% energy)")
    print(f"noise floor: {a['noise_floor_dbfs']:.1f} dBFS")
    print(f"clipped:     {a['clipped_frac']*100:.3f}% of samples")
    print(f"suggested:   process at {sr} Hz ({why})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reusemac", description=__doc__)
    ap.add_argument("--version", action="version", version=f"reusemac {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enhance", help="enhance an audio file (any length)")
    e.add_argument("input")
    e.add_argument("output")
    e.add_argument("--backend", choices=["torch", "mlx", "coreml"], default="mlx")
    e.add_argument("--preset", choices=list(PRESETS), default="quality")
    e.add_argument("--sr", default=None, help="auto|native|8000|16000|24000|32000|48000")
    e.add_argument("--chunk", type=float, default=None, help="window seconds (alias --window)")
    e.add_argument("--window", type=float, default=None, help="window seconds")
    e.add_argument("--hop", type=float, default=None, help="hop seconds between windows (default window/2)")
    e.add_argument("--dual", action="store_true",
                   help="process each channel separately (default for stereo input, matching upstream)")
    e.add_argument("--mono", action="store_true", help="force mean mixdown to mono instead of per-channel")
    e.add_argument("--no-silence-skip", action="store_true")
    e.add_argument("--device", default="auto", help="torch backend: auto|mps|cpu")
    e.add_argument("--scan-dtype", dest="scan_dtype", choices=["fp32", "fp16"], default="fp16",
                   help="scan tensor precision (fp16 ≈ identical output, less traffic)")
    e.add_argument("--coreml-model", default=None, help="path to .mlpackage (coreml backend)")
    e.add_argument("-v", "--verbose", action="store_true")
    e.set_defaults(func=cmd_enhance)
    an = sub.add_parser("analyze", help="inspect an audio file and suggest a processing configuration")
    an.add_argument("input")
    an.set_defaults(func=cmd_analyze)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
