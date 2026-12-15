"""Streaming audio IO via ffmpeg pipes.

Design goal: peak RAM must not depend on input duration. Decoding streams
ffmpeg -> raw float32 temp file on disk (memory-mapped later); encoding streams
raw temp -> ffmpeg -> final file. Works for wav/mp3/m4a/flac/ogg and even
video containers (audio track is extracted).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AudioInfo:
    duration_s: float
    sample_rate: int
    channels: int
    codec: str = ""


def probe(path: str | Path) -> AudioInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=sample_rate,channels,codec_name:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    d = json.loads(out)
    st = next(s for s in d["streams"] if "sample_rate" in s)
    return AudioInfo(
        duration_s=float(d["format"]["duration"]),
        sample_rate=int(st["sample_rate"]),
        channels=int(st["channels"]),
        codec=st.get("codec_name", ""),
    )


def decode_to_raw(src: str, dst_raw: str | Path, target_sr: int, channels: int = 1,
                  envelope_frame_s: float = 0.1) -> tuple[AudioInfo, np.ndarray, int]:
    """Decode `src` to mono (or N-channel interleaved) float32 raw at target_sr.

    Returns (info_at_target_sr, rms_envelope_per_frame, n_samples_per_channel).
    Streams in blocks; never holds more than one block in RAM.
    """
    info = probe(src)
    block_frames = 1 << 16
    env_sq: list[float] = []
    acc_sq = 0.0
    acc_frames = 0
    env_frames = max(1, int(round(envelope_frame_s * target_sr)))
    n_frames = 0
    # Decode at source channel count and mix down ourselves: ffmpeg's -ac 1
    # downmix is power-normalized (x1.41 for stereo), which shifts the model's
    # operating level. Mean mixdown is deterministic and matches torchaudio.
    dec_ch = info.channels if channels == 1 else channels
    cmd = ["ffmpeg", "-v", "error", "-i", str(src),
           "-f", "f32le", "-ac", str(dec_ch), "-ar", str(target_sr), "-"]
    with open(dst_raw, "wb") as fout, subprocess.Popen(
            cmd, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(block_frames * dec_ch * 4)
            if not raw:
                break
            arr = np.frombuffer(raw, dtype=np.float32)
            if dec_ch > 1 and len(arr) % dec_ch:
                arr = arr[:len(arr) - (len(arr) % dec_ch)]
            if dec_ch > 1:
                arr = arr.reshape(-1, dec_ch)
                if channels == 1:
                    mono = arr.mean(axis=1)
                    fout.write(mono.tobytes())
                    arr = mono
                else:
                    fout.write(arr.tobytes())
                    arr = arr.mean(axis=1)  # envelope from mixdown
            else:
                fout.write(arr.tobytes())
            # RMS envelope (mono mixdown), exact frame-wise accumulation
            idx = 0
            while idx < len(arr):
                take = min(env_frames - acc_frames, len(arr) - idx)
                seg = arr[idx:idx + take]
                acc_sq += float((seg.astype(np.float64) ** 2).sum())
                acc_frames += take
                idx += take
                if acc_frames == env_frames:
                    env_sq.append(acc_sq / env_frames)
                    acc_sq, acc_frames = 0.0, 0
            n_frames += len(arr)
    if proc.returncode not in (0, None):
        raise RuntimeError(f"ffmpeg decode failed for {src}")
    if acc_frames > 0:
        env_sq.append(acc_sq / acc_frames)
    env = np.sqrt(np.array(env_sq, dtype=np.float64))
    return AudioInfo(duration_s=n_frames / target_sr, sample_rate=target_sr,
                     channels=channels), env, n_frames


def encode_from_raw(raw_path: str | Path, dst: str, sample_rate: int, channels: int = 1,
                    n_frames: int | None = None, out_sample_rate: int | None = None,
                    expected_out_frames: int | None = None):
    """Raw float32 (interleaved if channels>1) -> dst via ffmpeg (format from extension).

    `sample_rate` is the sample rate of the raw file; `out_sample_rate`
    (default = sample_rate) resamples on encode.
    """
    if n_frames is not None:
        limit = ["-frames:a", str(n_frames)]
    else:
        limit = []
    resamp = ["-ar", str(out_sample_rate)] if out_sample_rate and out_sample_rate != sample_rate else []
    filt = []
    if expected_out_frames is not None and resamp:
        # resampler may emit ±1 sample vs the source; trim excess to match source length
        filt = ["-af", f"atrim=end_sample={expected_out_frames},asetpts=N/SR/TB"]
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "f32le", "-ac", str(channels), "-ar", str(sample_rate),
           "-i", str(raw_path), *limit,
           *resamp, *filt, "-c:a", _codec_for(dst), str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed: {r.stderr[-500:]}")


def _codec_for(dst: str) -> str:
    ext = Path(dst).suffix.lower()
    return {
        ".wav": "pcm_f32le", ".flac": "flac", ".m4a": "aac", ".aac": "aac",
        ".mp3": "libmp3lame", ".ogg": "libvorbis", ".opus": "libopus",
    }.get(ext, "pcm_f32le")


def temp_raw_path(prefix: str = "reusemac") -> str:
    fd, path = tempfile.mkstemp(prefix=prefix + "_", suffix=".raw")
    import os
    os.close(fd)
    return path
