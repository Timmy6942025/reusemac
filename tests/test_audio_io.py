"""Audio IO round-trip tests (ffmpeg only, no GPU/model)."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reusemac.audio import decode_to_raw, encode_from_raw, probe, temp_raw_path  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
SR = 22050


def _make_stereo(path: Path, seconds: float = 2.0):
    t = np.arange(int(SR * seconds)) / SR
    left = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    right = (0.1 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    raw = temp_raw_path("mk")
    inter = np.stack([left, right], axis=1).astype(np.float32)
    inter.tofile(raw)
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ac", "2",
                        "-ar", str(SR), "-i", raw, str(path)], capture_output=True)
    Path(raw).unlink(missing_ok=True)
    assert r.returncode == 0, r.stderr
    return inter


def _read_wav(path: Path) -> np.ndarray:
    """Decode with ffmpeg: no soundfile dependency (it is not installed in CI)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def test_decode_mono_is_mean_mixdown(tmp_path):
    wav = tmp_path / "st.wav"
    inter = _make_stereo(wav)
    raw = temp_raw_path("dec")
    try:
        info, env, n = decode_to_raw(str(wav), raw, SR, channels=1)
        mm = np.memmap(raw, dtype=np.float32, mode="r")
        mono = np.asarray(mm).copy()
        del mm  # Windows cannot unlink an open memmap
        ref = inter.mean(axis=1)
        assert n == len(ref)
        # mean mixdown, NOT ffmpeg's power-normalized -ac 1 downmix (x1.41)
        assert np.sqrt((mono ** 2).mean()) == pytest.approx(
            np.sqrt((ref ** 2).mean()), rel=0.01)
        # envelope length matches duration
        assert len(env) >= int(n / SR / 0.1) - 2
    finally:
        Path(raw).unlink(missing_ok=True)


def test_decode_dual_keeps_channels(tmp_path):
    wav = tmp_path / "st.wav"
    inter = _make_stereo(wav)
    raw = temp_raw_path("dec2")
    try:
        info, env, n = decode_to_raw(str(wav), raw, SR, channels=2)
        mm = np.memmap(raw, dtype=np.float32, mode="r")
        data = np.asarray(mm).reshape(n, 2)[:100].copy()
        del mm
        assert np.allclose(data, inter[:100], atol=1e-4)
    finally:
        Path(raw).unlink(missing_ok=True)


def test_encode_roundtrip_and_length_trim(tmp_path):
    n = SR  # 1 s
    x = (0.3 * np.sin(2 * np.pi * 300 * np.arange(n) / SR)).astype(np.float32)
    raw = temp_raw_path("enc")
    x.tofile(raw)
    try:
        out = tmp_path / "out.wav"
        encode_from_raw(raw, str(out), sample_rate=SR, channels=1, n_frames=n)
        info = probe(out)
        assert abs(info.duration_s - 1.0) < 0.05
        # resample on encode + trim to exact expected length
        out2 = tmp_path / "out2.wav"
        encode_from_raw(raw, str(out2), sample_rate=SR, channels=1, n_frames=n,
                        out_sample_rate=44100, expected_out_frames=44100)
        assert probe(out2).sample_rate == 44100 and len(_read_wav(out2)) == 44100
        # ratio != 1 must keep the whole signal: the trim is in the *output* domain
        out3 = tmp_path / "out3.wav"
        encode_from_raw(raw, str(out3), sample_rate=SR, channels=1, n_frames=n,
                        out_sample_rate=48000, expected_out_frames=48000)
        y3 = _read_wav(out3)
        assert probe(out3).sample_rate == 48000 and len(y3) == 48000
        # the tail is not truncated: energy near the end survives the resample+trim
        assert np.sqrt((y3[-2400:] ** 2).mean()) > 0.05
    finally:
        Path(raw).unlink(missing_ok=True)
