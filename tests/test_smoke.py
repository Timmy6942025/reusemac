"""Fast correctness tests. Torch-dependent tests skip if torch is absent."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reusemac.chunking import plan_windows, run_ola_engine  # noqa: E402


# ---------------------------------------------------------------- chunking
def test_plan_windows_covers_and_bounds():
    sr = 16000
    n = sr * 21 + 137  # odd length
    env = np.full(n // 1600 + 1, 0.1)
    segs = plan_windows(env, sr, n, window_s=6.0, hop_s=3.0)
    # windows tile the file: first starts before 0, last ends at/after n
    assert segs[0].start <= 0
    assert segs[-1].end >= n
    # every window advances by the hop
    hops = {b.start - a.start for a, b in zip(segs[:-1], segs[1:])}
    assert hops == {int(3.0 * sr)}


def test_plan_windows_single_window_for_short_clip():
    sr = 16000
    n = sr * 5  # shorter than the 6 s window
    env = np.full(n // 1600 + 1, 0.1)
    segs = plan_windows(env, sr, n, window_s=6.0, hop_s=3.0)
    assert len(segs) == 1 and segs[0].start == 0 and segs[0].end == n


def test_ola_single_window_flat_weight(tmp_path):
    """A clip shorter than the window must come out exactly (no Hann edges)."""
    sr = 16000
    n = sr * 5
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(n).astype(np.float32) * 0.1)
    inp = np.memmap(tmp_path / "in.raw", dtype=np.float32, mode="w+", shape=n)
    inp[:] = x
    inp.flush()
    out = np.memmap(tmp_path / "out.raw", dtype=np.float32, mode="w+", shape=n)
    env = np.full(n // 1600 + 1, 0.1)
    windows = plan_windows(env, sr, n, window_s=6.0, hop_s=3.0)
    run_ola_engine(inp, out, sr, windows, lambda chunk, _sr: chunk)
    assert np.abs(np.asarray(out) - x).max() < 1e-6


def test_plan_windows_silence_skip():
    sr = 16000
    n = sr * 20
    env = np.full(n // 1600, 0.1)
    env[50:150] = 1e-6  # 10 s of silence in the middle
    segs = plan_windows(env, sr, n, window_s=6.0, hop_s=3.0)
    assert any(s.skip for s in segs), "silent windows should be skippable"
    # windows containing speech must not be skipped
    for s in segs:
        a, b = max(s.start, 0) // 1600, min(s.end, n) // 1600
        if np.max(env[a:b]) > 1e-3:
            assert not s.skip


def test_ola_identity(tmp_path):
    """With a passthrough enhancer the OLA engine must reproduce the input
    exactly (window-sum normalization) at the edges and everywhere."""
    sr = 16000
    n = sr * 7 + 321
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n).astype(np.float32) * 0.1
    inp = np.memmap(tmp_path / "in.raw", dtype=np.float32, mode="w+", shape=n)
    inp[:] = x
    inp.flush()
    out = np.memmap(tmp_path / "out.raw", dtype=np.float32, mode="w+", shape=n)
    env = np.full(n // 1600 + 1, 0.1)
    windows = plan_windows(env, sr, n, window_s=6.0, hop_s=3.0)
    run_ola_engine(inp, out, sr, windows, lambda chunk, _sr: chunk)
    err = np.abs(np.asarray(out) - x).max()
    assert err < 1e-6, f"identity OLA error {err}"


def test_ola_skip_passthrough(tmp_path):
    sr = 16000
    n = sr * 12
    x = np.zeros(n, dtype=np.float32)
    inp = np.memmap(tmp_path / "in.raw", dtype=np.float32, mode="w+", shape=n)
    inp[:] = x
    inp.flush()
    out = np.memmap(tmp_path / "out.raw", dtype=np.float32, mode="w+", shape=n)
    env = np.full(n // 1600, 1e-6)
    windows = plan_windows(env, sr, n, window_s=6.0, hop_s=3.0)
    calls = {"n": 0}

    def enh(chunk, _sr):
        calls["n"] += 1
        return chunk

    run_ola_engine(inp, out, sr, windows, enh)
    assert calls["n"] == 0, "silent file should never call the model"
    assert np.abs(np.asarray(out)).max() < 1e-9


# ---------------------------------------------------------------- scans
def test_assoc_vs_loop_scan():
    torch = pytest.importorskip("torch")
    from reusemac.pytorch_model import associative_scan, loop_scan
    rng = torch.randn(4, 8, 3, 50)
    a = torch.sigmoid(rng)
    b = torch.randn(4, 8, 3, 50)
    err = (associative_scan(a, b, chunk=7) - loop_scan(a, b)).abs().max().item()
    assert err < 1e-5


def test_loop_scan_bln_vs_loop():
    torch = pytest.importorskip("torch")
    from reusemac.pytorch_model import loop_scan, loop_scan_bln
    a = torch.rand(3, 40, 5, 4) * 0.9 + 0.05
    b = torch.randn(3, 40, 5, 4)
    ref = loop_scan(a.permute(0, 2, 3, 1), b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    got = loop_scan_bln(a, b)
    assert torch.allclose(got, ref, atol=1e-6)
