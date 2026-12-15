"""Fast correctness tests (no model download needed except scan shapes)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

torch = pytest.importorskip("torch")
from reusemac.pytorch_model import associative_scan, loop_scan, loop_scan_bln  # noqa: E402
from reusemac.chunking import plan_segments  # noqa: E402


def test_assoc_vs_loop_scan():
    rng = torch.randn(4, 8, 3, 50)
    a = torch.sigmoid(rng)
    b = torch.randn(4, 8, 3, 50)
    err = (associative_scan(a, b, chunk=7) - loop_scan(a, b)).abs().max().item()
    assert err < 1e-5


def test_loop_scan_bln_vs_loop():
    a = torch.rand(3, 40, 5, 4) * 0.9 + 0.05
    b = torch.randn(3, 40, 5, 4)
    ref = loop_scan(a.permute(0, 2, 3, 1), b.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    got = loop_scan_bln(a, b)
    assert torch.allclose(got, ref, atol=1e-6)


def test_plan_segments_silence_and_bounds():
    sr = 16000
    n = sr * 20
    env = np.full(200, 0.1, dtype=np.float64)     # 20 s at 100 ms frames
    env[80:120] = 1e-6                            # 8 s of silence in the middle
    segs = plan_segments(env, sr, n, core_s=4.0, ctx_s=1.0)
    assert segs[0].core_start == 0 and segs[-1].core_end == n
    assert all(segs[i].core_end == segs[i + 1].core_start for i in range(len(segs) - 1))
    skipped = [s for s in segs if s.skip]
    assert skipped, "expected at least one silence-skipped segment"
    assert all(s.end - s.start <= int(6 * sr) for s in segs)
