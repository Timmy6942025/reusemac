#!/usr/bin/env python
"""Stage-level profiler for the MLX SEMamba (Mamba-1) speech-enhancement port.

Times stages with mx.eval() checkpoints between them and takes medians over
repeats. Input: 2 s @ 16 kHz (from /tmp/slice8.wav resampled, else synth noise).

Usage (GPU, so nice it):
  nice -n 15 /Users/Timothy/reusemac/.venv/bin/python experiments/profile/profile_stages.py [--reps 5]

Outputs: prints a ranked table; writes profile_raw.json next to this script.

Notes / caveats:
- Checkpointing forces evaluation of tensors that the real run leaves lazy
  (e.g. PureMamba.prep is otherwise fused into the scan eval), so the split
  *within* a MambaBlock is approximate. Totals are exact.
- Absolute numbers are noisy when other processes share the GPU; use medians.
- MambaBlock ends with mx.eval(out), so per-block marks are natural sync points.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import mlx.core as mx
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from reusemac.backends_mlx import MLXEnhancer
from reusemac.mlx_model import _instance_norm, _prelu, _silu, _softplus
from reusemac.stft import mag_phase_istft_np, mag_phase_stft_np

SR = 16000
SECONDS = 2.0
NSAMP = int(SR * SECONDS)
OUT_DIR = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------
def load_audio() -> np.ndarray:
    p = Path("/tmp/slice8.wav")
    if p.exists():
        y, sr = sf.read(str(p), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            y = resample_poly(y, SR, sr).astype(np.float32)
        y = y[:NSAMP]
        if len(y) < NSAMP:
            y = np.pad(y, (0, NSAMP - len(y)))
        return np.ascontiguousarray(y, dtype=np.float32)
    # fallback: speech-like noise (syllable envelope, band-limited)
    rng = np.random.default_rng(0)
    t = np.arange(NSAMP) / SR
    env = 0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 3.0 * t)) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t))
    noise = rng.standard_normal(NSAMP).astype(np.float32)
    noise = np.convolve(noise, np.hanning(8) / 4, mode="same")
    return (0.05 * env * noise).astype(np.float32)


# --------------------------------------------------------------------------
# checkpoint timer
# --------------------------------------------------------------------------
class Prof:
    def __init__(self):
        self.records: dict[str, list[float]] = {}
        self.shapes: dict[str, tuple] = {}
        self._t = time.perf_counter()

    def mark(self, name: str, *arrs):
        if arrs:
            mx.eval(*arrs)
        now = time.perf_counter()
        self.records.setdefault(name, []).append(now - self._t)
        self._t = now
        return now


# --------------------------------------------------------------------------
# instrumented pieces (mirror reusemac/mlx_model.py exactly, plus marks)
# --------------------------------------------------------------------------
def prof_prep(pm, u, prof: Prof, tag: str, detail: bool):
    """Mirror PureMamba.prep."""
    P, p = pm.P, pm.prefix
    D = pm.d_inner
    xz = u @ P[f"{p}.in_proj.weight"]
    if detail:
        prof.mark(f"{tag}.in_proj", xz)
    x = xz[..., :D]
    z = xz[..., D:]
    x = mx.pad(x, [(0, 0), (3, 0), (0, 0)])
    x = mx.conv1d(x, P[f"{p}.conv1d.weight"], groups=D) + P[f"{p}.conv1d.bias"]
    x = _silu(x)
    if detail:
        prof.mark(f"{tag}.conv1d_silu", x)
    xt = x
    proj = xt @ P[f"{p}.x_proj.weight"]
    if detail:
        prof.mark(f"{tag}.x_proj", proj)
    pre_dt = proj[..., : pm.dt_rank] @ P[f"{p}.dt_proj.weight"] + P[f"{p}.dt_proj.bias"]
    if detail:
        prof.mark(f"{tag}.dt_proj", pre_dt)
    dt = _softplus(pre_dt)
    if detail:
        prof.mark(f"{tag}.softplus", dt)
    Bm = proj[..., pm.dt_rank: pm.dt_rank + pm.d_state]
    Cm = proj[..., pm.dt_rank + pm.d_state:]
    sd = pm.scan_dtype
    A = P[f"{p}.A_log"].astype(sd)
    dt_s = dt.astype(sd)
    loga = dt_s[..., None] * A
    a = mx.exp(loga)
    if detail:
        prof.mark(f"{tag}.a_exp", a)
    b = (dt_s[..., None] * Bm.astype(sd)[:, :, None, :]) * xt.astype(sd)[..., None]
    if detail:
        prof.mark(f"{tag}.b_build", b)
    return {"a": a, "b": b, "C": Cm, "x_t": xt, "z": z}


def prof_finish(pm, pdict, y, prof: Prof, tag: str, detail: bool):
    """Mirror PureMamba.finish."""
    P, p = pm.P, pm.prefix
    y = y + P[f"{p}.D"].astype(mx.float32) * pdict["x_t"]
    if detail:
        prof.mark(f"{tag}.D_x", y)
    y = y * _silu(pdict["z"])
    if detail:
        prof.mark(f"{tag}.silu_z", y)
    y = y @ P[f"{p}.out_proj.weight"]
    if detail:
        prof.mark(f"{tag}.out_proj", y)
    return y


def prof_mamba_block(mb, x, prof: Prof, tag: str, detail: bool):
    """Mirror MambaBlock.__call__ (single-slice case, asserted)."""
    Bsz, L = x.shape[0], x.shape[1]
    itemsize = 2 if mb.fwd.scan_dtype == mx.float16 else 4
    per_seq = max(1, 2 * L * mb.fwd.d_inner * mb.fwd.d_state * itemsize)
    bs = max(8, min(Bsz, (256 * 1024 * 1024) // per_seq))
    assert bs >= Bsz, "profiler assumes a single slice"
    xs = x
    nb = Bsz
    pf = prof_prep(mb.fwd, xs, prof, f"{tag}.fwd.prep", detail)
    xb = mx.flip(xs, axis=1)
    prof.mark(f"{tag}.flip", xb)
    pb = prof_prep(mb.bwd, xb, prof, f"{tag}.bwd.prep", detail)
    a = mx.concatenate([pf["a"], pb["a"]], axis=0)
    b = mx.concatenate([pf["b"], pb["b"]], axis=0)
    C = mx.concatenate([pf["C"], pb["C"]], axis=0)
    prof.mark(f"{tag}.concat", a, b, C)
    y = mb.fwd.scan_y(a, b, C)
    prof.mark(f"{tag}.scan_y", y)
    out_fw = prof_finish(mb.fwd, pf, y[:nb], prof, f"{tag}.finish_fwd", detail)
    out_fw = out_fw + xs
    prof.mark(f"{tag}.resid_fwd", out_fw)
    fb = prof_finish(mb.bwd, pb, y[nb:], prof, f"{tag}.finish_bwd", detail)
    out_bw = mx.flip(fb + xb, axis=1)
    prof.mark(f"{tag}.resid_flip_bwd", out_bw)
    out = mx.concatenate([out_fw, out_bw], axis=-1) @ mb.P[f"{mb.prefix}.output_proj.weight"] + mb.P[f"{mb.prefix}.output_proj.bias"]
    prof.mark(f"{tag}.output_proj", out)
    mu = mx.mean(out, axis=-1, keepdims=True)
    var = mx.mean((out - mu) ** 2, axis=-1, keepdims=True)
    out = (out - mu) / mx.sqrt(var + 1e-5)
    out = out * mb.P[f"{mb.prefix}.norm.weight"] + mb.P[f"{mb.prefix}.norm.bias"]
    prof.mark(f"{tag}.norm", out)
    mx.eval(out)
    return out


def prof_block(blk, x, i: int, prof: Prof, detail: bool):
    """Mirror TFMambaBlock.__call__."""
    B, T, F, C = x.shape
    xt = mx.transpose(x, (0, 2, 1, 3)).reshape(B * F, T, C)
    prof.mark(f"blk{i:02d}.t_reshape", xt)
    if detail:
        xtm = prof_mamba_block(blk.time_mamba, xt, prof, f"blk{i:02d}.time", True)
    else:
        xtm = blk.time_mamba(xt)
    prof.mark(f"blk{i:02d}.time", xtm)
    xt = xtm + xt
    prof.mark(f"blk{i:02d}.t_resid", xt)
    xf = mx.transpose(xt.reshape(B, F, T, C), (0, 2, 1, 3)).reshape(B * T, F, C)
    prof.mark(f"blk{i:02d}.f_reshape", xf)
    if detail:
        xfm = prof_mamba_block(blk.freq_mamba, xf, prof, f"blk{i:02d}.freq", True)
    else:
        xfm = blk.freq_mamba(xf)
    prof.mark(f"blk{i:02d}.freq", xfm)
    xf = xfm + xf
    prof.mark(f"blk{i:02d}.f_resid", xf)
    x = xf.reshape(B, T, F, C)
    prof.mark(f"blk{i:02d}.out_reshape", x)
    return x


def prof_encoder(enc, x, prof: Prof):
    """Mirror Encoder.__call__."""
    P = enc.P
    y = mx.conv2d(x, P["dense_encoder.dense_conv_1.0.weight"]) + P["dense_encoder.dense_conv_1.0.bias"]
    y = _instance_norm(y, P["dense_encoder.dense_conv_1.1.weight"], P["dense_encoder.dense_conv_1.1.bias"])
    y = _prelu(y, P["dense_encoder.dense_conv_1.2.weight"])
    prof.mark("enc.dense_conv_1", y)
    y = enc.dense(y)
    prof.mark("enc.dense_block", y)
    y = mx.conv2d(y, P["dense_encoder.dense_conv_2.0.weight"], stride=(4, 2)) + P["dense_encoder.dense_conv_2.0.bias"]
    y = _instance_norm(y, P["dense_encoder.dense_conv_2.1.weight"], P["dense_encoder.dense_conv_2.1.bias"])
    y = _prelu(y, P["dense_encoder.dense_conv_2.2.weight"])
    prof.mark("enc.dense_conv_2", y)
    return y


def prof_decoder(dec, x, prof: Prof, tag: str):
    """Mirror Decoder.__call__."""
    P = dec.P
    xx = dec.dense(x)
    prof.mark(f"{tag}.dense_block", xx)
    u1 = dec.up1(xx)
    prof.mark(f"{tag}.up1_spconv", u1)
    u1 = dec._norm_act(u1, f"{dec.prefix}.up_conv1")
    prof.mark(f"{tag}.up1_norm_act", u1)
    y = mx.transpose(u1, (0, 2, 1, 3))
    prof.mark(f"{tag}.transpose_in", y)
    y = dec.up2(y)
    prof.mark(f"{tag}.up2_spconv", y)
    y = mx.transpose(y, (0, 2, 1, 3))
    prof.mark(f"{tag}.transpose_out", y)
    y = dec._norm_act(y, f"{dec.prefix}.up_conv2")
    prof.mark(f"{tag}.up2_norm_act", y)
    if dec.phase:
        yr = mx.conv2d(y, P[f"{dec.prefix}.phase_conv_r.weight"]) + P[f"{dec.prefix}.phase_conv_r.bias"]
        yi = mx.conv2d(y, P[f"{dec.prefix}.phase_conv_i.weight"]) + P[f"{dec.prefix}.phase_conv_i.bias"]
        prof.mark(f"{tag}.phase_convs", yr, yi)
        out = mx.arctan2(yi, yr)
        prof.mark(f"{tag}.arctan2", out)
    else:
        out = mx.conv2d(y, P[f"{dec.prefix}.final_conv.weight"]) + P[f"{dec.prefix}.final_conv.bias"]
        prof.mark(f"{tag}.final_conv", out)
    return out


def prof_model(model, mag, pha, prof: Prof, detail_block: int = 0):
    """Mirror SEMambaMLX.__call__ with checkpoints."""
    x = mx.stack([mx.array(mag.T), mx.array(pha.T)], axis=-1)[None]
    B, T, F, C = x.shape
    x = mx.pad(x, [(0, 0), (0, 0), (0, 2), (0, 0)])
    x = mx.pad(x, [(0, 0), (0, 2), (0, 0), (0, 0)])
    prof.mark("in.stack_pad", x)
    x = prof_encoder(model.encoder, x, prof)
    prof.shapes["block_in"] = tuple(x.shape)
    for i, blk in enumerate(model.blocks):
        x = prof_block(blk, x, i, prof, detail=(i == detail_block))
    mag_o = prof_decoder(model.mag_dec, x, prof, "dec.mag")[0, :T, :F, 0]
    pha_o = prof_decoder(model.phase_dec, x, prof, "dec.phase")[0, :T, :F, 0]
    prof.mark("head.slice", mag_o, pha_o)
    mo = np.array(mag_o.T)
    po = np.array(pha_o.T)
    prof.mark("head.numpy")
    return mo, po


# --------------------------------------------------------------------------
# aggregation helpers
# --------------------------------------------------------------------------
def med(vals):
    return statistics.median(vals) if vals else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--detail-block", type=int, default=0)
    args = ap.parse_args()
    reps = args.reps

    print(f"MLX {mx.__version__ if hasattr(mx, '__version__') else '?'} | device: {mx.default_device()}")
    wav = load_audio()
    mag, pha = mag_phase_stft_np(wav, SR)
    print(f"input: {len(wav)} samples @ {SR} Hz | STFT {mag.shape} (F x T) | reps={reps}")

    t0 = time.perf_counter()
    enh = MLXEnhancer(dtype="fp32", scan_dtype="fp16")
    model = enh.model
    print(f"load: {time.perf_counter() - t0:.2f}s")

    # --- warmup (compiles the scan loops for both shapes) -------------------
    t0 = time.perf_counter()
    ref_mo, ref_po = model(mag, pha)
    print(f"warmup forward (incl. mx.compile trace): {time.perf_counter() - t0:.2f}s")

    # --- A. end-to-end pipeline -------------------------------------------
    e2e = []
    for _ in range(reps):
        t = time.perf_counter()
        enh(wav, SR)
        e2e.append(time.perf_counter() - t)

    stft_t, istft_t, supp_t = [], [], []
    for _ in range(reps):
        t = time.perf_counter()
        m2, p2 = mag_phase_stft_np(wav, SR)
        stft_t.append(time.perf_counter() - t)
        amp, ph = model(m2, p2)  # model timed separately below
        t = time.perf_counter()
        m = np.expm1(np.maximum(amp, 0.0))
        zp = (m == 0).mean(axis=0)
        m[:, zp > 0.5] = 0
        supp_t.append(time.perf_counter() - t)
        t = time.perf_counter()
        mag_phase_istft_np(amp, ph, SR, length=len(wav))
        istft_t.append(time.perf_counter() - t)

    model_t = []
    for _ in range(reps):
        t = time.perf_counter()
        model(mag, pha)
        model_t.append(time.perf_counter() - t)

    print("\n== end-to-end (2 s audio) ==")
    print(f"  full pipeline     {med(e2e) * 1e3:8.1f} ms")
    print(f"  numpy STFT        {med(stft_t) * 1e3:8.1f} ms")
    print(f"  MLX model         {med(model_t) * 1e3:8.1f} ms")
    print(f"  suppression       {med(supp_t) * 1e3:8.1f} ms")
    print(f"  numpy iSTFT       {med(istft_t) * 1e3:8.1f} ms")

    # --- B. instrumented model pass ---------------------------------------
    # correctness check of the instrumented path vs the plain one
    prof_chk = Prof()
    mo, po = prof_model(model, mag, pha, prof_chk, detail_block=args.detail_block)
    d_mag = float(np.max(np.abs(mo - ref_mo)))
    d_pha = float(np.max(np.abs(po - ref_po)))
    blk_shape = prof_chk.shapes.get("block_in")
    print(f"\nblock input shape [B,T,F,C]: {blk_shape}")
    print(f"instrumented-vs-plain max|diff|: mag {d_mag:.2e}  pha {d_pha:.2e}")
    assert d_mag < 1e-3 and d_pha < 1e-3, "instrumented path diverged from the real model"

    runs: list[dict[str, float]] = []
    for r in range(reps):
        prof = Prof()
        prof_model(model, mag, pha, prof, detail_block=args.detail_block)
        runs.append({k: v[-1] for k, v in prof.records.items()})
        print(f"  instrumented rep {r + 1}/{reps} done", flush=True)

    names = sorted({k for run in runs for k in run})
    per_name = {n: [run[n] for run in runs if n in run] for n in names}
    med_name = {n: med(v) for n, v in per_name.items()}

    # per-block totals (sum of all marks belonging to that block, per rep)
    n_blocks = len(model.blocks)
    blk_tot, blk_time, blk_freq, blk_misc = [], [], [], []
    for i in range(n_blocks):
        pre = f"blk{i:02d}."
        keys = [n for n in names if n.startswith(pre)]
        per_rep = [sum(run.get(k, 0.0) for k in keys) for run in runs]
        blk_tot.append(med(per_rep))
        blk_time.append(med_name.get(pre + "time", 0.0) + med_name.get(pre + "time.scan_y", 0.0) * 0 +
                        sum(med_name.get(k, 0.0) for k in keys if k.startswith(pre + "time.")))
        blk_freq.append(med_name.get(pre + "freq", 0.0) +
                        sum(med_name.get(k, 0.0) for k in keys if k.startswith(pre + "freq.")))
        blk_misc.append(blk_tot[-1] - blk_time[-1] - blk_freq[-1])

    # top-level stages
    def s(pre):
        return sum(med_name.get(k, 0.0) for k in names if k.startswith(pre))

    stages = {
        "frontend.stack_pad": med_name.get("in.stack_pad", 0.0),
        "encoder.total": s("enc."),
        "encoder.dense_conv_1": med_name.get("enc.dense_conv_1", 0.0),
        "encoder.dense_block": med_name.get("enc.dense_block", 0.0),
        "encoder.dense_conv_2": med_name.get("enc.dense_conv_2", 0.0),
        "blocks.total": sum(blk_tot),
        "blocks.time_mamba": sum(blk_time),
        "blocks.freq_mamba": sum(blk_freq),
        "blocks.reshape_resid": sum(blk_misc),
        "decoders.total": s("dec."),
        "decoder.mag": s("dec.mag."),
        "decoder.phase": s("dec.phase."),
        "head.total": s("head."),
    }
    model_total = sum(stages[k] for k in
                      ["frontend.stack_pad", "encoder.total", "blocks.total", "decoders.total", "head.total"])

    # block-0 detail
    det = f"blk{args.detail_block:02d}."
    d_names = [n for n in names if n.startswith(det) and n.count(".") >= 2]

    def dsub(prefix):
        return sum(med_name.get(k, 0.0) for k in d_names if k.startswith(det + prefix))

    detail = {
        f"blk0.time.total": blk_time[args.detail_block],
        f"blk0.time.prep": dsub("time.fwd.prep.") + dsub("time.bwd.prep."),
        f"blk0.time.scan_y": med_name.get(det + "time.scan_y", 0.0),
        f"blk0.time.finish": dsub("time.finish_fwd.") + dsub("time.finish_bwd."),
        f"blk0.time.output_proj": med_name.get(det + "time.output_proj", 0.0),
        f"blk0.time.norm": med_name.get(det + "time.norm", 0.0),
        f"blk0.time.flip_concat_resid": (med_name.get(det + "time.flip", 0.0)
                                        + med_name.get(det + "time.concat", 0.0)
                                        + med_name.get(det + "time.resid_fwd", 0.0)
                                        + med_name.get(det + "time.resid_flip_bwd", 0.0)),
        f"blk0.freq.total": blk_freq[args.detail_block],
        f"blk0.freq.prep": dsub("freq.fwd.prep.") + dsub("freq.bwd.prep."),
        f"blk0.freq.scan_y": med_name.get(det + "freq.scan_y", 0.0),
        f"blk0.freq.finish": dsub("freq.finish_fwd.") + dsub("freq.finish_bwd."),
        f"blk0.freq.output_proj": med_name.get(det + "freq.output_proj", 0.0),
        f"blk0.freq.norm": med_name.get(det + "freq.norm", 0.0),
        f"blk0.freq.flip_concat_resid": (med_name.get(det + "freq.flip", 0.0)
                                        + med_name.get(det + "freq.concat", 0.0)
                                        + med_name.get(det + "freq.resid_fwd", 0.0)
                                        + med_name.get(det + "freq.resid_flip_bwd", 0.0)),
    }
    # prep sub-ops (fwd detail only, both mambas)
    for op in ["in_proj", "conv1d_silu", "x_proj", "dt_proj", "softplus", "a_exp", "b_build"]:
        detail[f"blk0.time.prep.fwd.{op}"] = med_name.get(det + f"time.fwd.prep.{op}", 0.0)
        detail[f"blk0.freq.prep.fwd.{op}"] = med_name.get(det + f"freq.fwd.prep.{op}", 0.0)
    for op in ["D_x", "silu_z", "out_proj"]:
        detail[f"blk0.time.finish.fwd.{op}"] = med_name.get(det + f"time.finish_fwd.{op}", 0.0)
        detail[f"blk0.freq.finish.fwd.{op}"] = med_name.get(det + f"freq.finish_fwd.{op}", 0.0)

    # per-block time/freq table
    per_block = [{"block": i, "total_ms": blk_tot[i] * 1e3, "time_ms": blk_time[i] * 1e3,
                  "freq_ms": blk_freq[i] * 1e3, "misc_ms": blk_misc[i] * 1e3} for i in range(n_blocks)]

    raw = {
        "input": {"sr": SR, "seconds": SECONDS, "stft_F": int(mag.shape[0]), "stft_T": int(mag.shape[1]),
                  "block_in_BTFC": list(blk_shape) if blk_shape else None},
        "reps": reps,
        "medians_s": per_name,
        "e2e_ms": {"full": med(e2e) * 1e3, "stft": med(stft_t) * 1e3, "model": med(model_t) * 1e3,
                   "suppression": med(supp_t) * 1e3, "istft": med(istft_t) * 1e3},
        "stages_ms": {k: v * 1e3 for k, v in stages.items()},
        "model_total_ms": model_total * 1e3,
        "detail_ms": {k: v * 1e3 for k, v in detail.items()},
        "per_block": per_block,
    }
    (OUT_DIR / "profile_raw.json").write_text(json.dumps(raw, indent=2))

    # ---------------- report ----------------
    def row(name, sec, base_sec=None):
        base = base_sec if base_sec is not None else model_total
        return f"| {name} | {sec * 1e3:8.2f} | {100 * sec / base:5.1f}% |"

    print("\n== ranked model stages (share of instrumented model total) ==")
    print(f"instrumented model total: {model_total * 1e3:.1f} ms   (plain measured: {med(model_t) * 1e3:.1f} ms)")
    ranked = sorted(
        [(n, v) for n, v in stages.items() if not n.startswith(("encoder.dense", "decoder."))],
        key=lambda kv: -kv[1])
    print("| stage | ms | % of total |")
    print("|---|---|---|")
    for n, v in ranked:
        print(row(n, v))

    print("\n== per TFMambaBlock (all 30) ==")
    print(f"| metric | ms | % of model |")
    print("|---|---|---|")
    for n in ["blocks.total", "blocks.time_mamba", "blocks.freq_mamba", "blocks.reshape_resid"]:
        print(row(n, stages[n]))
    print(f"per-block mean: {sum(blk_tot) / n_blocks * 1e3:.2f} ms "
          f"(min {min(blk_tot) * 1e3:.2f}, max {max(blk_tot) * 1e3:.2f})")

    print(f"\n== block {args.detail_block} internals ==")
    print("| segment | ms | % of block |")
    print("|---|---|---|")
    btot = blk_tot[args.detail_block]
    for n, v in detail.items():
        print(row(n, v, btot))

    print("\nwrote", OUT_DIR / "profile_raw.json")


if __name__ == "__main__":
    main()
