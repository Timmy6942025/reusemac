# SEMamba MLX profile: where the time goes

**Setup.** Apple M4 Pro, MLX 0.32.5 (GPU), entry point `MLXEnhancer(dtype="fp32", scan_dtype="fp16")`
(weight precision fp32, scan tensors a/b/h fp16), 30 TFMamba blocks.
Input: 2 s of audio @ 16 kHz (from `/tmp/slice8.wav`, 48 kHz stereo → mono → `resample_poly` to 16 kHz).
STFT frontend: 321 × 401 (F × T). Block input after encoder: `[1, 101, 161, 64]` (B,T,F,C).
Timing: `mx.eval` checkpoints between stages, **median of 5 reps**, run with `nice -n 15`.
Other agents shared the machine; absolute numbers are noisy (the same forward measured 2.0 s, 4.9 s and 2.09 s
across runs). Ratios are far more stable than absolutes; treat ±10–20 % on small segments.

Script: `experiments/profile/profile_stages.py` (raw per-rep data in `profile_raw.json`).
Reproduce: `nice -n 15 /Users/Timothy/reusemac/.venv/bin/python experiments/profile/profile_stages.py --reps 5`

---

## End-to-end, 2 s of audio

| stage | ms | note |
|---|---|---|
| numpy STFT frontend | 1.9 | negligible |
| **MLX model** | **2093** | 97 % of wall time |
| sweep-artifact suppression (numpy) | 0.4 | negligible |
| numpy iSTFT tail | 2.8 | negligible |
| full pipeline | 2058 | RTF ≈ 1.03 under contention |

Everything that matters is inside the MLX model. Optimize the model, not the frontend/tail.

## Ranked stages (share of model total, 2128 ms instrumented)

Per-mamba sub-shares are from block 0 (the detailed block, 35.0 ms per bidirectional MambaBlock) scaled by
the measured 2040 ms of all 60 MambaBlock calls; block totals are exact sums over the 30 blocks.

| stage | ms | % of model |
|---|---|---|
| **TFMamba blocks (30 ×)** | **2062.9** | **96.9 %** |
| ├ `prep` total (60 MambaBlocks) | 848.8 | 39.9 % |
| │  ├ `a = exp(dt·A)` | 263.6 | 12.4 % |
| │  ├ `b = (dt·Bm)·x` construction | 273.7 | 12.8 % |
| │  ├ conv1d + silu | 106.2 | 5.0 % |
| │  ├ softplus | 96.9 | 4.6 % |
| │  ├ in_proj | 47.3 | 2.2 % |
| │  ├ x_proj | 31.0 | 1.5 % |
| │  └ dt_proj | 29.8 | 1.4 % |
| ├ `scan_y` (bidirectional scan, readout fused) | 667.7 | 31.4 % |
| ├ `mx.concatenate` of a, b, C before the scan | 303.0 | 14.2 % |
| ├ `finish` (D·x, silu(z), out_proj) | 165.7 | 7.8 % |
| ├ TFMambaBlock reshape/permute/contiguous | 22.6 | 1.1 % |
| ├ output_proj + LayerNorm | 35.5 | 1.7 % |
| └ flip + residual adds | 20.4 | 1.0 % |
| encoder (dense_conv_1 3.6, dense_block 37.2, dense_conv_2 0.6) | 41.5 | 1.9 % |
| decoders (mag 11.7 + phase 11.7) | 23.4 | 1.1 % |
| frontend stack/pad + output slicing | 0.4 | 0.0 % |

**Per TFMambaBlock:** mean 68.8 ms (min 66.0, max 73.3 ms); `time_mamba` 33.7 ms + `freq_mamba` 34.3 ms
per block → the two axes are balanced (47.5 % vs 48.3 % of model), and all 30 blocks are uniform.
Any fix inside `PureMamba` applies to 60 calls.

## Inside one MambaBlock (bidirectional, block 0, 34.96 ms)

| segment | ms | % of MambaBlock |
|---|---|---|
| prep (fwd 7.30 + bwd 7.24) | 14.53 | 41.6 % |
| scan_y (both directions in one compiled call) | 11.44 | 32.7 % |
| concat(a, b, C) | 5.19 | 14.9 % |
| finish (D·x, silu(z), out_proj; fwd+bwd) | 2.84 | 8.1 % |
| output_proj | 0.28 | 0.8 % |
| LayerNorm | 0.33 | 0.9 % |
| flip + residual adds | 0.35 | 1.0 % |

Notes:
- `scan_y` includes the C-weighted `sum` readout (fused into the loop), so "einsum" is inside scan.
- prep is dominated by the two big elementwise kernels: `exp` and the b outer-product, each writing a
  full `[2·B, L, 256, 16]` fp16 tensor (≈ 266 MB per direction). a/b are then copied again by `concat`
  (532 MB per MambaBlock). The scan reads them back. Roughly **40 % of model time is spent moving
  a/b through memory**, not scanning.
- The TFMambaBlock transposes/reshapes are cheap (22.6 ms total): the tensors are ~1 M elements.

---

## Top-5 optimization targets

| # | target | measured pool | realistic payoff | effort/risk |
|---|---|---|---|---|
| 1 | **Fuse the a/b construction** (`prep`): compile the whole prep or at least `mul+exp` and `(dt·x)⊗Bm` so each writes one tensor instead of two; precompute `A` in fp16 once at load; avoid the `astype` round-trips. | 537 ms (a_exp + b_build) | **200–300 ms (9–14 %)** | low |
| 2 | **Remove the a/b concat** before the scan: let the compiled `scan_y` take (a_f, a_b, b_f, b_b, C_f, C_b) and index them per step instead of materialising two 266 MB copies. | 303 ms (14.2 %) | **250–300 ms (12–14 %)** | low, small refactor of `scan_y` |
| 3 | **`scan_y` itself**: 101/161 sequential steps at ~110 µs each (~120 GB/s effective). A chunked/parallel scan (cumulative products within a chunk, sequential across chunks) or a cheaper fp16 readout would cut the launch- and bandwidth-bound loop. | 668 ms (31.4 %) | **150–350 ms (7–16 %)** | medium–high |
| 4 | **Compile/fuse the tail of each MambaBlock**: `finish` (D·x, silu(z), out_proj) + output_proj + LayerNorm are small elementwise kernels on `[B,L,256]`. | 201 ms | **60–100 ms (3–5 %)** | low |
| 5 | **conv1d+silu and softplus**: compile them together (or replace the grouped conv1d with 4 shifted multiply-adds). | 203 ms | **60–100 ms (3–5 %)** | low |

**Aggressive variant of 1+2+3:** build a and b *inside* the scan loop from the small tensors
(`dt [B,L,256]`, `Bm [B,L,16]`, `x [B,L,256]`), so a/b never touch global memory. That removes the
build kernels, the concat and the scan's 532 MB/step read at the cost of extra per-step elementwise work
in a latency-sensitive loop. Plausible net saving **300–500 ms (15–24 %)**, but it must be benchmarked.

**Not worth optimizing:** encoder (41.5 ms, 1.9 %), decoders (23.4 ms, 1.1 %), STFT/iSTFT (4.7 ms),
TFMambaBlock reshapes (22.6 ms, 1.1 %). Even a free encoder+decoder buys < 3 %.
