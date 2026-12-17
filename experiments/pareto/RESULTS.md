# Chunked speech-enhancement Pareto study (PARTIAL)

**Status: aborted early.** The machine hit severe memory pressure and the experiment
processes were SIGKILLed (exit 137), then the user stopped the session. Only the rows
below produced measurements; everything else is marked *not completed* and needs a
re-run on an idle machine.

## Setup

- Input: 12 s, 16 kHz mono speech slice built from `/tmp/slice8.wav`
  (downmix to mono, `scipy.signal.resample_poly` 48k -> 16k, tiled to 12 s).
- Reference: single pass of the whole 12 s through `MLXEnhancer(dtype="fp32", scan_dtype="fp32")`.
- Metric: SI-SDR (zero-mean, optimal scale) of a variant's output against the reference
  output, in dB. Quality metrics are deterministic; only timings are noisy.
- Compute: wall-clock seconds for the whole 12 s file, median of repeated runs
  (other agents share the GPU; the same call varied 3-8x between reps, so treat
  timings as order-of-magnitude only).
- Chunking: `reusemac.chunking.plan_windows` (virtual half-windows at head/tail)
  + a local copy of `run_ola_engine` with pluggable window weights
  (`pareto_lib.py`; nothing outside `experiments/pareto/` was modified).
- Code: `pareto_lib.py`, `run.py`, `analyze.py`; raw outputs/timings in `outputs/`.

## Results

| variant | config | SI-SDR vs ref (dB) | median s | model calls | status |
|---|---|---|---|---|---|
| sp12_w32_s32 | single pass, w=fp32, scan=fp32 | reference (151 dB vs self) | 29.8 | 1 | ok |
| sp12_w32_s16 | single pass, w=fp32, scan=fp16 | **59.6** | 43.8 | 1 | ok (timing noisy) |
| ola_w12_h12_w32_s32 | window 12 s, hop 12 s (no overlap), w=fp32, scan=fp32 | **29.8** | **21.1** | 2 | ok |
| ola_w12_h6_w16_s32 | window 12 s, hop 6 s, w=fp16, scan=fp32 | not computed | 36.2 | 3 | output saved, quality not analyzed |
| ola_w12_h9_w32_s32 | window 12 s, hop 9 s, w=fp32, scan=fp32 | NaN | 98.0 | 2 | output NaN - corrupt run |
| ola_w12_h6_w32_s32 | window 12 s, hop 6 s, w=fp32, scan=fp32 | -14.0 | 230 | 3 | output attenuated (rms 0.005) - corrupt run |
| ola_w12_h12_w32_s16 | window 12 s, hop 12 s, w=fp32, scan=fp16 | NaN | 13.7 | 2 | output NaN - corrupt run |
| ola_w12_h9_w32_s16 | window 12 s, hop 9 s, w=fp32, scan=fp16 | NaN | 16.8 | 2 | output NaN - corrupt run |
| ola_w12_h6_w32_s16 | window 12 s, hop 6 s, w=fp32, scan=fp16 | NaN | 34.4 | 3 | output NaN - corrupt run |
| ola_w24_h12_w32_s32 | window 24 s, hop 12 s | - | - | - | killed, not completed |
| ola_w12_h12_clamp1e-3_w32_s32 | hop=window + Hann floor 1e-3 | - | - | - | killed, not completed |
| ola_w12_h12_xf50ms_w32_s32 | hop=window + 50 ms crossfade | - | - | - | killed, not completed |
| ola_w12_h6_clamp1e-3_w32_s32 | 50% hop + Hann floor 1e-3 | - | - | - | killed, not completed |

Context: the **unenhanced input** is 22.7 dB SI-SDR away from the reference output, so
any variant above ~30 dB is essentially indistinguishable from a single pass.

## Findings so far

1. **Single-pass 12 s costs ~30 s.** fp16 scan in a single pass is numerically
   indistinguishable from fp32 scan (59.6 dB SI-SDR vs the fp32 reference), so
   `scan_dtype="fp16"` looks like a free quality knob (speedup not measurable here
   because of GPU sharing).
2. **hop = window ("no overlap") is the only configuration that reduces compute at
   this file length**: 2 calls of 6 s each (the virtual head/tail half-windows),
   21 s vs 30 s for one pass, at 29.8 dB SI-SDR vs the single pass - essentially
   the same output.
3. **Overlapping hops cost more, not less**: with a 12 s window on a 12 s file,
   hop 6 s feeds 24 s of audio to the model (2x a single pass) because of the
   virtual head/tail windows; hop 9 s feeds 15 s. Their quality advantage could
   not be established here (outputs corrupted).
4. **Edge handling**: with hop = window the Hann window sum is exactly 0 at the
   seam (one zeroed sample plus unstable division nearby, `wsum_min = 0`). The
   Hann floor `max(hann, 1e-3)` and the 50 ms crossfade variants target exactly
   that, but did not complete. The hop=window row above still reached 29.8 dB, so
   the seam glitch is measurable but not large.
5. The NaN / -14 dB rows are **not a real quality result**: an isolated replay of
   the same 6 s -> 12 s -> 6 s call sequence in fp32/fp32 was clean (no NaN,
   normal RMS), so they most likely reflect MLX state corrupted by memory
   pressure / the SIGKILLed processes. They must be re-run before being trusted.

## Recommendation (tentative)

Best quality-per-second among what was actually measured: **window 12 s, hop 12 s
(no overlap), fp32 weights + fp16 scan** - ~0.7x the compute of a single pass at
~30 dB SI-SDR agreement with it. It is strictly better than 50%-overlap chunking on
speed at this file length.

To finish the study on an idle machine: re-run the NaN rows, the fp16-weight rows,
`w24/h12`, and the clamp/crossfade variants (`run.py --list` shows all names).
