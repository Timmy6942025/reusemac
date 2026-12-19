# Where does the BWE benefit live: above 16 kHz or in 8-16 kHz?

**Analysis-only report (no GPU runs).** Data: the 10-min sermon enhanced locally with
RE-USE at 48 kHz (`John_modal_48k.wav`), three other 48 kHz variants, the 16 kHz and
24 kHz runs of the same file, the source mp3, and `testdata/mic_test2.wav`.
Scripts: `analyze_spectra.py`, `finer.py` in this folder; raw numbers in `spectra.json`.

## TL;DR

**Recommendation: process band-limited speech (content edge < ~7 kHz) at 24 kHz**
(Nyquist 12 kHz). It keeps essentially all of the audible BWE content at ~1/2 the
48 kHz cost. 16 kHz is the only rate with an audible loss; 32 kHz is a safe
conservative option; 48 kHz buys nothing perceptible over 32 kHz for this class of
input.

The 48 kHz output's extended band splits as follows (share of the energy above 8 kHz):

| band | share of >8 kHz energy | share of total energy | approx. share of >8 kHz loudness |
|---|---|---|---|
| 8-12 kHz | **91.5%** | 0.027% | ~95% |
| 12-16 kHz | 7.9% | 0.0023% | ~5% |
| 16-24 kHz | **0.5%** | 0.00015% | ~0% |

## 1. Energy distribution of the 48 kHz enhanced output

Long-term average spectrum over speech-active frames (STFT 2048/hop 512, Hann,
calibrated to dBFS). 48 kHz run, `John_modal_48k.wav`:

| band (kHz) | abs (dBFS) | rel. total (dB) |
|---|---|---|
| 0-1 | -19.0 | -0.1 |
| 1-2 | -34.6 | -15.7 |
| 2-3 | -51.4 | -32.5 |
| 3-4 | -57.1 | -38.3 |
| 4-5 | -47.3 | -28.4 |
| 5-6 | -53.7 | -34.8 |
| 6-7 | -53.3 | -34.5 |
| 7-8 | -58.6 | -39.7 |
| 8-9 | -59.1 | -40.3 |
| 9-10 | -58.5 | -39.7 |
| 10-11 | -62.4 | -43.5 |
| 11-12 | -66.1 | -47.2 |
| 12-13 | -68.2 | -49.3 |
| 13-14 | -70.6 | -51.7 |
| 14-15 | -74.7 | -55.8 |
| 15-16 | -76.2 | -57.4 |
| 16-17 | -79.7 | -60.8 |
| 17-18 | -83.6 | -64.7 |
| 18-19 | -86.1 | -67.2 |
| 19-20 | -88.0 | -69.2 |
| 20-21 | -92.5 | -73.6 |
| 21-22 | -96.1 | -77.2 |
| 22-23 | -98.8 | -79.9 |
| 23-24 | -110.3 | -91.4 |

The spectrum falls smoothly (~6 dB/kHz) above 8 kHz. Above 16 kHz it is at
**-78 to -98 dBFS absolute** - below the noise floor of most playback chains and
below the 16-bit LSB (-96 dBFS) above 22 kHz. Spectral flatness rises with frequency
(0.002-0.003 in 8-12 kHz -> 0.017 in 16-18 kHz -> 0.057 in 22-24 kHz): 8-12 kHz is
tonal/harmonic, >16 kHz is noise-like residue rather than speech detail.

Cross-checks: `John_modal_48k_h100.wav`, `John_final_48k.wav` and the 15 s clip
`John_clip15_48k.wav` give the same rolloff within ~3 dB
(8-12 kHz: -36 to -38 dB; 12-16 kHz: -46 to -47 dB; 16-20 kHz: -57 to -60 dB;
20-24 kHz: -69 to -72 dB rel. total).

## 2. Perceptual weighting

Approximate specific loudness (ISO 226:2003 hearing threshold + Zwicker's 0.23
power law), calibrated so active speech is heard at an assumed level. Share of total
loudness above each cutoff:

| assumed speech level | >8 kHz | >12 kHz | >16 kHz | >20 kHz |
|---|---|---|---|---|
| 55 dB SPL | 0.71% | 0.00% | 0.00% | 0.00% |
| 65 dB SPL | 1.66% | 0.09% | 0.00% | 0.00% |
| 75 dB SPL | 2.34% | 0.34% | 0.00% | 0.00% |

The hearing threshold at 16 kHz, 18 kHz and 20 kHz is ~40, ~55 and ~72 dB SPL
respectively. The file's 16-24 kHz content, even at a loud 75 dB SPL playback,
lands 30+ dB below threshold. **Above 16 kHz contributes nothing perceptible at any
realistic listening level**, and 12-16 kHz is marginal (a few tenths of a percent of
loudness). Nearly all of the audible BWE is 8-12 kHz.

One caution: the HF content does not track speech level. In the quietest decile of
active frames the low band is at -55 dBFS while 8-12 kHz is at -50 dBFS; in the
loudest decile the low band is -13 dBFS and 8-12 kHz -74 dBFS. The HF behaves more
like a low-level residual than speech-dependent extension, so there is little
speech information to lose above 12 kHz.

## 3. Cross-rate comparison (same file)

All files are stored at 48 kHz, so content above each run's Nyquist reveals its true
processing bandwidth. Band level relative to total, dB:

| band (kHz) | source mp3 | 16 kHz run | 24 kHz run | 48 kHz run |
|---|---|---|---|---|
| 4-6 | -44.6 | -29.1 | -28.7 | -27.5 |
| 6-8 | -79.9 | -36.0 | -35.4 | -33.3 |
| 8-10 | -110.5 | -62.4 | -38.9 | -36.9 |
| 10-12 | -110.1 | -129.3 | -43.6 | -42.0 |
| 12-14 | -108.8 | -137.2 | -63.0 | -47.3 |
| 14-16 | -107.5 | -108.3 | -123.7 | -53.5 |
| 16-18 | -107.8 | -110.3 | -137.4 | -59.3 |
| 18-20 | -109.0 | -141.8 | -133.4 | -65.1 |
| 20-22 | -109.4 | -141.9 | -138.4 | -72.0 |
| 22-24 | -108.9 | -148.5 | -110.2 | -79.6 |

- **16 kHz run:** nothing above 8 kHz (8-10 kHz at -62 dB is filter spill). The whole
  audible BWE band is lost.
- **24 kHz run:** reproduces 8-12 kHz within ~2 dB of the 48 kHz run (-38.9/-43.6 vs
  -36.9/-42.0). Nothing above 12 kHz.
- **48 kHz run:** adds 12-16 kHz at -47 to -53 dB and >16 kHz at -59 to -80 dB.

The source mp3 itself has no content above ~6 kHz (6-8 kHz at -80 dB, everything
above at ~-108 dB), so everything the model puts above 6 kHz is synthesized.

## 4. Wideband input reference (`testdata/mic_test2.wav`, 44.1 kHz)

This recording is *not* band-limited, which makes it a useful contrast: it has real
content at 8-16 kHz (8-10 kHz -20.6 dB, 10-12 kHz -16.9 dB, 12-14 kHz -12.3 dB,
14-16 kHz -28.7 dB rel. total) and **nothing above 16 kHz** (16-18 kHz -75.6 dB;
energy share above 16 kHz 0.0005). Even for wideband material, >16 kHz carries no
measurable signal.

## 5. Cost

48 kHz is the measured point (L40S, 10-min file: 83-93 s, RTF 0.13-0.15, ~$0.05);
the others are linear extrapolations supplied in the task context:

| processing rate | Nyquist | relative compute | 10-min wall (est.) | relative cost |
|---|---|---|---|---|
| 16 kHz | 8 kHz | 1/3 | ~28-31 s | ~$0.017 |
| 24 kHz | 12 kHz | 1/2 | ~42-47 s | ~$0.025 |
| 32 kHz | 16 kHz | 2/3 | ~55-62 s | ~$0.033 |
| 48 kHz | 24 kHz | 1 | 83-93 s | ~$0.05 |

## 6. Recommendation

For **band-limited speech (content < 6-7 kHz), use 24 kHz processing.**
Sub-band evidence: 8-12 kHz is 91.5% of the extended energy and ~95% of the extended
loudness; the 24 kHz run already delivers it within ~2 dB of the 48 kHz run.
Going to 32 kHz only adds 12-16 kHz (~5% of extended loudness, inaudible at normal
levels); going to 48 kHz adds >16 kHz (~0.5% of extended energy, inaudible at any
level). 16 kHz is the only rate that loses something audible - the entire 8-12 kHz
band.

Practical caveats:

- If the input genuinely contains 12-16 kHz content (wideband mics, music), use
  32 kHz instead - 24 kHz would truncate real content there. Even then >16 kHz has no
  measured signal (`mic_test2` is 0.0005% above 16 kHz).
- The 16/24 kHz comparison rows come from pre-existing runs that may be different
  checkpoints (the 16 kHz file is `v3`), so they are indicative rather than a
  controlled ablation; the 48 kHz spectrum itself is the primary evidence, and it
  agrees across four independent 48 kHz outputs.
- Loudness shares are model estimates (ISO 226 threshold, Zwicker 0.23 power law,
  assumed playback level); the conclusion is unchanged across 55-75 dB SPL.
- No listening test was performed (analysis-only, zero compute). A quick ABX at
  24 vs 48 kHz on a band-limited file would be the natural confirmation.
- This implies `reusemac.audio.recommend_sr`, which currently sends band-limited
  input to 48 kHz "so bandwidth extension can restore air", could send it to 24 kHz
  instead (or 32 kHz for wideband input) without audible loss.

## 7. Published context

- HF model card (`nvidia/NVIDIA-NemotronLabs-RE-USE`): BWE is an optional flag;
  the model is trained for 8-48 kHz input/output with a sampling-frequency-independent
  STFT, so the same network runs at any rate - the rate choice is purely a
  bandwidth/cost trade-off. The card and the two RE-USE papers
  (arXiv 2603.02641, NeurIPS 2026; arXiv 2606.25621, SLT 2026) report aggregate
  quality metrics per sampling-rate subset but no per-band BWE breakdown.
- BWE literature consistently places the perceptual payoff in the wideband to
  super-wideband region (up to ~14 kHz): Su et al. (ICASSP 2021) find 16->48 kHz BWE
  indistinguishable from real hi-fi; Pulakka et al. (Interspeech 2014) find
  wideband->super-wideband ABE significantly improves clean speech; recent BWE work
  (AP-BWE, MS-BWE) targets 48 kHz outputs precisely to reach the "perceptual limit",
  but the ear's limit is what our level analysis shows: speech energy above 16 kHz
  sits below the hearing threshold unless it is loud.
