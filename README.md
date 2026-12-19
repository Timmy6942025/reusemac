# REUSEmac

**NVIDIA NemotronLabs RE-USE speech enhancement, ported to Apple Silicon.**
Runs offline on Apple GPUs via [MLX](https://github.com/ml-explore/mlx) (primary)
or PyTorch/MPS (reference), with an experimental Core ML exporter. Handles files
of *any* length — 5 seconds or 5 hours — with peak RAM under 1 GB, so it runs on
an **8 GB MacBook Air**.

The upstream model (`nvidia/NVIDIA-NemotronLabs-RE-USE`, 9.6 M params) is a
SEMamba network: dense-conv encoder → 30× bidirectional Time–Frequency Mamba
blocks → magnitude/phase decoders. It ships CUDA-only (`mamba_ssm` fused
kernel). This repo reimplements the selective scan so it runs on Macs, and adds
a streaming Hann overlap-add engine the upstream repo only sketches.

## Highlights

- **Pure-Apple inference** — no CUDA anywhere; loads NVIDIA's checkpoint unchanged.
- **Faster than realtime at 16 kHz** (RTF 0.25) with a hand-written fused Metal
  selective-scan kernel via `mx.fast.metal_kernel`.
- **Any length, bounded memory** — ffmpeg streaming IO + memmap + windowed
  overlap-add; peak RSS ≈0.5 GB regardless of file duration.
- **Port verified numerically** against NVIDIA's official ONNX export
  (100 dB waveform SI-SDR on identical input).
- **Sample-rate independent** (8–48 kHz), stereo per-channel by default,
  silence skipping, and a live progress file for long runs.

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[mlx]"           # MLX backend (recommended)
# or: .venv/bin/pip install -e ".[torch]"   # PyTorch/MPS backend

.venv/bin/python -m reusemac enhance input.mp3 output.wav              # adaptive sr
.venv/bin/python -m reusemac enhance input.mp3 out.wav --preset laptop # 16 kHz, faster
.venv/bin/python -m reusemac analyze input.mp3                         # inspect + suggest config
```

The `quality` preset is **adaptive**: it inspects the input's content edge and
processes at 48 kHz only when the file is band-limited (so bandwidth extension
can restore air); full-band files keep their native rate. `analyze` shows what
it decided and why.

Weights (~38 MB) download from Hugging Face on first run (or place
`model.safetensors` + `config.json` in `weights/`). Requires `ffmpeg` on PATH.
Input can be anything ffmpeg reads (wav/mp3/m4a/flac/ogg, even a video's audio
track); output format follows the output filename extension, and the sample
rate is restored to the input's.

### Presets

| preset | processing sr | window / hop | use when |
|---|---|---|---|
| `quality` (default) | native (≤48 k) | 24 s / 12 s | best fidelity; matches upstream behaviour |
| `laptop` | 16 kHz (native if ≤24 k) | 12 s / 6 s | 8 GB Macs, speed over >8 kHz air |
| `fast` | 8 kHz | 12 s / 6 s | max speed / oldest hardware |

`--sr`, `--window`, `--hop`, `--no-silence-skip` override the preset. Stereo
input is processed per channel by default (matching upstream); `--mono` forces
a mean mixdown. Clips shorter than the window are processed in a single exact
pass, like the upstream demo.

### Server GPUs (Modal)

The same pipeline runs on rented NVIDIA GPUs via `modal_app.py` (fused
`mamba_ssm` kernel). Anyone with a Modal account can use it:

```bash
pip install modal && modal setup          # authenticate with your own key
modal run modal_app.py --input in.wav --output out.wav
```

Weights are fetched from Hugging Face automatically if `weights/` is empty.
Measured (L40S, 30 s windows, bf16): a 10-minute file in ~90 s for ~$0.05.
Pricing, configs and the optimization log: [docs/server.md](docs/server.md).

## Quality (measured)

**Port fidelity** — against NVIDIA's official ONNX export of the same
checkpoint (`trishtan/re-use-onnx`), identical 5 s STFT input: magnitude
SI-SDR **110 dB**, phase correlation **1.000000**, waveform SI-SDR **100 dB**.
The port is numerically faithful; what remains is chunking and sample rate.

**Window size** (SI-SDR vs a whole-file single pass, 16 kHz speech):

| window | SI-SDR |
|---|---|
| 6 s | 25.0 dB |
| 12 s | 32.7 dB |
| 24 s | 37.6 dB |
| whole file | exact (by construction) |

**Overlap** (12 s windows): 0 % → ~29.8 dB, 25 % → ~31 dB, 50 % → 32.7 dB.
Overlap averaging is what makes seams inaudible; 0 % needs an explicit
crossfade and nearly halves compute.

**Denoising spot-check**: 5 dB-SNR white-noise corruption of speech measured
5.0 dB → **17.6 dB** SNR after enhancement.

## Speed (measured on M4 Pro, 24 GB)

Single-window enhancement, 16 kHz, 6 s window, steady state:

| backend | RTF | peak RSS | vs fp32 torch ref |
|---|---|---|---|
| **MLX + fused Metal block kernel** (default) | **0.25** | 0.42 GB | corr 0.99998 |
| MLX loop scan (before the Metal kernel) | 1.42 | 0.48 GB | corr 0.99999 |
| torch MPS fp32 (fp16 scan) | 2.69 | 0.58 GB | reference |

At 48 kHz: RTF 0.77 per window, 0.52 GB peak. The 10-minute sermon
(48 kHz, stereo, 12 s windows, 50 % overlap) took ~22 min of compute; the same
file at 24 kHz mono took 7.6 min. Context: the Hugging Face Space (A100) runs
at ~0.64 per audio second on a short clip.

**8 GB expectations (extrapolation, not measured):** an M1/M2 8 GB has ~¼ the
GPU throughput of an M4 Pro → expect roughly 3–5× the RTF. Memory is not the
constraint: peak RSS stays well under 1 GB at any rate or file length.

## How it handles any length in 8 GB

The weights are tiny (38 MB). What eats RAM upstream is activations over long
sequences with whole files loaded into tensors. Here instead:

- **Streaming IO** — ffmpeg decodes to a float32 temp file; the engine
  memory-maps it and processes window by window.
- **Hann overlap-add** — 50 %-overlapping windows are weighted, accumulated
  and divided by the window sum (upstream's chunk script idea, bounded memory).
- **Silence skip** — windows entirely below −55 dBFS bypass the model.
- **Batch-sliced scans** (`REUSEMAC_SCAN_BUDGET_MB`, default 256) keep the
  48 kHz frequency-direction scan bounded. Raising the budget was measured
  *slower* (RTF 0.79 vs 0.68), so the default stands.
- **fp16 scan tensors** — no measurable quality change, half the traffic.

Two correctness notes from development:

1. **Downmix level matters.** ffmpeg's `-ac 1` downmix is power-normalized
   (×1.41 for stereo); the model is not gain-invariant, so we decode at source
   channel count and mean-mix.
2. **The log-space cumsum scan is a trap.** Fastest on paper, but real `dt·A`
   decays underflow `exp(cumsum)` → NaNs. The exact loop wins.

## The scan story (why it's fast now)

`mamba_ssm`'s CUDA kernel doesn't exist on Apple Silicon. Findings, all
measured:

- **Layout beats algorithm**: the sequential recurrence in sequence-major
  `[B, L, D, N]` layout is ~9× faster than the parallel-prefix scan in
  `[B, D, N, L]` (where each step strides by L between threads).
- **Rejected**: associative scan (O(N log N) traffic), log-space cumsum
  (NaNs), chunked-matmul/SSD scan (exact at k≤32 but 2.5–15× slower on MLX),
  batching extra windows (no gain past 2×), whole-block `mx.compile`
  (no gain), fp16 weights (no speed gain in MLX; breaks InstanceNorm on MPS).
- **Won**: `mx.compile` (~25 %), fp16 scan (28 %), fused readout (1.6×), and
  finally the **fused Metal kernel**: one thread per (batch, channel, state)
  lane, state in a register across the whole sequence, `softplus(dt)`,
  `a = exp(dt·A)`, the recurrence, the C-weighted readout (16-lane
  `simd_shuffle_down`), D-skip and the SiLU gate all in one dispatch. It runs
  at ~226 GB/s (~83 % of the M4 Pro's memory peak).

## Backends

| backend | status | notes |
|---|---|---|
| **MLX** (default) | ✅ primary | NHWC port + fused Metal block kernel; fp32 weights, fp16 scan |
| **PyTorch/MPS** | ✅ reference | Pure-torch Mamba, HF checkpoint `strict=True`; ~2× slower than MLX |
| **Core ML** | ⚠️ experimental exporter | `scripts/export_coreml.py`; conversion is slow and CPU-heavy |
| **Apple Neural Engine** | ❌ not directly usable | The selective scan is a data-dependent recurrence, which ANE's static dataflow can't run; Core ML would keep scans on GPU/CPU |

## Related ports (as of Dec 2026)

| port | platform | RTF |
|---|---|---|
| audio.cpp RE-USE GGUF | Metal (M4 Max) | ~0.17 |
| LiteRT | Metal GPU (M4 Max) | 0.45 |
| AILogDev RE-USE-MLX-CoreML | MLX (M2 Air) | 0.20 (0.15 hybrid) |
| Core AI V3 (smdesai) | iOS GPU | not published |
| RE-USE-Lite (distilled 4-block) | MLX/GGUF | 5.5× faster, quality gate failed |
| **REUSEmac** | **MLX (M4 Pro)** | **0.25 @16k / 0.77 @48k** |

## Sample-rate choice

The model is sample-rate independent (STFT scaled from the 8 kHz training
base; 200 fps at every sr). Processing at 48 kHz costs ~3× the 16 kHz
compute (frequency bins scale linearly). For **band-limited inputs** the
choice matters more than the cost: bandwidth extension can only fill up to
the processing Nyquist. A phone-band recording (content < 6 kHz) enhanced at
16 kHz stays an 8 kHz file; the same input processed at 48 kHz gets content
restored up to 20 kHz. If "air" matters, process at the highest rate.

## Limitations

- ±1 sample length rounding when the processing sr ≠ native sr (trimmed toward
  source length; inaudible).
- Output is float WAV/FLAC per extension; peaks slightly above 1.0 are kept in
  float formats (convert to 16-bit if your player clips).
- Core ML export is experimental and slow; the runtime backend is implemented
  but not exercised end-to-end.
- Offline/batched only — not a realtime microphone API.

## Repo layout

```
reusemac/
  pytorch_model.py   pure-torch SEMamba + PureMamba (loop/assoc/cumsum scans)
  mlx_model.py       MLX NHWC port, weight conversion, fused Metal kernel
  backends_torch.py / backends_mlx.py / backends_coreml.py
  stft.py            sr-scaled STFT/iSTFT (torch + numpy)
  chunking.py        window planning + streaming Hann overlap-add engine
  audio.py           ffmpeg streaming decode/encode (mean downmix), RMS envelope
  cli.py             `reusemac enhance ...`
scripts/
  benchmark.py       per-backend RTF/RSS
  export_coreml.py   torch -> .mlpackage (experimental)
tests/               pytest (OLA identity, window planning, silence skip, scan equivalence, audio IO)
.github/workflows/   CI (macOS, pytest)
weights/             model.safetensors + config.json (downloaded, gitignored)
```

Scripts that read `testdata/mic_test2.wav` expect the upstream sample:

```bash
huggingface-cli download nvidia/NVIDIA-NemotronLabs-RE-USE noisy_audio/mic_test2.wav --local-dir testdata
```

## License / attribution

Code: MIT (see LICENSE). Model weights: NVIDIA OpenMDW-1.1 (see upstream
model card) — not included here; downloaded separately. Architecture code
adapted from NVIDIA's SEMamba files in the HF repo. Check upstream terms for
commercial deployment.
