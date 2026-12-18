# REUSEmac

**NVIDIA NemotronLabs RE-USE speech enhancement, ported to Apple Silicon.**
Runs offline on MLX (primary), PyTorch/MPS (reference), with an experimental
Core ML exporter. Designed for files of *any* length — 5 seconds or 5 hours —
on machines with as little as **8 GB RAM**.

The upstream model (`nvidia/NVIDIA-NemotronLabs-RE-USE`, 9.6M params) is a
SEMamba network: dense-conv encoder → 30× bidirectional Time–Frequency Mamba
blocks → magnitude/phase decoders. It ships as CUDA-only (`mamba_ssm` fused
kernel, Linux/NVIDIA in the model card). This repo reimplements the Mamba
selective scan in pure tensor ops so it runs on Macs, and adds a streaming
Hann overlap-add engine the upstream repo only sketches (their
`inference_chunk.sh` still loads the whole file into RAM).

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[mlx]"     # MLX backend (recommended)
# or: .venv/bin/pip install -e ".[torch]"   # PyTorch/MPS backend

.venv/bin/python -m reusemac enhance "input.mp3" "output.wav"            # native sr (default)
.venv/bin/python -m reusemac enhance "input.mp3" out.wav --preset laptop # 16 kHz, faster
```

Weights (~38 MB) download automatically from Hugging Face on first run
(or drop `model.safetensors` + `config.json` into `weights/`).
Input decoding/encoding uses `ffmpeg` (any format ffmpeg reads — wav, mp3,
m4a, flac, even the audio track of a video file). Output format follows the
output filename extension; sample rate is restored to the input's.

### Presets

| preset | processing sr | window / hop | silence skip | use when |
|---|---|---|---|---|
| `quality` (default) | native (≤48 k) | 24 s / 12 s | on | best fidelity; matches upstream behaviour |
| `laptop` | 16 kHz (native if ≤24 k) | 12 s / 6 s | on | 8 GB Macs, speed over >8 kHz air |
| `fast` | 8 kHz | 12 s / 6 s | on | max speed / oldest hardware |

Window size is the main quality knob. Against a single-pass reference
(16 kHz speech), SI-SDR was: 6 s windows **25.0 dB**, 12 s **32.7 dB**,
24 s **37.6 dB** (30 s file; at identical runtime for 6 vs 12 s, ~15 %
slower for 24 s at 16 kHz). A window covering the whole file is exact by
construction. `--window`/`--hop` tune it further.

`--sr`, `--window`, `--hop`, `--no-silence-skip` override the preset.
Stereo input is processed per channel by default (matching upstream); pass
`--mono` to force a mean mixdown. Clips shorter than the window are processed
in a single exact pass (no overlap averaging), like the upstream demo.

## Why this fits in 8 GB (and handles any length)

The weights are tiny (38 MB fp32 / 19 MB fp16). What actually eats RAM in
upstream inference is activations over *long sequences* — and upstream loads
whole files into tensors. Here instead:

- **Streaming IO.** ffmpeg decodes to a float32 temp file on disk; the engine
  memory-maps it and processes window by window. Peak RAM depends only on the
  window (6 s), never on file duration. Measured peak RSS ≈0.5 GB at 16 kHz
  and ≤0.8 GB even at 48 kHz.
- **Hann overlap-add.** 50 %-overlapping 6 s windows are accumulated with a
  Hann weight and divided by the window sum, so output is a smooth weighted
  average of neighbouring model outputs (same idea as upstream's chunk
  script, but bounded-memory). The model was trained on <10 s clips, so a
  window never exceeds its comfort zone.
- **Silence skip.** Windows entirely below −55 dBFS RMS bypass the model
  (they contribute ≈silence anyway) — real recordings are 20–50 % pauses.
- **Batch-sliced scans.** The selective-scan tensors are processed in batch
  slices with a fixed memory budget, so even the 48 kHz frequency-direction
  scan (batch = time frames) stays bounded. This is what makes native-rate
  processing fit in 8 GB.
- **fp16 scan tensors.** The selective-scan state can run in fp16 with no
  measurable output change (corr 1.000000 vs fp32), halving scan traffic.

### Two correctness notes from development

1. **Downmix level matters.** ffmpeg's `-ac 1` stereo downmix is
   power-normalized (×1.41 for stereo), while torchaudio/model training data
   use a plain mean. Because the model is not gain-invariant (log1p input
   compression), decoding with ffmpeg's downmix shifts the operating point and
   audibly changes the result. We decode at source channel count and mean-mix.
2. **The log-space cumsum scan is a trap.** It is the fastest scan
   formulation on paper, but real `dt·A` decays (down to −34/step on some
   lanes) underflow `exp(cumsum)` to 0 within a few steps → NaNs. The exact
   sequential loop is both correct and fastest here.

### Why is it slow? (honest accounting)

The model is 9.6M params (~15 MFLOP per audio frame), yet RTF is ~1.3 at
16 kHz. The bottleneck is not arithmetic, it's the **selective scan's
sequential nature**:

- Per 12 s window there are **120 scans** (30 blocks × {time, freq} ×
  {forward, backward}), each with `L` sequential steps (L = T′ up to 2400 at
  48 kHz). Each step is a small elementwise kernel.
- On NVIDIA, `mamba_ssm` runs a whole scan in **one fused CUDA kernel** with
  the state in registers/shared memory. There is no equivalent on Apple:
  MLX cannot compile custom Metal kernels, so each step is a dispatch.
- Measured: the scan runs at ~160 GB/s effective traffic on an M4 Pro
  (near the memory-bandwidth limit), i.e. it is bandwidth-bound, not
  launch-bound. Batching more sequences per scan flattens after 2× and then
  degrades (measured: 52 µs/seq at B=162 → 128 µs/seq at B=2592).

What was tried, with measured results: parallel-prefix/associative scan
(worse: O(N log N) traffic), log-space cumsum scan (fastest on paper, but
real decays underflow → NaNs), chunked-matmul (Mamba-2/SSD-style) scan
(numerically exact at k≤32, but **2.5–15× slower** than the compiled loop on
MLX: more memory passes and no fused-kernel benefit), sequence-major layout
(**9× faster** than channel-major), `mx.compile` (~25%), fp16 scan (28%,
quality-neutral), fusing the C-weighted readout into the scan loop
(**1.6×** on that stage), and batching OLA windows (no gain).

The big lever turned out to be a **fused custom Metal scan**: MLX 0.32.5
exposes `mx.fast.metal_kernel`, so `mlx_model.py` now ships a hand-written
Metal selective scan with the C-weighted readout fused in (the state lives in
a register for the whole sequence; the 16-lane readout reduces with
`simd_shuffle_down`), plus `mx.compile`d prep/finish. Together with the
earlier work that took MLX from RTF ~1.0 to **RTF 0.32–0.36 at 16 kHz**
(output unchanged, corr 0.999983 vs the torch reference).

### The scan layout trick (the main porting insight)

`mamba_ssm`'s CUDA kernel doesn't exist on Apple Silicon, and a naive PyTorch
reimplementation (parallel-prefix/associative scan) is 10–40× slower than
realtime. Running the *sequential* recurrence in sequence-major
`[B, L, D, N]` layout — each step reads one contiguous block — is ~9× faster
than the parallel scan in `[B, D, N, L]` layout, where each step strides by L
between threads. Exact same math, no numerical compromise.

## Backends

| backend | status | notes |
|---|---|---|
| **MLX** (`--backend mlx`, default) | ✅ primary, verified vs torch (corr 0.99999) | NHWC port, manual InstanceNorm/PReLU, batched fwd+bwd loop scan. fp32 weights + fp16 scan by default; fp16 weights also verified safe in MLX. |
| **PyTorch/MPS** (`--backend torch`) | ✅ reference | Pure-torch Mamba with identical parameter names — loads the HF checkpoint `strict=True`. No CUDA anywhere. ~2× slower than MLX here. |
| **Core ML** (`--backend coreml`) | ⚠️ experimental exporter | `scripts/export_coreml.py` builds a fixed-shape `.mlpackage` (one per sr/window). Conversion of the 120-scan graph is *slow* (tens of minutes) and CPU-heavy. |
| **Apple Neural Engine** | ❌ not directly usable | ANE placement is decided by CoreML per-op. The selective scan is a data-dependent recurrence — precisely what ANE's static dataflow can't run; CoreML will keep scans on GPU/CPU and may place only encoder/decoder convs on ANE. We set `compute_units=ALL` in the exporter so eligible ops *can* go to ANE, but ANE residency for this architecture is inherently partial. MLX-on-GPU is faster in practice. |

## Performance (measured on this machine: M4 Pro, 24 GB)

Single-window enhancement at 16 kHz (steady-state, warmup excluded;
reproduce with `scripts/benchmark.py`):

| backend | RTF (6 s window, 16 kHz) | peak RSS | vs fp32 torch ref |
|---|---|---|---|
| MLX + fused Metal block kernel (default) | **0.25** | 0.42 GB | corr 0.99998 |
| MLX loop scan (before the Metal kernel) | 1.42 | 0.48 GB | corr 0.99999 |
| torch MPS fp32 (fp16 scan) | 2.69 | 0.58 GB | reference |

48 kHz: RTF **0.77** per 6 s window (0.52 GB peak RSS) with the fused kernel;
the full 10-minute sermon at 48 kHz runs in ~16 min with 50 % overlap.
Context: the Hugging Face Space (A100) is ~0.64 per audio second on a short
clip. Peak RSS stays ≤0.8 GB at any rate.

End-to-end CLI (laptop preset, includes decode/encode, model load, and the
2× overlap): a 10m16s 48 kHz stereo MP3 took 22 min at 16 kHz processing
(RTF 2.14) with the earlier engine; the default native-rate preset is
correspondingly slower. Use `--preset laptop` for long files.

**8 GB expectations (extrapolation, not measured):** an M1/M2 with 8 GB has
~¼ the GPU throughput/bandwidth of an M4 Pro, so expect laptop-preset RTF
≈3–5 at 16 kHz (≈2× better again with `--preset fast` at 8 kHz, plus
silence-skip savings on real files). Memory is *not* the constraint:
peak RSS stays well under 1 GB regardless of chip or file length; thermals
and wall-clock are. Everything is offline/batched — no realtime claim.

Quality spot-check: a 5 dB-SNR white-noise corruption of speech measured
5.0 dB → **17.6 dB** SNR after enhancement (reference = model-enhanced
speech; white noise at 5 dB is far harsher than typical mic noise).

### Port fidelity (independent check)

Against NVIDIA's official ONNX export of the same checkpoint
(`trishtan/re-use-onnx`), on an identical 5 s STFT input: magnitude SI-SDR
**110 dB**, phase correlation **1.000000**, reconstructed-waveform SI-SDR
**100 dB**. The MLX port is numerically faithful; remaining differences
from the HF Space come from chunking and processing sample rate, not the
model. (`experiments/onnx_ref/compare_onnx.py`)

## Sample-rate policy

The model is sample-rate-independent by construction (STFT scaled from the
8 kHz training base; frame rate is 200 fps at every sr). Processing at
48 kHz costs ~3× the 16 kHz compute (frequency bins scale linearly) and
preserves >8 kHz content; 16 kHz processing + resampling back loses only
>8 kHz air and is ~3× faster (`--preset laptop`).

## Limitations

- Mono mixdown by default (speech is mono; `--dual` processes channels
  independently if you need stereo preserved).
- ±1 sample length rounding can occur when the processing sr ≠ native sr
  (we trim toward the source length; inaudible).
- Output is float WAV/FLAC by default per extension — peaks slightly above
  1.0 are preserved in float formats (convert to 16-bit if your player clips).
- Core ML export is experimental and slow; the runtime backend is implemented
  but was not exercised end-to-end (see Backends table).

## Repo layout

```
reusemac/
  pytorch_model.py   pure-torch SEMamba + PureMamba (loop/assoc/cumsum scans)
  mlx_model.py       MLX NHWC port + weight conversion
  backends_torch.py / backends_mlx.py / backends_coreml.py
  stft.py            sr-scaled STFT/iSTFT (torch + numpy)
  chunking.py        window planning + streaming Hann overlap-add engine
  audio.py           ffmpeg streaming decode/encode (mean downmix), RMS envelope
  cli.py             `reusemac enhance ...`
scripts/
  export_coreml.py   torch -> .mlpackage (experimental, slow)
  benchmark.py       per-backend RTF/RSS
  test_mlx_vs_torch.py / bench_scan*.py / profile_model.py   experiments & verification
tests/               pytest (OLA identity, window planning, scan equivalence)
.github/workflows/   CI (macOS, pytest)
weights/             model.safetensors + config.json (downloaded, gitignored)
```

Note: `scripts/` that read `testdata/mic_test2.wav` expect the upstream sample:

```bash
huggingface-cli download nvidia/NVIDIA-NemotronLabs-RE-USE noisy_audio/mic_test2.wav --local-dir testdata
```

## License / attribution

Code: MIT (see LICENSE). Model weights: NVIDIA OpenMDW-1.1 (see upstream
model card) — weights are not included in this repo and are downloaded
separately. Architecture code adapted from NVIDIA's SEMamba files in the HF
repo. Check upstream terms for commercial deployment.
