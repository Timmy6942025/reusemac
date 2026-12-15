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
chunking engine the upstream repo only sketches (their `inference_chunk.sh`
loads the whole file and Hann-overlaps 5 s windows).

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[mlx]"     # MLX backend (recommended)
# or: .venv/bin/pip install -e ".[torch]"   # PyTorch/MPS backend

.venv/bin/python -m reusemac enhance "input.mp3" "output.wav"          # MLX, laptop preset
.venv/bin/python -m reusemac enhance in.wav out.flac --preset quality  # native sr, bigger chunks
```

Weights (~38 MB) download automatically from Hugging Face on first run
(or drop `model.safetensors` + `config.json` into `weights/`).
Input decoding/encoding uses `ffmpeg` (any format ffmpeg reads — wav, mp3,
m4a, flac, even the audio track of a video file). Output format follows the
output filename extension; sample rate is restored to the input's.

### Presets

| preset | processing sr | core+context | silence skip | use when |
|---|---|---|---|---|
| `laptop` (default) | 16 kHz (native if ≤24 k) | 4 s + 1 s/side | on | 8 GB Macs, voice/podcast/speeches |
| `quality` | native (≤48 k) | 6 s + 1.5 s/side | on | best fidelity, powerful Macs |
| `fast` | 8 kHz | 4 s + 1 s/side | on | max speed / oldest hardware |

`--sr`, `--chunk`, `--ctx`, `--no-silence-skip`, `--dual` (enhance each
channel separately instead of the default mono mixdown) override the preset.

## Why this fits in 8 GB (and handles any length)

The weights are tiny (38 MB fp32 / 19 MB fp16). What actually eats RAM in
upstream inference is activations over *long sequences* — and upstream loads
whole files into tensors. Here instead:

- **Streaming IO.** ffmpeg decodes to a float32 temp file on disk; the engine
  memory-maps it and processes chunk by chunk. Peak RAM depends only on the
  chunk window (≈6 s), never on file duration. Measured peak RSS ≈0.5 GB.
- **Chunk + context.** The model was trained on <10 s clips, so we feed it at
  most ~6–9 s windows: `core + 2×context`. Only the core is kept; a 30 ms
  raised-cosine blend at each boundary hides seams.
- **Silence-aware cuts & skip.** Chunk boundaries are moved to nearby RMS
  minima (never mid-phoneme), and near-silent cores (< −55 dBFS) bypass the
  model entirely — real recordings are 20–50% pauses, so this is often the
  biggest speedup of all.
- **fp16 scan tensors.** The selective-scan state can run in fp16 with no
  measurable output change (corr 1.000000 vs fp32), halving scan traffic.

### The scan layout trick (the main porting insight)

`mamba_ssm`'s CUDA kernel doesn't exist on Apple Silicon. A naive PyTorch
reimplementation (the "reference" selective scan, or the parallel-prefix /
associative scan) is 10–40× slower than realtime here. Two findings matter:

1. **Layout beats algorithm.** Running the *sequential* recurrence in
   sequence-major `[B, L, D, N]` layout — each step reads one contiguous
   block — is ~9× faster than the parallel scan in `[B, D, N, L]` layout,
   where each step strides by L between threads. Exact same math.
2. **The log-space cumsum scan is a trap.** It's the fastest formulation on
   paper, but real `dt·A` decays (down to −34/step on some lanes) underflow
   `exp(cumsum)` to 0 within a few steps → NaNs. The exact sequential loop
   in the right layout wins everywhere, so that's what ships.

## Backends

| backend | status | notes |
|---|---|---|
| **MLX** (`--backend mlx`, default) | ✅ primary, verified vs torch (corr 0.99999) | NHWC port, manual InstanceNorm/PReLU, batched fwd+bwd loop scan. fp32 weights + fp16 scan by default; fp16 weights also verified safe in MLX. |
| **PyTorch/MPS** (`--backend torch`) | ✅ reference | Pure-torch Mamba with identical parameter names — loads the HF checkpoint `strict=True`. No CUDA anywhere. ~2× slower than MLX here. |
| **Core ML** (`--backend coreml`) | ⚠️ experimental exporter | `scripts/export_coreml.py` builds a fixed-shape `.mlpackage` (one per sr/window). Conversion of the 120-scan graph is *slow* (tens of minutes) — see note below. |
| **Apple Neural Engine** | ❌ not directly usable | ANE placement is decided by CoreML per-op. The selective scan is a data-dependent recurrence — precisely what ANE's static dataflow can't run; CoreML will keep scans on GPU/CPU and may place only encoder/decoder convs on ANE. We set `compute_units=ALL` in the exporter so eligible ops *can* go to ANE, but ANE residency for this architecture is inherently partial. MLX-on-GPU is faster in practice. |

## Performance (measured on this machine: M4 Pro, 24 GB)

Single-window enhancement at 16 kHz (steady-state, warmup excluded;
reproduce with `scripts/benchmark.py`):

| backend | RTF (6 s window, 16 kHz) | peak RSS | vs fp32 torch ref |
|---|---|---|---|
| MLX fp32 weights, fp16 scan (default) | 1.42 | 0.48 GB | corr 0.99999 |
| MLX fp16 weights/scan | ~1.25 (2 s window) | ~0.5 GB | corr 0.99999 |
| torch MPS fp32 (fp16 scan) | 2.69 | 0.58 GB | reference |

End-to-end CLI (laptop preset, includes decode/encode, model load, and the
1.5× context overhead): ~RTF 2 on the 60 s test slice of a real sermon MP3;
a 10m16s 48 kHz stereo MP3 takes roughly 15–20 min total.

**8 GB expectations (extrapolation, not measured):** an M1/M2 with 8 GB has
~¼ the GPU throughput/bandwidth of an M4 Pro, so expect laptop-preset RTF
≈3–5 at 16 kHz (≈2× better again with `--preset fast` at 8 kHz, plus
silence-skip savings on real files). Memory is *not* the constraint:
peak RSS stays ≈0.5 GB regardless of chip or file length; thermals and
wall-clock are. Everything is offline/batched — no realtime claim.

Quality spot-check: a 5 dB-SNR white-noise corruption of speech measured
5.0 dB → **17.6 dB** SNR after enhancement (reference = model-enhanced
speech; white noise at 5 dB is far harsher than typical mic noise).

## Sample-rate policy

The model is sample-rate-independent by construction (STFT scaled from the
8 kHz training base; frame rate is 200 fps at every sr). Processing at
48 kHz costs ~3× the 16 kHz compute (frequency bins scale linearly) and
preserves >8 kHz content; 16 kHz processing + resampling back is the laptop
default and loses only >8 kHz air. `--preset quality` keeps native sr.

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
  chunking.py        silence-aware segment planning + streaming engine
  audio.py           ffmpeg streaming decode/encode, RMS envelope
  cli.py             `reusemac enhance ...`
scripts/
  export_coreml.py   torch -> .mlpackage (experimental, slow)
  benchmark.py       per-backend RTF/RSS
  smoke_torch.py / test_mlx_vs_torch.py / bench_scan*.py   experiments & verification
tests/               pytest smoke tests (scan equivalence, chunk planning)
weights/             model.safetensors + config.json (downloaded)
```

## License / attribution

Model weights: NVIDIA OpenMDW-1.1 (see upstream model card). Architecture code
adapted from NVIDIA's SEMamba files in the HF repo. This port is for
personal/research use; check upstream terms for commercial deployment.
