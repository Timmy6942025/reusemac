# Server GPU deployment (Modal)

Run the same RE-USE pipeline on rented NVIDIA GPUs with NVIDIA's fused
`mamba_ssm` kernel. Local side: decode/encode on the Mac; GPU side: model only.

```bash
modal run modal_app.py --input in.wav --output out.wav                  # L4, 48 kHz
modal run modal_app.py --input in.wav --output out.wav --gpu A100-40GB --window 36 --hop 36
```

## Modal pricing (Dec 2026)

| resource | price |
|---|---|
| T4 | $0.54 / hr |
| L4 | $0.74 / hr |
| A10 | $0.99 / hr |
| L40S | $1.99 / hr |
| A100 40 GB | $2.19 / hr |
| A100 80 GB | $2.69 / hr |
| H100 SXM5 | $4.29 / hr |
| H200 | $4.99 / hr |
| B200 / B300 | $7.49 / $8.99 / hr |
| CPU | $0.047 / core / hr |
| RAM | $0.008 / GiB / hr |

Starter plan includes **$30/month free credits** (Team: $100).

## Measured on this project (30 s clip, 48 kHz, warm container)

| GPU | config | RTF (end-to-end) | $ per audio-minute | 10-min file |
|---|---|---|---|---|
| L4 | 24 s windows, 50 % overlap | 1.68 | ~$0.021 | ~17 min |
| L40S | single pass (36 s window) | 0.515 | ~$0.017 | ~5.3 min |
| L40S | + bf16 autocast | **0.461** | ~$0.015 | ~4.7 min |
| A100 40 GB | single pass (36 s window) | 0.564 | ~$0.021 | ~6 min |

Precision notes: **bf16 autocast is safe** (SI-SDR 44.3 dB vs fp32 output,
corr 0.999982) and ~10 % faster. **fp16 autocast is not** (all-NaN output:
the state recurrence overflows fp16's range); the backend adds a
non-finite fp32 fallback per window for this reason.

(Beware RTF claims from other sources: 0.09 on L40S would be 5.7x faster
than measured here; that figure matches the iPhone 17 Pro MLX port, not a
server GPU.)

Per-audio-minute cost is nearly identical across GPUs: faster GPUs cost
proportionally more. Cheapest configuration measured so far: L4 with
hop = window (no overlap averaging), ≈ RTF 0.84 ≈ **$0.010/audio-min** →
~$0.10 for your 10-minute sermon. Your $30 credits ≈ 1400+ minutes of audio.

Context: the HF Space (A100) runs at RTF ≈ 0.64 on short clips; the A100
single-pass config here matches that per audio second, with the whole file in
one model pass (highest quality, no chunk seams).

## What "under one minute" would take

For a 10-minute file: RTF 0.1. Best measured is 0.564 (A100) → ~5.6× short.
Remaining levers: H100 (~2×), fp16 autocast (~2×), CUDA graphs (~1.3×),
window batching. Even all together is borderline for 10 minutes; it is
comfortably achieved for 1-minute inputs (A100 ≈ 34 s).

## Quality notes for the server path

- Whole-file single pass when it fits in VRAM → exactly the HF Space behaviour.
- Same STFT scaling, mean downmix, sweep-artifact fix, and overlap-add engine
  as the Mac path (shared `reusemac` package).
- The Mac port is numerically verified against NVIDIA's ONNX export
  (100 dB waveform SI-SDR); on CUDA the original fused kernel is used directly.
