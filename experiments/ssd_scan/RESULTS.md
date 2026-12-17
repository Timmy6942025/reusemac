# Chunked-matmul selective scan vs sequential loop (MLX, M4 Pro 24 GB)

`ssd_scan.py` implements `h_t = a_t h_{t-1} + b_t` (`a,b,h: [B,L,D,N]`) as a
chunked scan: inside a chunk of `k` steps `h_t = u_t * (sum_{i<=t} v_i b_i + a_0 h_in)`
with `u = exp(cs_t - cs_0) <= 1`, `v = exp(cs_0 - cs_i) >= 1`, `cs = cumsum(log a)`.
The intra-chunk causal prefix is a lower-triangular `[k,k]` matmul against the
`[k, D*N]` block of `v*b` (mode `matmul`; `cumsum` is the equivalent no-matmul
variant); the inter-chunk state is carried by a loop over `L/k` chunks.

## Correctness (B=162, L=300, D=256, N=16, fp32 loop as reference)

max abs error of `h` / of the fused readout `y`:

| variant | fp32 h | fp32 y | fp16 h | fp16 y |
|---|---|---|---|---|
| loop | 0 | 0 | 1.81e-03 | 4.34e-03 |
| chunk k=16 | 2.68e-07 | 8.35e-07 | 2.26e-04 | 4.48e-04 |
| chunk k=32 | 2.68e-07 | 6.26e-07 | 2.35e-04 | 4.47e-04 |
| chunk k=64 | 2.98e-07 | 7.15e-07 | 9.12e-02 | 2.00e-01 |
| chunk k=128 | 2.98e-07 | 7.15e-07 | 1.31e-01 | 4.05e-01 |
| cumsum k=64 | 2.68e-07 | - | 9.12e-02 | - |

- fp32: chunked is exact to fp32 round-off at every `k` (the factorization is exact).
- fp16: fine up to k=32 (better than the fp16 loop); breaks at k>=64 because
  `v = exp(-cs)` overflows the fp16 range when the decay accumulated in one chunk
  exceeds ~e^11 (clamped, so no NaN, but the `t == i` term is under-estimated).
  For fp16 use k<=32, or run the intra matmul in fp32 (`cd=mx.float32`).
- Stress test (dt_scale=0.3, k=128): output finite, no NaNs from the clamp.

## Speed

Medians of 5 reps (2 warmups), `mx.compile` on the loop (as in the model) and on
the whole chunked chunk-loop. `B=162` fp32/fp16 and `B=482` fp16, `L=300, D=256, N=16`.

| shape | variant | h (ms) | y (ms) | speedup h | speedup y |
|---|---|---|---|---|---|
| main fp32 | loop | 32.96 | 35.15 | 1.00 | 1.00 |
| | chunk k=16 | 139.92 | - | 0.24 | - |
| | chunk k=32 | 136.40 | - | 0.24 | - |
| | chunk k=64 | 175.47 | 95.76 | 0.19 | 0.37 |
| | chunk k=128 | 161.55 | - | 0.20 | - |
| | cumsum k=64 | 101.92 | - | 0.32 | - |
| main fp16 | loop | 13.24 | 19.39 | 1.00 | 1.00 |
| | chunk k=16 | 102.95 | - | 0.13 | - |
| | chunk k=32 | 143.49 | - | 0.09 | - |
| | chunk k=64 | 185.41 | 127.47 | 0.07 | 0.15 |
| | chunk k=128 | 173.80 | - | 0.08 | - |
| | cumsum k=64 | 164.69 | - | 0.08 | - |
| freq fp16 (B=482) | loop | 30.86 | 47.76 | 1.00 | 1.00 |
| | chunk k=16 (eager) | 1258.21 | - | 0.02 | - |
| | chunk k=32 (eager) | 1074.51 | - | 0.03 | - |
| | chunk k=64 (eager) | 844.88 | - | 0.04 | - |
| | chunk k=128 | killed | - | - | - |

An earlier run with the chunked path *not* compiled was even slower (0.03-0.16x
for the main shape). `freq` had to run the chunked path eagerly (per-chunk eval,
memory-bounded); the compiled variant at B=482 was killed by memory pressure
before producing numbers.

## Verdict

**No - the chunked-matmul formulation does not beat the sequential loop in MLX.**
Best case is k=64-128 in fp32 at ~0.2-0.4x of the loop (2.5-5x slower); fp16 and
the larger B are worse. Expected end-to-end impact of swapping the scan in the
model: a clear slowdown, so it is not worth pursuing on this stack.

Reasons:
1. `mx.compile` already makes the L-step loop bandwidth-efficient (~70-115 GB/s
   of useful traffic; the per-step kernels are fused), so there is little
   launch-latency left to recover.
2. The chunked form must materialize full-sequence intermediates
   (`u, v, x, p` in `[B,L,D,N]`) - roughly 6-10 full memory passes vs ~2-3 for
   the loop. MLX has no fused custom kernel, so each pass is a separate kernel.
3. Intra-chunk matmul flops grow with `k` (`2*B*L*k*D*N`); at k=128 the matmul
   alone costs ~35 ms/chunk in fp32, more than the whole loop.

## Caveats

- The machine was under heavy memory pressure during the runs (swap 4-13 GB
  used by other agents); absolute ms vary 2-3x between runs (loop h measured
  21/33/36 ms in different runs). The speedup ratios were consistently < 0.4
  in every run, so the verdict is robust to the noise; the exact ratios are not.
- `freq` (B=482) numbers for the chunked path come from the eager variant; the
  compiled one exceeded available memory.
- The clamp at exp(80)/exp(10.5) trades exactness for finiteness in extreme
  decay ranges (see correctness note); fp16 with k>=64 needs the fp32 matmul.
- Padding the sequence to a multiple of `k` (a=1, b=0) is exact for `h` but
  adds up to `k-1` wasted steps.
