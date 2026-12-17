# Feasibility: fused Metal selective scan on MLX 0.32.5 / Apple M4 Pro

Environment: macOS 27, M4 Pro (`applegpu_g16s`, 24 GB unified memory), MLX 0.32.5,
Python 3.11 (`/Users/Timothy/reusemac/.venv/bin/python`). All probes live in this folder.

## TL;DR

**MLX 0.32.5 ships a first-class custom-kernel extension point: `mx.fast.metal_kernel`.**
It JIT-compiles a Metal function from a source string and runs it on MLX arrays.
A probe fused scan kernel (`h_t = a_t*h_{t-1} + b_t`) was written and measured against the
Python loop: **~6x to ~12.6x faster than the eager loop** (and ~2-4.4x faster than the
`mx.compile`d loop), reaching **141-217 GB/s** (device peak is ~273 GB/s; the final-state-only
variant hits ~79% of peak). No pip install, no ctypes, no PyObjC needed. This is the
recommended path.

## 1. What exists in MLX 0.32.5 (facts, with evidence)

`mx.fast` namespace (from `dir(mx.fast)`):

```
cross_entropy, cuda_kernel, gated_delta_update, layer_norm, metal_kernel,
precompiled_cuda_kernel, rms_norm, rope, scaled_dot_product_attention
```

- **`mx.fast.metal_kernel`** - the extension point. Signature:
  `metal_kernel(name, input_names, output_names, source, header='', ensure_row_contiguous=True, atomic_outputs=False, compile_options=None) -> callable`.
  `source` is the *body* of a Metal function; the full signature is generated.
  `compile_options` supports `"math_mode"`: `"safe" | "relaxed" | "fast"`.
- `mx.fast.cuda_kernel` / `mx.fast.precompiled_cuda_kernel` - CUDA only, irrelevant here.
- `mx.fast.gated_delta_update` - an already-fused SSM-family primitive (Gated DeltaNet,
  shapes `[B,T,H,D]`), *not* the Mamba selective scan; interesting as proof MLX writes
  fused recurrent primitives, but not a drop-in.
- `mx.metal` - runtime control only: `clear_cache`, `device_info`, `get_active_memory`,
  `get_cache_memory`, `get_peak_memory`, `is_available`, `is_nax_available`,
  `reset_peak_memory`, `set_cache_limit`, `set_memory_limit`, `set_wired_limit`,
  `start_capture`, `stop_capture`. No kernel authoring.
- `mx.custom_function` - autograd/vmap hook for custom ops (useful if the scan needs
  gradients), not a kernel API.
- `mx.compile` - graph compilation of MLX ops.
- No `mx.scan` / `mx.associative_scan` at the top level.

### What the generated Metal signature looks like (probe: `probe_metal_kernel.py`, `probe_template.py`)

For `mx.fast.metal_kernel(name="probe_int_template", input_names=["inp"], output_names=["out"], ...)`
called with `template=[("T", mx.float16), ("L", 3)]`, `verbose=True` prints:

```metal
template <typename T, int L>
[[kernel]] void custom_kernel_probe_int_template_float16_t_3_float16_t_float16_t(
  const device float16_t* inp [[buffer(0)]],
  const constant int* inp_shape [[buffer(1)]],
  const constant int64_t* inp_strides [[buffer(2)]],
  device float16_t* out [[buffer(3)]],
  uint3 thread_position_in_grid [[thread_position_in_grid]]) { ... }
```

So in practice you get:
- arbitrary template specializations: **dtypes and ints** (`T`, `L`, `DN`, `N`, ...),
  specialized at JIT time per call;
- **`<input>_shape` (int32) and `<input>_stride`s (int64) arrays** passed automatically;
- multiple inputs/outputs as separate buffers, `atomic_outputs` option, `header` for helpers;
- `threadgroup` (threadgroup memory) argument on launch, and the body is plain Metal, so
  `threadgroup` declarations / barriers can be used inside;
- bf16 works (`probe` in this folder: bf16 in, fp32 accumulation, correct final state).
  `float16_t`/`bfloat16_t` map to `T`; MLX's `utils.h` is available to the JIT compile.

### Shipped artifacts

`/Users/Timothy/reusemac/.venv/lib/python3.11/site-packages/mlx/`:
- `lib/libmlx.dylib` (21.9 MB) - contains the exported symbol
  `mlx::core::fast::metal_kernel(std::string const&, std::vector<std::string> const&, ...)`
  (confirmed with `nm -gU`).
- `lib/mlx.metallib` (**224.8 MB**) - MLX's own precompiled Metal kernels (cumsum, conv,
  GEMMs, sort, etc. are hand-written Metal).
- `include/metal_cpp/Metal/*.hpp` - Metal-cpp headers.
- **No `.metal` source files are shipped** (`find ... -name "*.metal"` → empty), but
  `strings libmlx.dylib` contains 17 embedded `[[kernel]]` source strings and a reference to
  `core/mlx/backend/metal/kernels//mlx.metal` - i.e. MLX embeds its own kernel sources and
  JIT-compiles them at runtime too (a JIT error from our probe even pointed at
  `mlx/backend/metal/kernels/utils.h:548`). The custom-kernel path uses exactly the same
  machinery.

## 2. Alternatives that don't use `mx.fast.metal_kernel`

Checked on this machine:

| Option | Status here | Verdict |
|---|---|---|
| (a) PyObjC + Metal / MPSGraph | **`pyobjc` and `Metal` modules are NOT installed** (`import Metal` fails) | Would need `pip install pyobjc-framework-Metal`; far more boilerplate (device, library, pipeline state, buffers) than `metal_kernel`, no advantage |
| (b) PyTorch MPS custom ops | **torch 2.15.0 is installed and DOES expose `torch.mps.compile_shader` and `torch.mps.load_metallib`** - so the "no custom kernel API" assumption is false for this version | Real path, but data must live in torch MPS tensors; bridging MLX↔torch per op adds copies/syncs. Only sensible if the whole scan (or model) runs in torch |
| (c) Standalone Metal dylib via ctypes | Feasible: `mx.array` supports the buffer protocol (`memoryview(a)` works) and `np.asarray(mx.array)` **shares memory** (zero-copy on unified memory) | Workable fallback, but you re-implement what `metal_kernel` already does (compilation, arg binding, dispatch). Effort M-L, no expected speed advantage |
| (d) coremltools custom layers | coremltools 9.0 installed; custom layers are the legacy deprecated path and run through Core ML, not in the MLX stream | Not recommended |

## 3. Measured speedup (probe kernels: `scan_bench.py`, `scan_bench_tuned.py`)

Kernel: one thread per `(b,d,n)` lane, `h` in a register, loop over `L`; `a`,`b` are
`[B,L,D,N]` contiguous, `out` is either the full `h` sequence or the final state.
Correctness checked against the MLX loop (`mx.allclose` → True, fp32 and bf16).

| shape B,L,D,N (fp32) | MLX loop | `mx.compile`d loop | fused (full h) | fused (final state) | speedup vs loop |
|---|---|---|---|---|---|
| 2,1024,256,16 | 6.9-8.1 ms (~12 GB/s eq.) | 3.1 ms (~32 GB/s eq.) | 0.71 ms (141 GB/s) | 0.39 ms (173 GB/s) | **9.6x** (4.4x vs compiled) |
| 1,512,256,16 | 2.8 ms | - | 0.34 ms (75 GB/s) | 0.19 ms (89 GB/s) | **8.4x** |
| 2,4096,256,16 | 28.5 ms | - | 2.26 ms (178 GB/s) | 1.27 ms (211 GB/s) | **12.6x** |
| 1,2048,1024,16 | 11.5 ms | - | 1.91 ms (211 GB/s) | 1.24 ms (217 GB/s) | **6.0x** |

Notes:
- The loop is **dispatch-bound**, not bandwidth-bound, in these probes: thousands of tiny
  elementwise ops. Effective bandwidth of the loop is 12-33 GB/s, not 160 GB/s.
- The fused kernel reaches 141-217 GB/s, i.e. up to ~79% of the M4 Pro's ~273 GB/s peak.
  The per-lane version beat an N-in-registers variant (128 vs 69 GB/s at the first shape) -
  coalescing across the warp matters more than per-thread reuse.
- If a particular loop implementation really sustains ~160 GB/s, the fused kernel's
  measured ceiling (~217 GB/s on this device) still gives ~1.3-1.4x from bandwidth alone,
  plus the dispatch elimination. The "2-5x" estimate is therefore plausible but
  **conservative** for the measured workload; 6-12x is what the probe shows.

## 4. Ranked options

| # | Option | Effort | Expected speedup | Risk |
|---|---|---|---|---|
| 1 | **`mx.fast.metal_kernel`**, single-pass lane-parallel scan (probe already written) | **S-M** | **6-12x vs loop; 2-4.4x vs compiled loop** | Low. Main limits: lanes = B*D*N parallelism (B=1 still 4096+ lanes); needs `mx.custom_function` if gradients are required; array must be row-contiguous (default true) |
| 2 | Same API, **two-pass chunked scan** (split L into chunks, store per-chunk `(A,B)` composites, combine) for small B / very long L or to raise occupancy | M | Same or better when underfilled; ~2 dispatches instead of 1 | Medium (indexing, extra scratch buffer) |
| 3 | Same API, **scan fused with `y = C·h`** (never materialize the h sequence; only `y [B,L,D]`) | S-M | Extra ~1/3 traffic saved vs full-h variant | Low |
| 4 | Standalone `.metal` → dylib via ctypes (zero-copy through `mx.array` buffer protocol) | M-L | ~Same as #1 | Medium-high: manual compile step, arg marshalling, no MLX op integration |
| 5 | `torch.mps.compile_shader` (torch 2.15) | M | Unknown; plus MLX↔torch bridge cost | High for an MLX model |
| 6 | PyObjC Metal / MPSGraph | L | ~Same as #1 | High; requires installing pyobjc-framework-Metal |
| 7 | coremltools custom layer | L | Poor | Deprecated path |

## 5. Recommendation

1. Implement the scan with **`mx.fast.metal_kernel`** (option 1). Everything needed is in the
   installed MLX 0.32.5; the probe in this folder is already a working prototype showing
   correctness and 6-12x.
2. Fuse `y = C·h` into the same kernel (option 3) so `h` never goes to memory.
3. If B is small and L is long, add the two-pass chunked variant (option 2) to keep the GPU
   saturated.
4. Keep the pure-MLX loop as the fallback for gradients / non-contiguous cases, or wrap the
   kernel in `mx.custom_function` with a hand-written VJP.
5. Do not pursue PyObjC, coremltools, or a ctypes dylib - they add effort without beating
   what `metal_kernel` already achieves.
