"""Fused selective-scan probe: h_t = a_t * h_{t-1} + b_t, tensors [B, L, D, N].

Compares:
  1. MLX Python loop (eager and mx.compile'd)
  2. mx.fast.metal_kernel fused scan (one thread per (b, d, n) lane)
  3. mx.fast.metal_kernel fused scan (one thread per (b, d), N in registers)

This is a probe, not production code.
"""
import time
import mlx.core as mx

B, L, D, N = 2, 1024, 256, 16
DT = mx.float32
DN = D * N


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) / iters


a = mx.random.normal(shape=(B, L, D, N)).astype(DT) * 0.5
b = mx.random.normal(shape=(B, L, D, N)).astype(DT)


# ---- reference: python loop ----
def scan_loop(a, b):
    h = mx.zeros((B, D, N), dtype=DT)
    for t in range(L):
        h = a[:, t] * h + b[:, t]
    return h


scan_loop_compiled = mx.compile(scan_loop)

# ---- fused kernel, one thread per (b, d, n) lane ----
lane_source = '''
    uint lane = thread_position_in_grid.x;      // in [0, B*D*N)
    uint n = lane % N;                          // innermost
    uint bd = lane / N;
    uint off = bd * N + n;                       // (b*D + d)*N + n
    uint base = (off / (DN)) * (L * DN) + off;   // b*L*DN + d*N + n
    T h = T(0);
    for (int l = 0; l < L; ++l) {
        uint idx = base + l * DN;
        h = a[idx] * h + b[idx];
        out[idx] = h;
    }
'''
lane_kernel = mx.fast.metal_kernel(
    name="scan_lane",
    input_names=["a", "b"],
    output_names=["out"],
    source=lane_source,
)

# ---- fused kernel, one thread per (b, d), N accumulators in registers ----
vec_source = '''
    uint bd = thread_position_in_grid.x;        // in [0, B*D)
    uint base = bd * N;                          // within one [L, D*N] slab
    uint batch = bd / D;
    base += batch * (L * DN);                    // b*L*DN + d*N
    T h[N];
    for (int n = 0; n < N; ++n) h[n] = T(0);
    for (int l = 0; l < L; ++l) {
        uint idx = base + l * DN;
        for (int n = 0; n < N; ++n) {
            h[n] = a[idx + n] * h[n] + b[idx + n];
            out[idx + n] = h[n];
        }
    }
'''
vec_kernel = mx.fast.metal_kernel(
    name="scan_vec",
    input_names=["a", "b"],
    output_names=["out"],
    source=vec_source,
)


def run_lane():
    return lane_kernel(
        inputs=[a, b],
        template=[("T", DT), ("L", L), ("DN", DN), ("N", N)],
        grid=(B * D * N, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, D, N)],
        output_dtypes=[DT],
    )[0]


def run_vec():
    return vec_kernel(
        inputs=[a, b],
        template=[("T", DT), ("L", L), ("DN", DN), ("N", N), ("D", D)],
        grid=(B * D, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, L, D, N)],
        output_dtypes=[DT],
    )[0]


# correctness
ref = mx.stack([scan_loop(a, b)[t] for t in range(0)]) if False else scan_loop(a, b)
mx.eval(ref)
out_lane = run_lane()
mx.eval(out_lane)
print("lane final-state match:", mx.allclose(out_lane[:, -1], ref, atol=1e-5, rtol=1e-5))
out_vec = run_vec()
mx.eval(out_vec)
print("vec  final-state match:", mx.allclose(out_vec[:, -1], ref, atol=1e-5, rtol=1e-5))

# timing
bytes_moved = a.nbytes + b.nbytes + a.nbytes  # read a,b + write out
t_loop = bench(lambda: scan_loop(a, b))
t_loop_c = bench(lambda: scan_loop_compiled(a, b))
t_lane = bench(run_lane)
t_vec = bench(run_vec)

print(f"\nshape B={B} L={L} D={D} N={N} dtype=fp32")
print(f"loop            : {t_loop*1e3:8.3f} ms   ({bytes_moved/t_loop/1e9:6.1f} GB/s equiv)")
print(f"loop compiled   : {t_loop_c*1e3:8.3f} ms   ({bytes_moved/t_loop_c/1e9:6.1f} GB/s equiv)")
print(f"fused lane      : {t_lane*1e3:8.3f} ms   ({bytes_moved/t_lane/1e9:6.1f} GB/s)")
print(f"fused vec(N reg): {t_vec*1e3:8.3f} ms   ({bytes_moved/t_vec/1e9:6.1f} GB/s)")
print(f"speedup lane vs loop: {t_loop/t_lane:.2f}x ; vec vs loop: {t_loop/t_vec:.2f}x")
print(f"speedup lane vs compiled: {t_loop_c/t_lane:.2f}x ; vec vs compiled: {t_loop_c/t_vec:.2f}x")
