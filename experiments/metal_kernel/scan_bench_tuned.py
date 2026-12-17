"""Probe 2: tune the fused lane-scan kernel across shapes / threadgroup sizes,
and compare full-h output vs final-state-only output."""
import time
import mlx.core as mx

DT = mx.float32
N = 16

kernel = mx.fast.metal_kernel(
    name="scan_lane2",
    input_names=["a", "b"],
    output_names=["out"],
    source='''
    uint lane = thread_position_in_grid.x;      // in [0, B*D*N)
    uint n = lane % N;
    uint bd = lane / N;
    uint off = bd * N + n;
    uint base = (off / (DN)) * (L * DN) + off;
    T h = T(0);
    for (int l = 0; l < L; ++l) {
        uint idx = base + l * DN;
        h = a[idx] * h + b[idx];
        out[idx] = h;
    }
''',
)

kernel_final = mx.fast.metal_kernel(
    name="scan_lane_final",
    input_names=["a", "b"],
    output_names=["out"],
    source='''
    uint lane = thread_position_in_grid.x;
    uint n = lane % N;
    uint bd = lane / N;
    uint off = bd * N + n;
    uint base = (off / (DN)) * (L * DN) + off;
    T h = T(0);
    for (int l = 0; l < L; ++l) {
        uint idx = base + l * DN;
        h = a[idx] * h + b[idx];
    }
    out[off] = h;
''',
)


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) / iters


def run(k, a, b, B, L, D, out_shape, tg):
    return k(
        inputs=[a, b],
        template=[("T", DT), ("L", L), ("DN", D * N), ("N", N)],
        grid=(B * D * N, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[DT],
    )[0]


for (B, L, D) in [(2, 1024, 256), (1, 512, 256), (2, 4096, 256), (1, 2048, 1024)]:
    a = mx.random.normal(shape=(B, L, D, N)).astype(DT) * 0.5
    b = mx.random.normal(shape=(B, L, D, N)).astype(DT)
    # reference loop
    def loop():
        h = mx.zeros((B, D, N), dtype=DT)
        for t in range(L):
            h = a[:, t] * h + b[:, t]
        return h
    t_loop = bench(loop, warmup=1, iters=3)
    best = None
    for tg in (64, 128, 256, 512):
        t = bench(lambda: run(kernel, a, b, B, L, D, (B, L, D, N), tg))
        if best is None or t < best[1]:
            best = (tg, t)
    t_final = bench(lambda: run(kernel_final, a, b, B, L, D, (B, D, N), best[0]))
    full_bytes = 3 * a.nbytes
    final_bytes = 2 * a.nbytes + B * D * N * 4
    print(f"B={B} L={L} D={D}: loop {t_loop*1e3:7.2f} ms | fused-full {best[1]*1e3:7.3f} ms "
          f"(tg={best[0]}, {full_bytes/best[1]/1e9:5.1f} GB/s) | fused-final {t_final*1e3:7.3f} ms "
          f"({final_bytes/t_final/1e9:5.1f} GB/s) | speedup {t_loop/best[1]:6.2f}x")
