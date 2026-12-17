"""Scan-level micro-benchmark: current (stack h, then einsum with C) vs
fused-y (compute y_t = sum_N h_t*C_t inside the loop, never store h).

Both under mx.compile, sequence-major layout, realistic 16 kHz 6 s shapes.
"""
import time
import numpy as np
import mlx.core as mx

def bench(fn, n=5):
    r = fn(); mx.eval(r)
    t0 = time.time()
    for _ in range(n):
        r = fn(); mx.eval(r)
    return (time.time() - t0) / n * 1000

def make(B, L, D=256, N=16):
    a = mx.array((np.random.rand(B, L, D, N) * 0.9 + 0.05).astype(np.float16))
    b = mx.array(np.random.randn(B, L, D, N).astype(np.float16))
    C = mx.array(np.random.randn(B, L, N).astype(np.float32))
    return a, b, C

def scan_store(a, b):
    h = mx.zeros((a.shape[0], a.shape[2], a.shape[3]), dtype=a.dtype)
    outs = []
    for t in range(a.shape[1]):
        h = a[:, t] * h + b[:, t]
        outs.append(h)
    return mx.stack(outs, axis=1)

def scan_fused_y(a, b, C):
    h = mx.zeros((a.shape[0], a.shape[2], a.shape[3]), dtype=a.dtype)
    ys = []
    for t in range(a.shape[1]):
        h = a[:, t] * h + b[:, t]
        ys.append(mx.sum(h.astype(mx.float32) * C[:, t, None, :], axis=-1))
    return mx.stack(ys, axis=1)

def y_from_stored(h, C):
    return mx.sum(h.astype(mx.float32) * C[:, :, None, :], axis=-1)

for B, L in [(162, 300), (482, 300)]:  # time scan at 16k/6s: batch F'=162 L=T'=300
    a, b, C = make(B, L)
    cs = mx.compile(scan_store)
    cf = mx.compile(scan_fused_y)
    t1 = bench(lambda: cs(a, b))
    h = cs(a, b)
    t2 = bench(lambda: y_from_stored(h, C))
    t3 = bench(lambda: cf(a, b, C))
    y1 = y_from_stored(cs(a, b), C)
    y2 = cf(a, b, C)
    err = float(mx.max(mx.abs(y1 - y2)))
    print(f"B={B} L={L}: store={t1:.1f}ms + einsum={t2:.1f}ms = {t1+t2:.1f}ms | fused-y={t3:.1f}ms "
          f"| speedup {(t1+t2)/t3:.2f}x err={err:.2g}")
