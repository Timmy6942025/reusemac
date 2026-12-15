import time, sys
import numpy as np, torch
sys.path.insert(0, "/Users/Timothy/reusemac")
from reusemac.pytorch_model import associative_scan, loop_scan, cumsum_scan
import mlx.core as mx

def bench(fn, warmup=2, reps=5):
    for _ in range(warmup): fn()
    t0 = time.time()
    for _ in range(reps): fn()
    return (time.time() - t0) / reps

for (B, L) in [(162, 100), (100, 162)]:
    print(f"--- shape B={B} D=256 N=16 L={L}  ({B*256*16*L/1e6:.0f}M elts) ---")
    a_t = (torch.rand(B, 256, 16, L) * 0.9 + 0.05)
    b_t = torch.randn(B, 256, 16, L)
    loga_t = torch.log(a_t)
    at_m, bt_m = a_t.to("mps"), b_t.to("mps")
    loga_m = loga_t.to("mps")
    def sync(): torch.mps.synchronize()
    for name, fn in [("mps loop", lambda: loop_scan(at_m, bt_m)),
                     ("mps assoc8", lambda: associative_scan(at_m, bt_m, chunk=8)),
                     ("mps cumsum16", lambda: cumsum_scan(loga_m, bt_m, chunk=16))]:
        fn(); sync()
        t0 = time.time()
        for _ in range(5): fn()
        sync(); print(f"  {name}: {(time.time()-t0)/5*1000:.1f} ms")
    # cpu loop
    def cpu_loop():
        return loop_scan(a_t, b_t)
    print(f"  cpu loop: {bench(cpu_loop, warmup=1, reps=2)*1000:.1f} ms")
    def cpu_loop16():
        return loop_scan(a_t.half(), b_t.half())
    print(f"  cpu loop fp16: {bench(cpu_loop16, warmup=1, reps=2)*1000:.1f} ms")
    # mps fp16 loop
    at_h, bt_h = at_m.half(), bt_m.half()
    def mps_loop16():
        return loop_scan(at_h, bt_h)
    mps_loop16(); sync()
    t0 = time.time()
    for _ in range(5): mps_loop16()
    sync(); print(f"  mps loop fp16: {(time.time()-t0)/5*1000:.1f} ms")

    # MLX
    a_x = mx.array(a_t.numpy()); b_x = mx.array(b_t.numpy()); loga_x = mx.array(loga_t.numpy())
    def mx_loop(a=a_x, b=b_x):
        h = mx.zeros(a.shape[:-1])
        outs = []
        for t in range(a.shape[-1]):
            h = a[..., t] * h + b[..., t]
            outs.append(h)
        return mx.stack(outs, axis=-1)
    def mx_doubling(a=a_x, b=b_x, chunk=16):
        L = a.shape[-1]; h = mx.zeros(a.shape[:-1]); outs = []
        for s in range(0, L, chunk):
            ac, bc = a[..., s:s+chunk], b[..., s:s+chunk]
            off = 1
            while off < ac.shape[-1]:
                ap, bp = ac[..., :-off], bc[..., :-off]
                acur, bcur = ac[..., off:], bc[..., off:]
                ac = mx.concatenate([ac[..., :off], acur * ap], axis=-1)
                bc = mx.concatenate([bc[..., :off], acur * bp + bcur], axis=-1)
                off *= 2
            outs.append(bc + ac * h[..., None])
            h = outs[-1][..., -1]
        return mx.concatenate(outs, axis=-1) if len(outs) > 1 else outs[0]
    def mx_cumsum(loga=loga_x, b=b_x, chunk=16):
        L = loga.shape[-1]; h = mx.zeros(loga.shape[:-1]); outs = []
        for s in range(0, L, chunk):
            A = mx.exp(mx.cumsum(loga[..., s:s+chunk], axis=-1))
            ho = A * (mx.cumsum(b[..., s:s+chunk] / A, axis=-1) + h[..., None])
            outs.append(ho); h = ho[..., -1]
        return mx.concatenate(outs, axis=-1) if len(outs) > 1 else outs[0]
    for name, fn in [("mlx loop", mx_loop), ("mlx doubling16", mx_doubling), ("mlx cumsum16", mx_cumsum)]:
        r = fn(); mx.eval(r)
        t0 = time.time()
        for _ in range(5):
            r = fn(); mx.eval(r)
        print(f"  {name}: {(time.time()-t0)/5*1000:.1f} ms")
    # correctness vs torch loop
    ref = loop_scan(a_t, b_t).numpy()
    print("  mlx loop err:", float(mx.max(mx.abs(mx_loop() - mx.array(ref)))))
    print("  mlx doubling err:", float(mx.max(mx.abs(mx_doubling() - mx.array(ref)))))
