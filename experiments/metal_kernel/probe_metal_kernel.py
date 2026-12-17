"""Probe: does mx.fast.metal_kernel work on this MLX 0.32.5 / M4 Pro, and what
does the auto-generated Metal signature look like?"""
import mlx.core as mx

source = '''
    uint elem = thread_position_in_grid.x;
    T tmp = inp[elem];
    out[elem] = metal::exp(tmp);
'''

kernel = mx.fast.metal_kernel(
    name="myexp",
    input_names=["inp"],
    output_names=["out"],
    source=source,
)

a = mx.random.normal(shape=(4, 16)).astype(mx.float16)
out = kernel(
    inputs=[a],
    template=[("T", mx.float16)],
    grid=(a.size, 1, 1),
    threadgroup=(256, 1, 1),
    output_shapes=[a.shape],
    output_dtypes=[a.dtype],
    verbose=True,
)[0]
mx.eval(out)
print("allclose:", mx.allclose(out, mx.exp(a)))
