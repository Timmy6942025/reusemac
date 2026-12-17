"""Probe: what can be passed into a metal_kernel body?
- template entries that are ints
- are shape/stride arrays available (inp_shape / inp_strides)?
"""
import mlx.core as mx

# Probe 1: int template entry + shape arrays
source = '''
    uint elem = thread_position_in_grid.x;
    T tmp = inp[elem];
    // try shape and stride access
    out[elem] = tmp * T(L) + T(inp_shape[0]) + T(inp_strides[0]);
'''
try:
    kernel = mx.fast.metal_kernel(
        name="probe_int_template",
        input_names=["inp"],
        output_names=["out"],
        source=source,
    )
    a = mx.arange(16).astype(mx.float16).reshape(4, 4)
    out = kernel(
        inputs=[a],
        template=[("T", mx.float16), ("L", 3)],
        grid=(a.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[a.shape],
        output_dtypes=[a.dtype],
        verbose=True,
    )[0]
    mx.eval(out)
    print("PROBE1 OK:", out.reshape(4, 4)[0])
except Exception as e:
    print("PROBE1 FAILED:", type(e).__name__, e)
