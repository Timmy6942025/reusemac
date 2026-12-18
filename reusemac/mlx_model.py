"""MLX port of SEMamba (NHWC throughout). Primary backend for Apple Silicon.

Weight conversion from the HF safetensors checkpoint (done once at load):
- Conv2d [O,I,H,W] -> MLX (C_out,KH,KW,C_in): transpose(0,2,3,1)
- Linear [out,in]  -> stored transposed for matmul: transpose(0,1)
- depthwise Conv1d [D,1,K] -> [D,K,1] for mx.conv1d(groups=D)
- A_log -> A = -exp(A_log) precomputed
Everything else identical. The selective scan uses the sequence-major
[B, L, D, N] loop (exact recurrence, coalesced) — same trick as the torch port.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np


def load_params(safetensors_path: str, dtype=mx.float32) -> dict:
    from safetensors.numpy import load_file
    raw = load_file(safetensors_path)
    P: dict[str, mx.array] = {}
    for k, v in raw.items():
        if k.endswith("A_log"):
            P[k] = mx.array(-np.exp(v.astype(np.float32)))  # store A directly
        elif k.endswith("conv1d.weight"):
            P[k] = mx.array(np.ascontiguousarray(v.transpose(0, 2, 1)))  # [D,K,1]
        elif v.ndim == 4 and k.endswith(".weight"):
            P[k] = mx.array(np.ascontiguousarray(v.transpose(0, 2, 3, 1)))  # Conv2d -> MLX
        elif v.ndim == 2 and k.endswith(".weight") and "A_log" not in k:
            P[k] = mx.array(np.ascontiguousarray(v.T))  # Linear weight transposed
        else:
            P[k] = mx.array(v)
    if dtype != mx.float32:
        P = {k: (v.astype(dtype) if v.dtype == mx.float32 else v) for k, v in P.items()}
    return P


# ---------------------------------------------------------------- metal scan
# Fused selective scan via mx.fast.metal_kernel (MLX >= 0.29 on Apple GPUs).
# One thread per (batch, channel, state) lane; h lives in a register for the
# whole sequence, so the L-step recurrence is a single kernel launch instead
# of L dispatches. Measured 6-12x vs the eager loop in probes.
_SCAN_SRC = r'''
    uint lane = thread_position_in_grid.x;      // in [0, B*D*N)
    if (lane >= uint(BDN)) return;
    uint n = lane % N;
    uint off = lane % DN;                       // (d*N + n) within one batch element
    uint batch = lane / DN;
    uint base = batch * (L * DN) + off;         // b*L*DN + d*N + n
    uint cbase = batch * (L * N) + n;           // C is [B, L, N]
    float h = 0.0f;
    for (int l = 0; l < L; ++l) {
        uint idx = base + l * DN;
        h = float(a[idx]) * h + float(b[idx]);
        float part = h * float(C[cbase + l * N]);
        for (uint dlt = uint(N / 2); dlt > 0; dlt >>= 1) {
            part += simd_shuffle_down(part, dlt);
        }
        if (n == 0) out[batch * (L * D) + l * D + (off / N)] = part;
    }
'''
# Fused Mamba block kernel: computes dt=softplus(dt_pre), a=exp(dt*A),
# h=a*h+dt*B*x, fuses the C readout (simdgroup reduce), D-skip, SiLU gate.
# Takes dt_pre/x/B/C/z ([B,L,D] or [B,L,N]) + A [D,N] + Dskip [D] instead of
# materializing a,b in [B,L,D,N] tensors: ~60x less traffic in the scan stage.
_BLOCK_SRC = r'''
    uint lane = thread_position_in_grid.x;      // in [0, B*D*N)
    if (lane >= uint(BDN)) return;
    uint n = lane % N;
    uint off = lane % DN;                       // d*N + n
    uint d = off / N;
    uint batch = lane / DN;
    uint bx = batch * (L * D) + d;              // index base for [B,L,D] tensors
    uint bn = batch * (L * N) + n;              // index base for [B,L,N] tensors
    float h = 0.0f;
    float A = float(Amat[off]);
    float Dsk = float(Dskip[d]);
    for (int l = 0; l < L; ++l) {
        uint ix = bx + l * D;
        uint in = bn + l * N;
        float dt = float(dt_pre[ix]);
        dt = dt > 20.0f ? dt : log(1.0f + exp(dt));
        float a = fast::exp(dt * A);
        h = a * h + dt * float(Bm[in]) * float(x[ix]);
        float part = h * float(C[in]);
        for (uint dlt = uint(N / 2); dlt > 0; dlt >>= 1) {
            part += simd_shuffle_down(part, dlt);
        }
        if (n == 0) {
            float y = part + float(x[ix]) * Dsk;
            float zz = float(z[ix]);
            y *= zz / (1.0f + fast::exp(-zz));
            out[batch * (L * D) + l * D + d] = y;
        }
    }
'''
_SCAN_KERNEL = None
_BLOCK_KERNEL = None


def _get_block_kernel():
    global _BLOCK_KERNEL
    if _BLOCK_KERNEL is None:
        mk = getattr(getattr(mx, "fast", None), "metal_kernel", None)
        if mk is None:
            return None
        _BLOCK_KERNEL = mk(name="reusemac_block",
                           input_names=["dt_pre", "x", "Bm", "C", "Amat", "Dskip", "z"],
                           output_names=["out"], source=_BLOCK_SRC)
    return _BLOCK_KERNEL


def _get_scan_kernel():
    global _SCAN_KERNEL
    if _SCAN_KERNEL is None:
        mk = getattr(getattr(mx, "fast", None), "metal_kernel", None)
        if mk is None:
            return None
        _SCAN_KERNEL = mk(name="reusemac_scan_y", input_names=["a", "b", "C"],
                          output_names=["out"], source=_SCAN_SRC)
    return _SCAN_KERNEL


def _scan_kernel_supported(N: int) -> bool:
    # the readout reduction uses simd_shuffle_down over one simdgroup lane group
    return N >= 2 and N <= 32 and (N & (N - 1)) == 0


def _silu(x):
    return x * mx.sigmoid(x)


def _softplus(x):
    return mx.maximum(x, 0.0) + mx.log1p(mx.exp(-mx.abs(x)))


def _instance_norm(x, w, b, eps=1e-5):
    """x NHWC; per-(sample,channel) norm over H,W (channel = last axis)."""
    mu = mx.mean(x, axis=(1, 2), keepdims=True)
    var = mx.mean((x - mu) ** 2, axis=(1, 2), keepdims=True)
    return (x - mu) / mx.sqrt(var + eps) * w + b


def _prelu(x, w):
    return mx.where(x >= 0, x, w * x)


class DenseBlock:
    def __init__(self, P, prefix, hid=64, depth=4):
        self.P, self.prefix, self.depth, self.hid = P, prefix, depth, hid

    def __call__(self, x):
        skip = x
        y = x
        for i in range(self.depth):
            p = f"{self.prefix}.dense_block.dense_block.{i}"
            dil = 2 ** i
            y = mx.conv2d(skip, self.P[f"{p}.0.weight"], dilation=(dil, 1),
                          padding=(dil, 1))  # kernel (3,3): pad = (dil*1, 1) -> get_padding_2d
            y = y + self.P[f"{p}.0.bias"]
            y = _instance_norm(y, self.P[f"{p}.1.weight"], self.P[f"{p}.1.bias"])
            y = _prelu(y, self.P[f"{p}.2.weight"])
            skip = mx.concatenate([y, skip], axis=-1)
        return y  # upstream returns last conv output (64ch), not the grown skip


class SPConvTranspose2d:
    """Sub-pixel conv transpose: pad width by 1, conv, rearrange channels->width."""

    def __init__(self, P, prefix, r):
        self.P, self.prefix, self.r = P, prefix, r

    def __call__(self, x):
        # torch ConstantPad2d((1,1,0,0)) on NCHW pads W (axis -1) by 1 each side.
        x = mx.pad(x, [(0, 0), (0, 0), (1, 1), (0, 0)])
        y = mx.conv2d(x, self.P[f"{self.prefix}.conv.weight"]) + self.P[f"{self.prefix}.conv.bias"]
        B, H, W, C = y.shape
        oc = C // self.r
        y = y.reshape(B, H, W, self.r, oc).reshape(B, H, W * self.r, oc)
        return y


class Decoder:
    def __init__(self, P, prefix, phase=False):
        self.P, self.prefix, self.phase = P, prefix, phase
        self.dense = DenseBlock(P, prefix)
        self.up1 = SPConvTranspose2d(P, f"{prefix}.up_conv1.0", 2)
        self.up2 = SPConvTranspose2d(P, f"{prefix}.up_conv2.0", 4)

    def _norm_act(self, y, p):
        y = _instance_norm(y, self.P[f"{p}.1.weight"], self.P[f"{p}.1.bias"])
        return _prelu(y, self.P[f"{p}.2.weight"])

    def __call__(self, x):
        x = self.dense(x)
        x = self._norm_act(self.up1(x), f"{self.prefix}.up_conv1")
        # up_conv2 operates on transposed (F,T)
        y = mx.transpose(x, (0, 2, 1, 3))
        y = self.up2(y)
        y = mx.transpose(y, (0, 2, 1, 3))
        x = self._norm_act(y, f"{self.prefix}.up_conv2")
        if self.phase:
            yr = mx.conv2d(x, self.P[f"{self.prefix}.phase_conv_r.weight"]) + self.P[f"{self.prefix}.phase_conv_r.bias"]
            yi = mx.conv2d(x, self.P[f"{self.prefix}.phase_conv_i.weight"]) + self.P[f"{self.prefix}.phase_conv_i.bias"]
            return mx.arctan2(yi, yr)
        return mx.conv2d(x, self.P[f"{self.prefix}.final_conv.weight"]) + self.P[f"{self.prefix}.final_conv.bias"]


class Encoder:
    def __init__(self, P):
        self.P = P
        self.dense = DenseBlock(P, "dense_encoder")

    def __call__(self, x):
        P = self.P
        y = mx.conv2d(x, P["dense_encoder.dense_conv_1.0.weight"]) + P["dense_encoder.dense_conv_1.0.bias"]
        y = _instance_norm(y, P["dense_encoder.dense_conv_1.1.weight"], P["dense_encoder.dense_conv_1.1.bias"])
        y = _prelu(y, P["dense_encoder.dense_conv_1.2.weight"])
        y = self.dense(y)
        y = mx.conv2d(y, P["dense_encoder.dense_conv_2.0.weight"],
                      stride=(4, 2)) + P["dense_encoder.dense_conv_2.0.bias"]
        y = _instance_norm(y, P["dense_encoder.dense_conv_2.1.weight"], P["dense_encoder.dense_conv_2.1.bias"])
        y = _prelu(y, P["dense_encoder.dense_conv_2.2.weight"])
        return y


class PureMamba:
    def __init__(self, P, prefix, d_model=64, d_state=16, dt_rank=4, scan_dtype=mx.float32):
        self.P, self.prefix = P, prefix
        self.d_model, self.d_state, self.dt_rank = d_model, d_state, dt_rank
        self.d_inner = 4 * d_model
        self.scan_dtype = scan_dtype
        self._compiled_scan = None
        self._compiled_prep = None
        self._compiled_finish = None
        self._compiled_prep_lite = None

    def prep(self, u):
        """u [B,L,64] -> dict(a,b [B,L,D,N], C [B,L,N], x_t [B,L,D], z [B,L,D])"""
        P, p = self.P, self.prefix
        D = self.d_inner
        xz = u @ P[f"{p}.in_proj.weight"]  # [B,L,2D] (weight pre-transposed)
        x = xz[..., :D]
        z = xz[..., D:]
        # MLX conv1d is channels-last [B,L,D]; causal via left pad of 3.
        x = mx.pad(x, [(0, 0), (3, 0), (0, 0)])
        x = mx.conv1d(x, P[f"{p}.conv1d.weight"], groups=D) + P[f"{p}.conv1d.bias"]
        x = _silu(x)
        xt = x  # [B,L,D]
        proj = xt @ P[f"{p}.x_proj.weight"]  # [B,L,dt_rank+2N]
        dt = _softplus(proj[..., :self.dt_rank] @ P[f"{p}.dt_proj.weight"] + P[f"{p}.dt_proj.bias"])
        Bm = proj[..., self.dt_rank:self.dt_rank + self.d_state]
        Cm = proj[..., self.dt_rank + self.d_state:]
        sd = self.scan_dtype
        A = P[f"{p}.A_log"].astype(sd)  # already -exp(A_log)
        dt_s = dt.astype(sd)
        loga = dt_s[..., None] * A  # [B,L,D,N]
        a = mx.exp(loga)
        b = (dt_s[..., None] * Bm.astype(sd)[:, :, None, :]) * xt.astype(sd)[..., None]
        return {"a": a, "b": b, "C": Cm, "x_t": xt, "z": z}

    def _prep_tuple(self, u):
        p = self.prep(u)
        return p["a"], p["b"], p["C"], p["x_t"], p["z"]

    def prep_c(self, u):
        """mx.compile'd prep (projections + a/b build): fuses the elementwise chain."""
        if self._compiled_prep is None:
            self._compiled_prep = mx.compile(self._prep_tuple)
        a, b, C, x_t, z = self._compiled_prep(u)
        return {"a": a, "b": b, "C": C, "x_t": x_t, "z": z}

    def _scan_impl(self, a, b, C):
        Bsz, L, D, N = a.shape
        h = mx.zeros((Bsz, D, N), dtype=a.dtype)
        ys = []
        for t in range(L):
            h = a[:, t] * h + b[:, t]
            ys.append(mx.sum(h.astype(mx.float32) * C[:, t, None, :], axis=-1))
        return mx.stack(ys, axis=1)  # [B, L, D]

    def scan_y(self, a, b, C):
        """Selective scan + C-weighted readout. a,b [B,L,D,N] -> y [B,L,D].

        Prefers the fused Metal kernel (h stays in a register across L steps);
        falls back to the mx.compile'd Python loop when Metal is unavailable.
        """
        k = _get_scan_kernel()
        Bsz, L, D, N = a.shape
        if k is not None and _scan_kernel_supported(N) and Bsz * D * N >= 32:
            return k(
                inputs=[a, b, C],
                template=[("T", a.dtype), ("L", L), ("DN", D * N), ("N", N),
                          ("BDN", Bsz * D * N), ("D", D)],
                grid=(Bsz * D * N, 1, 1),
                threadgroup=(min(256, Bsz * D * N), 1, 1),
                output_shapes=[(Bsz, L, D)],
                output_dtypes=[mx.float32],
            )[0]
        if self._compiled_scan is None:
            self._compiled_scan = mx.compile(self._scan_impl)
        return self._compiled_scan(a, b, C)

    def _finish_impl(self, y, x_t, z):
        y = y + self.P[f"{self.prefix}.D"].astype(mx.float32) * x_t
        y = y * _silu(z)
        return y @ self.P[f"{self.prefix}.out_proj.weight"]

    def finish(self, p, y):
        if self._compiled_finish is None:
            self._compiled_finish = mx.compile(self._finish_impl)
        return self._compiled_finish(y, p["x_t"], p["z"])

    def prep_lite(self, u):
        """Everything before a/b construction: x, dt_pre (pre-softplus), Bm, C, z."""
        P, p = self.P, self.prefix
        D = self.d_inner
        xz = u @ P[f"{p}.in_proj.weight"]
        x, z = xz[..., :D], xz[..., D:]
        x = mx.pad(x, [(0, 0), (3, 0), (0, 0)])
        x = mx.conv1d(x, P[f"{p}.conv1d.weight"], groups=D) + P[f"{p}.conv1d.bias"]
        x = _silu(x)
        proj = x @ P[f"{p}.x_proj.weight"]
        dt_pre = proj[..., :self.dt_rank] @ P[f"{p}.dt_proj.weight"] + P[f"{p}.dt_proj.bias"]
        Bm = proj[..., self.dt_rank:self.dt_rank + self.d_state]
        C = proj[..., self.dt_rank + self.d_state:]
        return x, dt_pre, Bm, C, z

    def _prep_lite_tuple(self, u):
        return self.prep_lite(u)

    def call_block(self, u):
        """Whole Mamba core in the fused Metal kernel when available."""
        k = _get_block_kernel()
        if k is not None and _scan_kernel_supported(self.d_state):
            if self._compiled_prep_lite is None:
                self._compiled_prep_lite = mx.compile(self._prep_lite_tuple)
            x, dt_pre, Bm, C, z = self._compiled_prep_lite(u)
            D = self.d_inner
            y = k(
                inputs=[dt_pre, x, Bm, C, self.P[f"{self.prefix}.A_log"],
                        self.P[f"{self.prefix}.D"], z],
                template=[("T", x.dtype), ("L", x.shape[1]), ("D", D),
                          ("N", self.d_state), ("DN", D * self.d_state),
                          ("BDN", x.shape[0] * D * self.d_state)],
                grid=(x.shape[0] * D * self.d_state, 1, 1),
                threadgroup=(min(256, x.shape[0] * D * self.d_state), 1, 1),
                output_shapes=[(x.shape[0], x.shape[1], D)],
                output_dtypes=[mx.float32],
            )[0]
            return y @ self.P[f"{self.prefix}.out_proj.weight"]
        p = self.prep(u)
        return self.finish(p, self.scan_y(p["a"], p["b"], p["C"]))

    def __call__(self, u):
        return self.call_block(u)


class MambaBlock:
    def __init__(self, P, prefix, scan_dtype=mx.float32):
        self.P, self.prefix = P, prefix
        self.fwd = PureMamba(P, f"{prefix}.forward_blocks", scan_dtype=scan_dtype)
        self.bwd = PureMamba(P, f"{prefix}.backward_blocks", scan_dtype=scan_dtype)

    def __call__(self, x):
        # Slice over the batch so scan tensors stay bounded (~256 MB) at any
        # sr/window — required for 48 kHz processing within 8 GB. Evaluating
        # each slice frees its graph intermediates before the next.
        Bsz, L = x.shape[0], x.shape[1]
        itemsize = 2 if self.fwd.scan_dtype == mx.float16 else 4
        per_seq = max(1, 2 * L * self.fwd.d_inner * self.fwd.d_state * itemsize)
        import os
        budget_mb = int(os.environ.get("REUSEMAC_SCAN_BUDGET_MB", "256"))
        bs = max(8, min(Bsz, (budget_mb * 1024 * 1024) // per_seq))
        if bs >= Bsz:
            slices = [x]
        else:
            slices = [x[i:i + bs] for i in range(0, Bsz, bs)]
        outs = []
        for xs in slices:
            # Two launches beat one launch + a full concat copy of a/b/C.
            out_fw = self.fwd.call_block(xs) + xs
            xb = mx.flip(xs, axis=1)
            out_bw = mx.flip(self.bwd.call_block(xb) + xb, axis=1)
            out = mx.concatenate([out_fw, out_bw], axis=-1) @ self.P[f"{self.prefix}.output_proj.weight"] + self.P[f"{self.prefix}.output_proj.bias"]
            mu = mx.mean(out, axis=-1, keepdims=True)
            var = mx.mean((out - mu) ** 2, axis=-1, keepdims=True)
            out = (out - mu) / mx.sqrt(var + 1e-5)
            out = out * self.P[f"{self.prefix}.norm.weight"] + self.P[f"{self.prefix}.norm.bias"]
            if len(slices) > 1:
                mx.eval(out)  # free intermediates between memory-bounded slices
            outs.append(out)
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)


class TFMambaBlock:
    def __init__(self, P, prefix, scan_dtype=mx.float32):
        self.time_mamba = MambaBlock(P, f"{prefix}.time_mamba", scan_dtype)
        self.freq_mamba = MambaBlock(P, f"{prefix}.freq_mamba", scan_dtype)

    def __call__(self, x):
        """x [B,T,F,C]"""
        B, T, F, C = x.shape
        xt = mx.transpose(x, (0, 2, 1, 3)).reshape(B * F, T, C)
        xt = self.time_mamba(xt) + xt
        xf = mx.transpose(xt.reshape(B, F, T, C), (0, 2, 1, 3)).reshape(B * T, F, C)
        xf = self.freq_mamba(xf) + xf
        return xf.reshape(B, T, F, C)


class SEMambaMLX:
    def __init__(self, P, num_blocks=30, scan_dtype=mx.float32):
        self.P = P
        self.encoder = Encoder(P)
        self.blocks = [TFMambaBlock(P, f"TSMamba.{i}", scan_dtype) for i in range(num_blocks)]
        self.mag_dec = Decoder(P, "mask_decoder", phase=False)
        self.phase_dec = Decoder(P, "phase_decoder", phase=True)

    def __call__(self, mag, pha):
        """mag, pha: numpy [F,T] float32 -> (mag_out [F,T], pha_out [F,T]) numpy."""
        x = mx.stack([mx.array(mag.T), mx.array(pha.T)], axis=-1)[None]  # [1,T,F,2]
        B, T, F, C = x.shape
        x = mx.pad(x, [(0, 0), (0, 0), (0, 2), (0, 0)])  # +2 on F
        x = mx.pad(x, [(0, 0), (0, 2), (0, 0), (0, 0)])  # +2 on T
        x = self.encoder(x)
        for blk in self.blocks:
            x = blk(x)
        mag_o = self.mag_dec(x)[0, :T, :F, 0]     # [T,F]
        pha_o = self.phase_dec(x)[0, :T, :F, 0]
        mx.eval(mag_o, pha_o)
        return np.array(mag_o.T), np.array(pha_o.T)
