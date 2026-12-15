import json, time, sys
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/Users/Timothy/reusemac")
from reusemac.pytorch_model import SEMamba
from reusemac.stft import mag_phase_stft
from scipy.signal import resample_poly
from safetensors.torch import load_file
import torch.nn.functional as F

cfg = json.load(open("weights/config.json"))
sd = load_file("weights/model.safetensors")
y, sr = sf.read("testdata/mic_test2.wav", dtype="float32")
clean16 = resample_poly(y, 16000, sr).astype(np.float32)[:16000 * 2]

m = SEMamba(cfg, scan_mode="loop").eval(); m.load_state_dict(sd); m = m.to("mps")

# --- dt stats from first block, real activations
t = torch.tensor(clean16[None, :], device="mps")
mag, pha = mag_phase_stft(t, 16000)
with torch.no_grad():
    x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
    B, C, T, Fd = x.shape
    x = torch.cat([x, torch.zeros(B, C, T, 2, device="mps")], dim=-1)
    x = torch.cat([x, torch.zeros(B, C, 2, Fd + 2, device="mps")], dim=-2)
    x = m.dense_encoder(x)
    print("encoder out:", x.shape)
    blk = m.TSMamba[0]
    b, c, tt, ff = x.size()
    xt = x.permute(0, 3, 2, 1).contiguous().view(b * ff, tt, c)
    for name, mm in [("time_fwd", blk.time_mamba.forward_blocks), ("freq_fwd", blk.freq_mamba.forward_blocks)]:
        inp = xt if "time" in name else x.view(b, c, tt, ff).permute(0, 2, 3, 1).reshape(b * tt, ff, c)
        xz = mm.in_proj(inp)
        xx = xz[..., :256].transpose(1, 2)
        xx = F.silu(mm.conv1d(xx)[..., :inp.shape[1]])
        proj = mm.x_proj(xx.transpose(1, 2))
        dt = F.softplus(mm.dt_proj(proj[..., :4]))
        A = -torch.exp(mm.A_log.float())
        loga = dt.float().unsqueeze(-1) * A
        print(f"{name}: dt max={dt.max():.3f} p99={dt.quantile(0.99):.3f} | loga min={loga.min():.2f} "
              f"frac loga<-5: {(loga < -5).float().mean():.4f} frac<-20: {(loga < -20).float().mean():.5f}")
        torch.mps.synchronize()

# --- component timing (loop scan), 2s @16k
def timeit(fn, n=2):
    fn(); torch.mps.synchronize()
    t0 = time.time()
    for _ in range(n): fn()
    torch.mps.synchronize()
    return (time.time() - t0) / n

with torch.no_grad():
    enc_in = torch.cat([torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2),
                        torch.zeros(B, C, T, 2, device="mps")], dim=-1)
    enc_in = torch.cat([enc_in, torch.zeros(B, C, 2, Fd + 2, device="mps")], dim=-2)
    print(f"encoder: {timeit(lambda: m.dense_encoder(enc_in)):.2f}s")
    xe = m.dense_encoder(enc_in)
    print(f"one TFMamba block: {timeit(lambda: m.TSMamba[0](xe)):.3f}s")
    print(f"30 blocks est: {30*timeit(lambda: m.TSMamba[0](xe)):.2f}s")
    print(f"mag decoder: {timeit(lambda: m.mask_decoder(xe)):.2f}s")
    print(f"phase decoder: {timeit(lambda: m.phase_decoder(xe)):.2f}s")
    tt2 = timeit(lambda: m.TSMamba[0].time_mamba(xt.contiguous()))
    print(f"  time_mamba (fwd+bwd): {tt2:.3f}s")
    xf = xe.permute(0, 2, 3, 1).reshape(1 * xe.shape[2], xe.shape[3], 64).contiguous()
    print(f"  freq_mamba (fwd+bwd): {timeit(lambda: m.TSMamba[0].freq_mamba(xf)):.3f}s")
    # projections only for one PureMamba time-size input
    mm = blk.time_mamba.forward_blocks
    u = xt
    def proj_only():
        xz = mm.in_proj(u); xx = xz[..., :256].transpose(1, 2)
        xx = F.silu(mm.conv1d(xx)[..., :u.shape[1]])
        p = mm.x_proj(xx.transpose(1, 2)); dt = F.softplus(mm.dt_proj(p[..., :4]))
        return dt
    print(f"  one PureMamba projections (time size): {timeit(proj_only):.3f}s")
    def scan_only():
        from reusemac.pytorch_model import loop_scan
        a = torch.rand(u.shape[0], 256, 16, u.shape[1], device="mps")
        bb = torch.randn_like(a)
        return loop_scan(a, bb)
    print(f"  loop_scan alone (time size): {timeit(scan_only):.3f}s")
