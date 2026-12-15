import json, sys
import numpy as np, torch, soundfile as sf
sys.path.insert(0, "/Users/Timothy/reusemac")
from reusemac.pytorch_model import SEMamba, loop_scan, cumsum_scan
from reusemac.stft import mag_phase_stft
from scipy.signal import resample_poly
from safetensors.torch import load_file
import torch.nn.functional as F

cfg = json.load(open("weights/config.json"))
sd = load_file("weights/model.safetensors")
y, sr = sf.read("testdata/mic_test2.wav", dtype="float32")
clean16 = resample_poly(y, 16000, sr).astype(np.float32)[:16000 * 2]
m = SEMamba(cfg, scan_mode="loop").eval(); m.load_state_dict(sd); m = m.to("mps")
t = torch.tensor(clean16[None, :], device="mps")
mag, pha = mag_phase_stft(t, 16000)
with torch.no_grad():
    x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
    B, C, T, Fd = x.shape
    x = torch.cat([x, torch.zeros(B, C, T, 2, device="mps")], dim=-1)
    x = torch.cat([x, torch.zeros(B, C, 2, Fd + 2, device="mps")], dim=-2)
    x = m.dense_encoder(x)
    blk = m.TSMamba[0]
    b, c, tt, ff = x.size()
    xt = x.permute(0, 3, 2, 1).contiguous().view(b * ff, tt, c)

def get_ab(mm, u):
    xz = mm.in_proj(u)
    xx, z = xz[..., :256], xz[..., 256:]
    xx = F.silu(mm.conv1d(xx.transpose(1, 2))[..., :u.shape[1]])
    proj = mm.x_proj(xx.transpose(1, 2))
    dt = F.softplus(mm.dt_proj(proj[..., :4])).float()
    Bm = proj[..., 4:20].float(); Cm = proj[..., 20:].float()
    A = -torch.exp(mm.A_log.float())
    loga = (dt.unsqueeze(-1) * A).permute(0, 2, 3, 1)
    b_ = ((dt.unsqueeze(-1) * Bm.unsqueeze(2)) * xx.float().transpose(1, 2).unsqueeze(-1)).permute(0, 2, 3, 1)
    return loga, b_

for name, mm, u in [("blk0.time_fwd", blk.time_mamba.forward_blocks, xt)]:
    loga, b_ = get_ab(mm, u)
    h_loop = loop_scan(torch.exp(loga), b_)
    for ch in [4, 8, 16]:
        h_cum = cumsum_scan(loga, b_, chunk=ch)
        err = (h_cum - h_loop).abs()
        print(f"{name} chunk={ch}: maxerr={err.max():.4g} rel={err.max()/h_loop.abs().max():.2g} "
              f"finite={torch.isfinite(h_cum).all().item()} hmax={h_cum.abs().max():.4g}")
    # where does chunk decay get extreme?
    decay8 = -loga.reshape(loga.shape[0], loga.shape[1], loga.shape[2], -1, 8).sum(-1)
    print(f"{name}: chunk8 decay max={decay8.max():.1f} p9999={decay8.quantile(0.9999):.1f} frac>60={(decay8>60).float().mean():.5f} frac>30={(decay8>30).float().mean():.5f}")
    print(f"{name}: loga min={loga.min():.1f} b absmax={b_.abs().max():.3g} h_loop absmax={h_loop.abs().max():.3g}")
