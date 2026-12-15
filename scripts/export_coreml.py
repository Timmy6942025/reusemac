"""Export the torch model to a fixed-shape Core ML package.

The selective scan uses the associative (doubling) formulation here: it traces
to O(log T) combine stages instead of a T-step sequential graph, which CoreML
can compile. One package per (sample_rate, window_seconds); the runtime pads
shorter chunks with zeros and trims the outputs.

Usage: python scripts/export_coreml.py --sr 16000 --seconds 6
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn


class Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, mag, pha):
        amp, ph, _ = self.model(mag, pha)
        return amp, ph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--weights", default="weights")
    args = ap.parse_args()

    from reusemac.pytorch_model import SEMamba
    from reusemac.stft import scaled_stft_cfg
    from safetensors.torch import load_file

    cfg = json.load(open(f"{args.weights}/config.json"))
    model = SEMamba(cfg, scan_mode="assoc")
    model.load_state_dict(load_file(f"{args.weights}/model.safetensors"), strict=True)
    model.eval()
    wrapper = Wrapper(model).eval()

    n_fft, hop, win = scaled_stft_cfg(args.sr)
    F = n_fft // 2 + 1
    T = int(round(args.seconds * args.sr / hop))
    print(f"sr={args.sr} F={F} T={T}")
    mag = torch.randn(1, F, T)
    pha = torch.randn(1, F, T)

    import coremltools as ct
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (mag, pha))
    out = args.out or f"models/reuse_{args.sr}hz_{args.seconds:g}s.mlpackage"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="mag", shape=(1, F, T)),
                ct.TensorType(name="pha", shape=(1, F, T))],
        outputs=[ct.TensorType(name="amp"), ct.TensorType(name="pha")],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_units=ct.ComputeUnit.ALL,
    )
    mlmodel.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
