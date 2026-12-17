"""Analyze outputs/: SI-SDR vs the single-pass fp32/fp32 reference + timings.

Usage: python analyze.py [--md]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pareto_lib as L

REF = "sp12_w32_s32"

GROUPS = [
    ("Single-pass references", ["sp12_w32_s32", "sp12_w32_s16"]),
    ("Hop sweep (fp32 weights, fp32 scan)", ["ola_w12_h12_w32_s32", "ola_w12_h9_w32_s32", "ola_w12_h6_w32_s32"]),
    ("Hop sweep (fp32 weights, fp16 scan)", ["ola_w12_h12_w32_s16", "ola_w12_h9_w32_s16", "ola_w12_h6_w32_s16"]),
    ("Dtype 2x2 at w12/h6", ["ola_w12_h6_w32_s32", "ola_w12_h6_w32_s16", "ola_w12_h6_w16_s32", "ola_w12_h6_w16_s16"]),
    ("Big window reference", ["ola_w24_h12_w32_s32"]),
    ("Edge handling at w12", ["ola_w12_h12_clamp1e-3_w32_s32", "ola_w12_h12_xf50ms_w32_s32", "ola_w12_h6_clamp1e-3_w32_s32"]),
]


def load(name):
    npy = os.path.join(L.OUTDIR, name + ".npy")
    js = os.path.join(L.OUTDIR, name + ".json")
    if not (os.path.exists(npy) and os.path.exists(js)):
        return None
    with open(js) as f:
        rec = json.load(f)
    rec["y"] = np.load(npy)
    return rec


def audio_fed(spec, n=L.N, sr=L.SR):
    if spec.get("single"):
        return n / sr
    W = int(round(spec["window"] * sr))
    hop = max(1, int(round(spec["hop"] * sr)))
    s = -(W // 2)
    tot = 0
    while s < n:
        a, b = max(s, 0), min(s + W, n)
        if b > a:
            tot += b - a
        s += hop
    return tot / sr


def notes(spec, st):
    out = []
    if spec.get("weight") == "hann_clamp":
        out.append("hann floor 1e-3")
    if spec.get("xfade"):
        out.append(f"xfade {spec['xfade']*1000:.0f} ms")
    if st.get("wsum_min") is not None and st["wsum_min"] < 1e-2:
        out.append(f"wsum_min {st['wsum_min']:.1e}")
    if st.get("skipped"):
        out.append(f"{st['skipped']} silent windows skipped")
    if spec.get("single"):
        out.append("single pass")
    return ", ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()

    ref = load(REF)
    if ref is None:
        sys.exit(f"missing reference {REF}")
    x = L.load_slice()

    rows = {}
    for p in glob.glob(os.path.join(L.OUTDIR, "*.npy")):
        name = os.path.basename(p)[:-4]
        rec = load(name)
        if rec is None:
            continue
        rec["si_sdr_vs_ref"] = L.si_sdr(rec["y"], ref["y"])
        rec["si_sdr_vs_input"] = L.si_sdr(rec["y"], x)
        rows[name] = rec

    seen = set()
    lines = []
    for title, names in GROUPS:
        avail = [n for n in names if n in rows]
        if not avail:
            continue
        lines.append(f"\n**{title}**\n")
        lines.append("| variant | SI-SDR vs ref (dB) | median s | calls | audio fed (s) | notes |")
        lines.append("|---|---|---|---|---|---|")
        for n in avail:
            seen.add(n)
            r = rows[n]
            st = r["stats"]
            lines.append(f"| {n} | {r['si_sdr_vs_ref']:.2f} | {r['median_s']:.1f} | "
                         f"{st.get('n_calls')} | {audio_fed(r['spec']):.0f} | {notes(r['spec'], st)} |")
    rest = sorted(n for n in rows if n not in seen)
    if rest:
        lines.append("\n**Other**\n")
        lines.append("| variant | SI-SDR vs ref (dB) | median s | calls | audio fed (s) | notes |")
        lines.append("|---|---|---|---|---|---|")
        for n in rest:
            r = rows[n]
            st = r["stats"]
            lines.append(f"| {n} | {r['si_sdr_vs_ref']:.2f} | {r['median_s']:.1f} | "
                         f"{st.get('n_calls')} | {audio_fed(r['spec']):.0f} | {notes(r['spec'], st)} |")

    print("".join(lines))
    print(f"\nContext: unenhanced input vs reference = {L.si_sdr(x, ref['y']):.2f} dB")
    print("\nPer-variant detail (vs_ref / vs_input / times):")
    for n in sorted(rows):
        r = rows[n]
        print(f"  {n}: {r['si_sdr_vs_ref']:.2f} dB / {r['si_sdr_vs_input']:.2f} dB / "
              f"median {r['median_s']:.1f}s {['%.1f' % t for t in r['times']]}")


if __name__ == "__main__":
    main()
