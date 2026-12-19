#!/usr/bin/env python
"""Fine-grained follow-up on the 48 kHz RE-USE output (analysis only).

- 1 kHz band levels, absolute (dBFS) and relative to total.
- Approximate loudness share at assumed listening levels 55/65/75 dB SPL.
- HF behaviour vs low-band level (deciles): is >16 kHz speech-locked or a
  stationary noise floor?
"""
import numpy as np
import soundfile as sf
from scipy.signal import stft

PATH = "/Users/Timothy/reusemac/John_modal_48k.wav"
NPER = 2048


def stft_power(x, sr):
    f, _, Z = stft(x, fs=sr, nperseg=NPER, noverlap=int(NPER * 0.75),
                  window="hann", boundary=None, padded=False)
    return f, np.abs(Z) ** 2


def calib(sr):
    n = np.arange(sr)
    f, P = stft_power(np.sin(2 * np.pi * 1000 * n / sr), sr)
    m = (f >= 900) & (f <= 1100)
    return P[m].sum() / P.shape[1]


THR_F = np.array([20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250,
                  315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500,
                  3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000])
THR_D = np.array([78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1,
                  17.9, 14.4, 11.4, 8.6, 6.2, 4.4, 3.0, 2.2, 2.4, 3.5,
                  1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 5.0, 12.5, 13.2,
                  18.2, 40.5, 72.5])


def main():
    x, sr = sf.read(PATH, dtype="float64")
    f, P = stft_power(x, sr)
    P /= calib(sr)
    e = 10 * np.log10(P.sum(axis=0) + 1e-20)
    thr = max(np.percentile(e, 10) + 12.0, -60.0)
    act = e > thr
    Pa = P[:, act]
    tot = Pa.sum()

    print("### 1 kHz band levels, 48 kHz output (active frames)\n")
    print("| band (kHz) | abs (dBFS) | rel. total (dB) |")
    print("|---|---|---|")
    for lo in range(0, 24):
        m = (f >= lo * 1000) & (f < (lo + 1) * 1000)
        if not m.any():
            continue
        p = Pa[m].sum()
        print(f"| {lo}-{lo+1} | {10*np.log10(p/Pa.shape[1]):+7.1f} | "
              f"{10*np.log10(p/tot):+7.1f} |")

    fc = np.array([25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315,
                   400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150,
                   4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000])
    p3 = np.array([Pa[(f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))].sum()
                   for c in fc])
    keep = p3 > 0
    fc, p3 = fc[keep], p3[keep]
    T = np.interp(fc, THR_F, THR_D)

    print("\n### Approximate loudness share above a cutoff\n")
    print("| assumed speech level | >8 kHz | >12 kHz | >16 kHz | >20 kHz |")
    print("|---|---|---|---|---|")
    for ref in (55.0, 65.0, 75.0):
        L = ref + 10 * np.log10(p3 / p3.sum())
        ex = np.maximum(np.power(10.0, (L - T) / 10.0) ** 0.23 - 1.0, 0.0)
        w = ex / ex.sum()
        row = " | ".join(f"{w[fc >= c * 1000].sum()*100:.2f}%" for c in (8, 12, 16, 20))
        print(f"| {ref:.0f} dB SPL | {row} |")

    print("\n### HF band power by low-band (0-4 kHz) energy decile\n")
    low = Pa[f < 4000].sum(axis=0)
    order = np.argsort(low)
    dec = np.array_split(order, 10)
    print("| decile | low band (dBFS) | 8-12k (dBFS) | 12-16k | 16-20k | 20-24k |")
    print("|---|---|---|---|---|---|")
    for i, idx in enumerate(dec):
        vals = []
        for lo, hi in [(8000, 12000), (12000, 16000), (16000, 20000), (20000, 24000)]:
            m = (f >= lo) & (f < hi)
            vals.append(10 * np.log10(Pa[m][:, idx].sum(axis=0).mean() + 1e-20))
        lowdb = 10 * np.log10(low[idx].mean() + 1e-20)
        print(f"| {i+1} | {lowdb:+7.1f} | " + " | ".join(f"{v:+7.1f}" for v in vals) + " |")

    # noise-floor check: absolute RMS of the 20-24 kHz band vs digital silence
    m = (f >= 20000) & (f < 24000)
    p = Pa[m].sum() / Pa.shape[1]
    print(f"\n20-24 kHz absolute band power: {10*np.log10(p):.1f} dBFS "
          f"(16-bit LSB is -96 dBFS, so this is "
          f"{'above' if 10*np.log10(p) > -96 else 'below'} the 16-bit floor)")


if __name__ == "__main__":
    main()
