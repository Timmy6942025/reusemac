#!/usr/bin/env python
"""Spectral energy distribution of RE-USE enhanced outputs (analysis only).

Question: for band-limited speech, how much of the BWE benefit lives above
16 kHz vs between 8-16 kHz?

Method:
  * STFT (2048-point Hann, 75% overlap), power spectrum per frame,
    calibrated to dBFS with a synthetic sine.
  * Speech-active gating: frame energy > noise floor + 12 dB.
  * Band energy fractions, absolute band levels (dBFS), spectral flatness,
    envelope correlation with the 0-4 kHz band.
  * Approximate specific-loudness model (ISO-226 hearing threshold,
    Zwicker's 0.23 power law) calibrated so active speech = 65 dB SPL.

All outputs are stored at 48 kHz by the pipeline (16k/24k runs are upsampled
on write), so the spectrum above each run's Nyquist reveals its true
processing bandwidth.
"""
import json
import os
import numpy as np
import soundfile as sf
from scipy.signal import stft

ROOT = "/Users/Timothy/reusemac"
OUT = os.path.join(ROOT, "experiments", "bwe_analysis")

FILES = {
    "src_mp3": f"{ROOT}/3. 1 John 1_4 to 1_5 - Zac Poonen - Verse By Verse Study.mp3",
    "48k_modal": f"{ROOT}/John_modal_48k.wav",
    "48k_modal_h100": f"{ROOT}/John_modal_48k_h100.wav",
    "48k_final_stereo": f"{ROOT}/John_final_48k.wav",
    "16k_run_upsampled": f"{ROOT}/John_enhanced_16k_v3.wav",
    "24k_run_upsampled": f"{ROOT}/John_enhanced_24k.wav",
    "mic_test2_input": f"{ROOT}/testdata/mic_test2.wav",
}

EDGES_KHZ = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
CUTS = [4, 8, 12, 16, 20]

NPER = 2048


def load_mono(path):
    x, sr = sf.read(path, always_2d=True, dtype="float64")
    x = x.mean(axis=1)
    return x, sr


def stft_power(x, sr):
    f, t, Z = stft(x, fs=sr, nperseg=NPER, noverlap=int(NPER * 0.75),
                  window="hann", boundary=None, padded=False)
    return f, np.abs(Z) ** 2


def calibration(sr):
    """Power-sum for a full-scale (amplitude 1.0) sine, same STFT settings."""
    n = np.arange(sr)
    sine = np.sin(2 * np.pi * 1000 * n / sr)
    f, P = stft_power(sine, sr)
    m = (f >= 900) & (f <= 1100)
    # mean over frames of band power for a full-scale sine -> 0 dBFS reference
    return P[m].sum() / P.shape[1]


def analyze(name, path, results):
    x, sr = load_mono(path)
    f, P = stft_power(x, sr)
    cal = calibration(sr)
    P = P / cal  # now band sums are dBFS (full-scale sine = 0 dB)

    e_db = 10 * np.log10(P.sum(axis=0) + 1e-20)
    noise = np.percentile(e_db, 10)
    thr = max(noise + 12.0, -60.0)
    act = e_db > thr
    Pa = P[:, act]
    e_act = e_db[act]

    tot = Pa.sum()
    edges = [e * 1000 for e in EDGES_KHZ]
    bands = []
    low_env = Pa[(f < 4000)].sum(axis=0)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        if not m.any():
            continue
        pb = Pa[m].sum(axis=0)
        p = pb.sum()
        env = pb
        c = (np.corrcoef(env, low_env)[0, 1]
             if p > 0 and env.std() > 0 else float("nan"))
        flat = (np.exp(np.mean(np.log(Pa[m] + 1e-30))) /
                (np.mean(Pa[m]) + 1e-30))
        bands.append({
            "band_khz": f"{lo/1000:g}-{hi/1000:g}",
            "energy_frac": float(p / tot),
            "dbrel_total": round(float(10 * np.log10(p / tot + 1e-20)), 1),
            "abs_dbfs": round(float(10 * np.log10(p / max(len(e_act), 1)
                                                  + 1e-20)), 1),
            "flatness": round(float(flat), 3),
            "env_corr_0_4k": None if np.isnan(c) else round(float(c), 2),
        })

    # 1/3-octave powers for loudness model
    fc = np.array([25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315,
                   400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150,
                   4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000])
    p3 = []
    for c in fc:
        m = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        p3.append(Pa[m].sum() if m.any() else 0.0)
    p3 = np.array(p3)
    keep = p3 > 0
    fc_k, p_k = fc[keep], p3[keep]
    L = 65.0 + 10 * np.log10(p_k / p_k.sum())  # assumed 65 dB SPL speech
    T = iso226_threshold(fc_k)
    exc = np.maximum(np.power(10.0, (L - T) / 10.0) ** 0.23 - 1.0, 0.0)
    aw = aw_weight(fc_k)
    aw_e = p_k * aw ** 2

    def cum(freqs, weights):
        w = weights / weights.sum()
        return {f">{c}kHz": round(float(w[freqs >= c * 1000].sum()), 4)
                for c in CUTS}

    results[name] = {
        "file": path,
        "sr": sr,
        "duration_s": round(len(x) / sr, 2),
        "active_frac": round(float(act.mean()), 3),
        "active_dbfs": round(float(np.median(e_act)), 1),
        "bands": bands,
        "cum_energy_frac": cum(fc_k, p_k),
        "cum_aw_energy_frac": cum(fc_k, aw_e),
        "cum_loudness_frac": cum(fc_k, exc),
        "thirds": [{"fc_hz": float(a), "dbrel": round(float(10 * np.log10(b / p_k.sum() + 1e-20)), 1),
                    "spl": round(float(l), 1), "threshold": round(float(t), 1),
                    "loudness": float(e)}
                   for a, b, l, t, e in zip(fc_k, p_k, L, T, exc)],
    }
    return results[name]


def iso226_threshold(f_hz):
    """Hearing threshold (dB SPL) from ISO 226:2003 at 1/3-octave centres."""
    f = np.asarray(f_hz, dtype=float)
    F = np.array([20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250,
                  315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500,
                  3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000, 20000])
    D = np.array([78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1,
                  17.9, 14.4, 11.4, 8.6, 6.2, 4.4, 3.0, 2.2, 2.4, 3.5,
                  1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 5.0, 12.5, 13.2,
                  18.2, 40.5, 72.5])
    return np.interp(f, F, D, left=78.5, right=120.0)


def aw_weight(fc_hz):
    f2 = (fc_hz / 1000.0) ** 2
    ra = (12194 ** 2 * f2 ** 2) / (
        (f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
        * (f2 + 12194 ** 2))
    return ra * 10 ** (2.0 / 20)


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {}
    for name, path in FILES.items():
        if not os.path.exists(path):
            print("skip", path)
            continue
        print(f"== {name} ==")
        r = analyze(name, path, results)
        print(f"   sr={r['sr']} dur={r['duration_s']}s active={r['active_frac']} "
              f"median active {r['active_dbfs']} dBFS")
        for b in r["bands"]:
            print(f"   {b['band_khz']:>8s} kHz  share {b['energy_frac']*100:8.4f}%  "
                  f"rel {b['dbrel_total']:+7.1f} dB  abs {b['abs_dbfs']:+7.1f} dBFS  "
                  f"flat {b['flatness']:.3f}  corr {b['env_corr_0_4k']}")
        print(f"   energy  >cut: {r['cum_energy_frac']}")
        print(f"   A-wtd   >cut: {r['cum_aw_energy_frac']}")
        print(f"   loudness>cut: {r['cum_loudness_frac']}")
    with open(os.path.join(OUT, "spectra.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    print("\nwrote", os.path.join(OUT, "spectra.json"))


if __name__ == "__main__":
    main()
