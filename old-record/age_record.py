#!/usr/bin/env python3
"""Synthetic 78-rpm aging: vocal chain + surface bed (hiss, swish, ticks, pops, rumble).

No old recording is read or mixed in. Works best on a dry vocal stem or a short section.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, fftconvolve, firwin2, lfilter, sosfilt, sosfiltfilt

SR = 48000
REV = 78 / 60.0  # 78-rpm once-per-turn

# Two surface beds: "intro" sits under a vocal, "leadin" is a denser crackle-only opening.
SURFACE = {
    "leadin": dict(hiss_db=-38.5, tick_sig=5.0, tick_rate=250.0, tick_db=-16.0, pop_rate=12.0, pop_db=-10.0, swish_depth_db=5.5, rumble_db=-52.0),
    "intro": dict(hiss_db=-41.6, tick_sig=3.5, tick_rate=250.0, tick_db=-18.0, pop_rate=1.9, pop_db=-14.0, swish_depth_db=2.6, rumble_db=-52.0),
}

# light: the take already has some period character. heavy: the take is clean and modern.
PRESETS = {
    "light": dict(wet=0.05, drive=1.4),
    "heavy": dict(wet=0.08, drive=1.8),
}


def _to_mono(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=1) if y.ndim > 1 else y.astype(np.float64)


def _resample_if_needed(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return y.astype(np.float64)
    import soxr

    return soxr.resample(y.astype(np.float64), sr, SR)


def room_ir(seed: int, rt60: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(rt60 * 1.2 * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.91 * t / rt60)
    ir = sosfilt(butter(2, [250, 5000], "bandpass", fs=SR, output="sos"), ir)
    ir[: int(0.004 * SR)] = 0
    ir /= np.sqrt(np.sum(ir**2))
    er = np.zeros(n)
    for d, g in [(0.007, 0.5), (0.013, 0.38), (0.019, 0.3), (0.029, 0.22), (0.041, 0.15)]:
        er[int(d * SR)] = g
    return ir, er


def wowflutter(x: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(len(x)) / SR
    dw = 0.00173 / (2 * np.pi * REV)  # ~3 cents wow at 78 rpm
    df = 0.00058 / (2 * np.pi * 7.0)  # ~1 cent flutter at 7 Hz
    d = (
        dw * np.sin(2 * np.pi * REV * t + rng.uniform(0, 6.28))
        + df * np.sin(2 * np.pi * 7.0 * t + rng.uniform(0, 6.28))
        + 0.6 * df * np.sin(2 * np.pi * 6.1 * t)
    )
    return np.interp(t - d - dw - df * 2, t, x, left=0.0)


def age_vocal(dry: np.ndarray, seed: int, wet: float = 0.05, drive: float = 1.4) -> np.ndarray:
    """Leveler, small room, 300–3500 Hz horn band, tanh saturation, wow/flutter."""
    x = dry.astype(np.float64)
    w = int(0.3 * SR)
    env = np.sqrt(np.convolve(x**2, np.ones(w) / w, "same") + 1e-12)
    edb = 20 * np.log10(env)
    sung = edb > edb.max() - 35
    thr = np.median(edb[sung]) if np.any(sung) else np.median(edb)
    g = (thr - edb) * 0.5
    g = np.where(sung, np.clip(g, -8, 6), 0)
    g = uniform_filter1d(g, int(0.05 * SR))
    x = x * 10 ** (g / 20)
    ir, er = room_ir(seed)
    x = x + 0.6 * fftconvolve(x, er)[: len(x)] * 0.5 + wet * fftconvolve(x, ir)[: len(x)] * 3.0
    x = sosfiltfilt(butter(4, 300, "high", fs=SR, output="sos"), x)
    x = sosfiltfilt(butter(4, 3500, "low", fs=SR, output="sos"), x)
    x = x + 0.35 * sosfiltfilt(butter(2, [1100, 1800], "bandpass", fs=SR, output="sos"), x)
    pk = np.percentile(np.abs(x), 99.9)
    if pk > 0:
        x = np.tanh(drive * x / pk) / np.tanh(drive) * pk
    return wowflutter(x, seed)


def _hiss_shape(n: int, rng: np.random.Generator) -> np.ndarray:
    """Fresh noise with a gentle 78-like spectrum. Does not use any recorded audio."""
    W = np.fft.rfft(rng.standard_normal(n))
    fr = np.fft.rfftfreq(n, 1 / SR)
    mag = 1.0 / np.maximum(fr, 30.0) ** 0.5
    mag *= 1.0 / np.sqrt(1.0 + (fr / 6000.0) ** 4)
    mag[fr < 30] = 0
    h = np.fft.irfft(W * mag, n)
    return h / np.sqrt(np.mean(h**2) + 1e-30)


def surface_bed(n: int, seed: int, which: str = "intro") -> np.ndarray:
    """Fully synthetic 78-rpm surface: hiss, once-per-turn swish, rumble, ticks, pops."""
    p = SURFACE[which]
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    ph0 = rng.uniform(0, 1)
    cyc = (t * REV + ph0) % 1.0
    h = _hiss_shape(n, rng)
    sh = np.exp(-0.5 * ((cyc - 0.55) / 0.16) ** 2)
    sh = (sh - sh.mean()) / (sh.max() - sh.min() + 1e-12)
    jitter = 1 + 0.15 * uniform_filter1d(rng.standard_normal(n), SR // 2) * np.sqrt(SR // 2) / 50
    swish = 10 ** (p["swish_depth_db"] * sh * np.clip(jitter, 0.6, 1.4) / 20)
    wh = sosfilt(butter(2, [1500, 6000], "bandpass", fs=SR, output="sos"), rng.standard_normal(n))
    wh /= np.sqrt(np.mean(wh**2) + 1e-30)
    whoosh = wh * np.exp(-0.5 * ((cyc - 0.55) / 0.08) ** 2) * 10 ** (-14 / 20)
    hiss = (h * swish + whoosh) * 10 ** (p["hiss_db"] / 20)
    ru = sosfilt(butter(2, 35, "low", fs=SR, output="sos"), rng.standard_normal(n))
    ru = ru / np.sqrt(np.mean(ru**2) + 1e-30) * 10 ** (p["rumble_db"] / 20) * (1 + 0.3 * np.sin(2 * np.pi * cyc))
    out = hiss + ru
    for rate, lvl, sig, dec, lp in (
        (p["tick_rate"], p["tick_db"], p["tick_sig"], 0.00015, 9000),
        (p["pop_rate"], p["pop_db"], 4.0, 0.0006, 5000),
    ):
        k = int(rng.poisson(rate * n / SR))
        if k <= 0 or n <= 600:
            continue
        pos = np.sort(rng.integers(0, n - 600, k))
        keep = rng.random(k) < (0.75 + 0.25 * np.exp(-0.5 * ((cyc[pos] - 0.55) / 0.2) ** 2))
        pos = pos[keep]
        k = len(pos)
        if k == 0:
            continue
        amp = 10 ** ((lvl + np.minimum(rng.normal(0, sig, k), 2.2 * sig)) / 20) * rng.choice([-1, 1], k)
        imp = np.zeros(n)
        np.add.at(imp, pos, amp)
        a = np.exp(-1 / (dec * SR))
        x = lfilter([1, -1], [1, -a], imp)
        x = sosfilt(butter(2, lp, "low", fs=SR, output="sos"), x)
        if lp == 5000:
            x += sosfilt(butter(2, 160, "low", fs=SR, output="sos"), imp) * 3.0
        out += x
    return out.astype(np.float64)


def leadin_tilt(x: np.ndarray, which: str) -> np.ndarray:
    fr = np.array([0, 2000, 3500, 8000, 9500, SR / 2]) / (SR / 2)
    if which == "leadin":
        g = np.array([0, 0, -3.5, -3.5, 0, 0])
    else:
        g = np.array([0, 0, -1.5, -1.5, 1.5, 1.5])
    h = firwin2(2049, fr, 10 ** (g / 20))
    return fftconvolve(x, h)[1024 : 1024 + len(x)]


def process(
    dry: np.ndarray,
    *,
    mode: str,
    preset: str,
    surface: str,
    seed: int,
    lead_in_s: float,
) -> tuple[np.ndarray, dict]:
    p = PRESETS[preset]
    n_dry = len(dry)
    pad = int(round(lead_in_s * SR))
    meta = dict(preset=preset, mode=mode, surface=surface, seed=seed, lead_in_s=lead_in_s, **p)

    vocal = np.zeros(pad + n_dry)
    if mode in ("vocal", "both"):
        aged = age_vocal(dry, seed=seed, wet=p["wet"], drive=p["drive"])
        vocal[pad : pad + len(aged)] = aged[:n_dry]

    bed = np.zeros_like(vocal)
    if mode in ("surface", "both"):
        raw = surface_bed(len(vocal), seed=seed + 17, which=surface)
        if pad > 0 and surface != "leadin":
            a = leadin_tilt(surface_bed(len(vocal), seed=seed + 17, which="leadin"), "leadin")
            b = leadin_tilt(raw, "intro")
            t0, t1 = pad / SR, pad / SR + 0.45
            w = np.clip((np.arange(len(vocal)) / SR - t0) / max(t1 - t0, 1e-6), 0, 1)
            w = np.sin(np.pi / 2 * w) ** 2
            bed = a * np.sqrt(1 - w) + b * np.sqrt(w)
        else:
            bed = leadin_tilt(raw, "leadin" if surface == "leadin" else "intro")

    out = vocal + bed
    peak = np.max(np.abs(out)) + 1e-12
    if peak > 0.95:
        out *= 0.95 / peak
        meta["peak_trim_db"] = round(float(20 * np.log10(0.95 / peak)), 2)
    meta["duration_s"] = round(len(out) / SR, 3)
    return out, meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Age a new vocal or section to sound like a 78, with synthetic crackle only.")
    ap.add_argument("input", type=Path, help="Source WAV/FLAC (vocal stem preferred)")
    ap.add_argument("-o", "--output", type=Path, required=True, help="New file; never overwrites the source")
    ap.add_argument("--mode", choices=["vocal", "surface", "both"], default="both")
    ap.add_argument("--preset", choices=["light", "heavy"], default="light", help="light = take already has period character; heavy = clean modern take")
    ap.add_argument("--surface", choices=["intro", "leadin"], default="intro")
    ap.add_argument("--lead-in", type=float, default=0.0, help="Seconds of surface only before the vocal (about 2 is a good start)")
    ap.add_argument("--seed", type=int, default=78)
    args = ap.parse_args()

    src = args.input.resolve()
    dst = args.output.resolve()
    if dst == src:
        print("Refusing to overwrite the source file. Pick a new --output path.", file=sys.stderr)
        return 2
    y, sr = sf.read(str(src), dtype="float64")
    mono = _resample_if_needed(_to_mono(y), sr)
    out, meta = process(
        mono,
        mode=args.mode,
        preset=args.preset,
        surface=args.surface,
        seed=args.seed,
        lead_in_s=args.lead_in,
    )
    stereo = np.stack([out, out], 1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), stereo, SR, subtype="PCM_16")
    meta_path = dst.with_suffix(".json")
    meta["source"] = src.name
    meta["output"] = dst.name
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
