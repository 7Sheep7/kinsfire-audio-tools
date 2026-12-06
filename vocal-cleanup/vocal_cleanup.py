#!/usr/bin/env python3
"""Gentle vocal cleanup + clip-gain riding. Gain only; no noise reduction, no compressor.

Part A  Rumble and hum
  * zero-phase high-pass (18 dB/oct magnitude, default 80 Hz). Check your singer's lowest f0 first.
  * optional narrow notches for a steady tone (--notch 60 --notch 120) or --auto-notch, which only
    notches a tone that is stable in the quiet gaps and >10 dB above its neighbours.
Part B  Level riding, one gain per syllable/phrase chunk
  gain = K * (target - level), clipped to +/-3 dB, raised-cosine ramps placed in the gaps.
  Gaps and breaths stay at 0 dB (never ridden up), so smoothing resets at every gap.
  Syllables louder than the target are only ever turned down; quieter ones are lifted by K < 1 of the gap.

  python3 vocal_cleanup.py voice.wav -o clean.wav [--hpf 80] [--auto-notch] [--k 0.7] [--limit-db 3]
Writes clean.wav, clean.gains.csv (per-chunk gain table) and clean.report.json.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, iirnotch, resample_poly, sosfreqz, filtfilt

EPS = 1e-12


def db(x):
    return 20 * np.log10(np.maximum(x, EPS))


def zero_phase_highpass(x, sr, fc, order=3):
    """FFT-domain zero-phase filter using the Butterworth magnitude: order 3 = 18 dB/oct."""
    n = len(x)
    sos = butter(order, fc, "high", fs=sr, output="sos")
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / sr)
    _, h = sosfreqz(sos, worN=f, fs=sr)
    return np.fft.irfft(X * np.abs(h), n)


def frame_rms(x, sr, win_s):
    w = max(1, int(win_s * sr))
    c = np.cumsum(np.insert(x.astype(np.float64) ** 2, 0, 0))
    idx = np.arange(len(x))
    lo, hi = np.maximum(idx - w // 2, 0), np.minimum(idx + w // 2, len(x))
    return np.sqrt((c[hi] - c[lo]) / np.maximum(hi - lo, 1))


def find_hum(x, sr, thresh_db=10.0):
    """Candidates at 50/60 Hz and harmonics that are stable in the quietest frames and stand out."""
    hop = int(0.05 * sr)
    env = frame_rms(x, sr, 0.05)[::hop]
    quiet = np.argsort(env)[: max(4, len(env) // 8)]
    n = int(0.5 * sr)
    acc = None
    for q in quiet:
        a = q * hop
        seg = x[a : a + n]
        if len(seg) < n:
            continue
        s = np.abs(np.fft.rfft(seg * np.hanning(n))) ** 2
        acc = s if acc is None else acc + s
    if acc is None:
        return []
    f = np.fft.rfftfreq(n, 1 / sr)
    out = []
    for base in (50.0, 60.0):
        for k in range(1, 5):
            f0 = base * k
            near = (f > f0 - 2) & (f < f0 + 2)
            ring = ((f > f0 - 15) & (f < f0 - 4)) | ((f > f0 + 4) & (f < f0 + 15))
            if near.any() and ring.any():
                lvl = 10 * np.log10(acc[near].max() / (np.median(acc[ring]) + EPS))
                if lvl > thresh_db:
                    out.append((f0, round(float(lvl), 1)))
    return out


def segments(x, sr, min_len=0.10, merge_gap=0.08, above_floor_db=15.0):
    env = frame_rms(x, sr, 0.02)
    floor = np.percentile(env, 10)
    active = db(env) > db(floor) + above_floor_db
    segs, i, n = [], 0, len(x)
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            segs.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < merge_gap * sr:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    return [tuple(s) for s in merged if s[1] - s[0] >= min_len * sr]


def ride(x, sr, segs, k, limit_db, ramp_s, target_db=None):
    lv = np.array([db(np.sqrt(np.mean(x[a:b] ** 2))) for a, b in segs])
    target = float(np.median(lv)) if target_db is None else target_db
    gains = np.clip(k * (target - lv), -limit_db, limit_db)
    gains = np.where(lv >= target, np.minimum(gains, 0), gains)  # nothing above target is boosted
    g = np.zeros(len(x))
    for i, ((a, b), gd) in enumerate(zip(segs, gains)):
        prev_end = segs[i - 1][1] if i else 0
        next_start = segs[i + 1][0] if i + 1 < len(segs) else len(x)
        r_in = int(min(ramp_s * sr, (a - prev_end) // 2 if i else a))
        r_out = int(min(ramp_s * sr, (next_start - b) // 2 if i + 1 < len(segs) else len(x) - b))
        g[a:b] = gd
        if r_in > 0:
            g[a - r_in : a] = gd * (0.5 - 0.5 * np.cos(np.pi * np.arange(r_in) / r_in))
        if r_out > 0:
            g[b : b + r_out] = gd * (0.5 + 0.5 * np.cos(np.pi * np.arange(r_out) / r_out))
    return g, lv, gains, target


def true_peak_db(x, os=4):
    y = resample_poly(x, os, 1, axis=0)
    return float(db(np.abs(y).max()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--hpf", type=float, default=80.0, help="High-pass Hz (0 = off). 90 is also common")
    ap.add_argument("--notch", type=float, action="append", default=[], help="Hz of a proven steady tone (repeatable)")
    ap.add_argument("--auto-notch", action="store_true", help="Notch hum found in quiet gaps")
    ap.add_argument("--no-ride", action="store_true")
    ap.add_argument("--k", type=float, default=0.7, help="Riding strength 0.6-0.8")
    ap.add_argument("--limit-db", type=float, default=3.0)
    ap.add_argument("--ramp-ms", type=float, default=70.0)
    ap.add_argument("--target-db", type=float, default=None, help="Chunk level to ride toward (default: median)")
    a = ap.parse_args()
    if a.output.resolve() == a.input.resolve():
        sys.exit("refusing to overwrite the source")

    y, sr = sf.read(str(a.input), dtype="float64", always_2d=True)
    src_hash = hashlib.sha256(a.input.read_bytes()).hexdigest()
    mono = y.mean(axis=1)
    rep = dict(source_sha256=src_hash, sample_rate=sr, hpf_hz=a.hpf)

    notches = list(a.notch)
    if a.auto_notch:
        found = find_hum(mono, sr)
        rep["hum_found"] = found
        notches += [f for f, _ in found]
    rep["notches_hz"] = sorted(set(notches))

    out = y.copy()
    for c in range(out.shape[1]):
        ch = out[:, c]
        if a.hpf > 0:
            ch = zero_phase_highpass(ch, sr, a.hpf)
        for f0 in rep["notches_hz"]:
            b, aa = iirnotch(f0, Q=30, fs=sr)
            ch = filtfilt(b, aa, ch)
        out[:, c] = ch

    cm = out.mean(axis=1)
    segs = segments(cm, sr)
    rep["chunks"] = len(segs)
    rows = []
    if not a.no_ride and segs:
        g, lv, gains, target = ride(cm, sr, segs, a.k, a.limit_db, a.ramp_ms / 1000, a.target_db)
        out = out * (10 ** (g / 20))[:, None]
        after = np.array([db(np.sqrt(np.mean(out.mean(axis=1)[s:e] ** 2))) for s, e in segs])
        spread = lambda v: float(np.percentile(v, 90) - np.percentile(v, 10))
        rep.update(target_db=round(target, 2), spread_before_db=round(spread(lv), 2), spread_after_db=round(spread(after), 2),
                   max_boost_db=round(float(gains.max()), 2), max_cut_db=round(float(gains.min()), 2))
        for i, ((s, e), l, gd, af) in enumerate(zip(segs, lv, gains, after)):
            rows.append([i, round(s / sr, 3), round(e / sr, 3), round(float(l), 2), round(float(gd), 2), round(float(af), 2)])
    elif not segs:
        rep["note"] = "no active chunks found; riding skipped"

    rep["true_peak_dbtp"] = round(true_peak_db(out), 2)
    rep["true_peak_ok_minus1"] = rep["true_peak_dbtp"] <= -1.0
    a.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(a.output), out, sr, subtype="PCM_24")
    with open(a.output.with_suffix(".gains.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chunk", "start_s", "end_s", "level_db_before", "gain_db", "level_db_after"])
        w.writerows(rows)
    rep["output"] = a.output.name
    a.output.with_suffix(".report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
