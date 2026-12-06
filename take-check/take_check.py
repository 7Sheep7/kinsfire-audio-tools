#!/usr/bin/env python3
"""Measure one or more vocal takes and rank them. Metrics only: it never processes or changes audio,
and it cannot hear. Your ear decides.

Per take: sample rate / bit depth, dual-mono check, duration, room-tone level, integrated LUFS,
sample peak, 4x true peak, clipped runs, sung phrases, per-phrase pitch (median Hz, IQR in cents,
offset from A440 in cents) and, if --bpm is given, onset timing against a grid anchored on the first phrase.

  python3 take_check.py take1.wav take2.wav [--bpm 100] [--fmin 150 --fmax 900] [--json report.json]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

EPS = 1e-12


def db(x):
    return 20 * np.log10(max(float(x), EPS))


def rms_env(x, sr, win_s):
    w = max(1, int(win_s * sr))
    c = np.cumsum(np.insert(x ** 2, 0, 0))
    i = np.arange(len(x))
    lo, hi = np.maximum(i - w // 2, 0), np.minimum(i + w // 2, len(x))
    return np.sqrt((c[hi] - c[lo]) / np.maximum(hi - lo, 1))


def f0_track(x, sr, fmin, fmax, hop_s=0.02, win_s=0.06):
    """Autocorrelation pitch with a voicing score. Returns (times, f0 or nan, voicing)."""
    n, hop = int(win_s * sr), int(hop_s * sr)
    lo, hi = int(sr / fmax), int(sr / fmin)
    t, f0, v = [], [], []
    for a in range(0, len(x) - n - hi, hop):
        seg = x[a : a + n + hi]
        w = seg[:n] - seg[:n].mean()
        e = np.dot(w, w)
        t.append(a / sr)
        if e < 1e-8:
            f0.append(np.nan); v.append(0.0); continue
        F = np.fft.rfft(seg - seg.mean(), 2 * len(seg))
        ac = np.fft.irfft(np.abs(F) ** 2)[: hi + 1]
        ac = ac / (ac[0] + EPS)
        lag = lo + int(np.argmax(ac[lo : hi + 1]))
        f0.append(sr / lag if ac[lag] > 0.5 else np.nan)
        v.append(float(ac[lag]))
    return np.array(t), np.array(f0), np.array(v)


def analyse(path: Path, a):
    y, sr = sf.read(str(path), dtype="float64", always_2d=True)
    info = sf.info(str(path))
    mono = y.mean(axis=1)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    env = rms_env(mono, sr, 0.15)
    room = float(np.percentile(env, 10))
    thr = room * 10 ** (20 / 20)  # sung threshold = room + 20 dB
    active = env > thr
    # phrases = active runs, merged when the dip is shorter than 0.3 s
    ph, i, n = [], 0, len(mono)
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            ph.append([i, j]); i = j
        else:
            i += 1
    merged = []
    for p in ph:
        if merged and p[0] - merged[-1][1] < 0.3 * sr:
            merged[-1][1] = p[1]
        else:
            merged.append(p)
    merged = [p for p in merged if p[1] - p[0] > 0.2 * sr]

    tp = db(np.abs(resample_poly(y, 4, 1, axis=0)).max())
    peak = db(np.abs(y).max())
    clipped = np.abs(mono) >= 0.999
    runs = int(np.count_nonzero(np.diff(np.concatenate([[0], clipped.astype(int)])) == 1))
    dual = bool(y.shape[1] == 2 and np.array_equal(y[:, 0], y[:, 1]))

    t, f0, v = f0_track(mono, sr, a.fmin, a.fmax)
    phrases = []
    for k, (s, e) in enumerate(merged):
        m = (t >= s / sr) & (t <= e / sr) & ~np.isnan(f0)
        item = dict(index=k, start_s=round(s / sr, 3), end_s=round(e / sr, 3), level_dbfs=round(db(np.sqrt(np.mean(mono[s:e] ** 2))), 1))
        if m.sum() > 5:
            cents = 1200 * np.log2(f0[m] / 440.0)
            med = np.median(cents)
            item.update(median_hz=round(float(np.median(f0[m])), 1), pitch_iqr_cents=round(float(np.subtract(*np.percentile(cents, [75, 25]))), 1),
                        offset_from_a440_cents=round(float((med + 50) % 100 - 50), 1))
        phrases.append(item)
    if a.bpm and phrases:
        beat = 60.0 / a.bpm
        t0 = phrases[0]["start_s"]
        for p in phrases:
            off = (p["start_s"] - t0 + beat / 2) % beat - beat / 2
            p["grid_offset_ms"] = round(off * 1000)
            p["timing"] = "good" if abs(off) <= 0.25 else ("ok" if abs(off) <= 0.6 else "late")
    iqrs = [p["pitch_iqr_cents"] for p in phrases if "pitch_iqr_cents" in p]
    loud = float(pyln.Meter(sr).integrated_loudness(y))
    res = dict(
        file=path.name, sha256=sha, sample_rate=sr, subtype=info.subtype, channels=y.shape[1], dual_mono=dual,
        duration_s=round(n / sr, 2), room_tone_dbfs=round(db(room), 1), lufs=round(loud, 2),
        sample_peak_dbfs=round(peak, 2), true_peak_dbtp=round(tp, 2), clipped_runs=runs,
        flags=[x for x in ["gain down first (peak above -0.3 dBFS)" if peak > -0.3 else "", f"{runs} clipped run(s)" if runs else ""] if x],
        phrases=phrases, median_pitch_iqr_cents=round(float(np.median(iqrs)), 1) if iqrs else None,
        worst_grid_offset_ms=max((abs(p["grid_offset_ms"]) for p in phrases if "grid_offset_ms" in p), default=None),
    )
    return res


def rank(results):
    def key(r):
        return (
            r["worst_grid_offset_ms"] if r["worst_grid_offset_ms"] is not None else 0,
            r["median_pitch_iqr_cents"] if r["median_pitch_iqr_cents"] is not None else 999,
            r["clipped_runs"],
            -(-0.3 - r["sample_peak_dbfs"]),  # more headroom is better
            r["room_tone_dbfs"],
        )
    return [r["file"] for r in sorted(results, key=key)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--bpm", type=float)
    ap.add_argument("--fmin", type=float, default=150.0)
    ap.add_argument("--fmax", type=float, default=900.0)
    ap.add_argument("--json", type=Path, help="Also write the full report here")
    a = ap.parse_args()
    results = [analyse(p, a) for p in a.files]
    out = dict(note="Metrics only. I can't hear; listen before choosing.", ranking=rank(results) if len(results) > 1 else None, takes=results)
    if a.json:
        a.json.write_text(json.dumps(out, indent=2) + "\n")
    for r in results:
        print(f"{r['file']}: {r['duration_s']}s  {r['lufs']} LUFS  peak {r['sample_peak_dbfs']} dBFS  TP {r['true_peak_dbtp']}  room {r['room_tone_dbfs']} dBFS  phrases {len(r['phrases'])}  pitch IQR {r['median_pitch_iqr_cents']} c  worst grid off {r['worst_grid_offset_ms']} ms  flags {r['flags']}")
    if out["ranking"]:
        print("ranking (best first, metrics only):", out["ranking"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
