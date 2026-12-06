#!/usr/bin/env python3
"""Move whole phrases toward a tempo grid by editing only the silences between them.

No stretching, no pitch change, no gain. Every phrase stays a sample-exact copy.
Phrase = audio above -40 dBFS separated by gaps of 120 ms or more. The first phrase is the anchor and never moves.
Each splice sits in quiet room tone (<= -45 dBFS) with a 20 ms equal-power crossfade.
A phrase already within --tolerance-ms of a grid point is left alone. If a gap is too short to fix
(no quiet room for the cut) the phrase is reported and skipped.

  python3 gap_timing.py phrases.wav -o tight.wav --bpm 100 [--subdiv 1] [--tolerance-ms 30]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

EPS = 1e-12


def db(x):
    return 20 * np.log10(np.maximum(x, EPS))


def env_db(x, sr, win_s=0.01):
    w = max(1, int(win_s * sr))
    c = np.cumsum(np.insert(x ** 2, 0, 0))
    i = np.arange(len(x))
    lo, hi = np.maximum(i - w // 2, 0), np.minimum(i + w // 2, len(x))
    return db(np.sqrt((c[hi] - c[lo]) / np.maximum(hi - lo, 1)))


def find_phrases(mono, sr, thr_db=-40.0, min_gap_s=0.12):
    act = env_db(mono, sr) > thr_db
    idx = np.flatnonzero(np.diff(np.concatenate([[0], act.astype(int), [0]])))
    runs = [[idx[k], idx[k + 1]] for k in range(0, len(idx), 2)]
    out = []
    for r in runs:
        if out and r[0] - out[-1][1] < min_gap_s * sr:
            out[-1][1] = r[1]
        else:
            out.append(r)
    return out


def splice(g, a, b, xf):
    """out = g[:a] + g[b:], crossfading g[a-xf:a] into g[b-xf:b] (equal-power). Length change = a - b."""
    t = np.arange(xf) / xf
    fo, fi = np.cos(t * np.pi / 2), np.sin(t * np.pi / 2)
    mid = g[a - xf : a] * fo[:, None] + g[b - xf : b] * fi[:, None]
    return np.concatenate([g[: a - xf], mid, g[b:]])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--subdiv", type=int, default=1, help="Grid points per beat (1 = whole beats)")
    ap.add_argument("--tolerance-ms", type=float, default=30.0)
    ap.add_argument("--quiet-db", type=float, default=-45.0)
    ap.add_argument("--xfade-ms", type=float, default=20.0)
    a = ap.parse_args()
    if a.output.resolve() == a.input.resolve():
        sys.exit("refusing to overwrite the source")

    y, sr = sf.read(str(a.input), dtype="float64", always_2d=True)
    mono = y.mean(axis=1)
    ph = find_phrases(mono, sr)
    if len(ph) < 2:
        sys.exit("need at least two phrases")
    step = sr * 60.0 / a.bpm / a.subdiv
    xf = int(a.xfade_ms / 1000 * sr)
    tol = a.tolerance_ms / 1000 * sr
    e = env_db(mono, sr)

    out = y[: ph[0][1]]  # up to the end of the anchor phrase
    shift = 0
    rows = [dict(phrase=0, src_start_s=round(ph[0][0] / sr, 3), shift_ms=0, note="anchor")]
    placed = []  # (src_start, src_end, out_start)
    placed.append((ph[0][0], ph[0][1], ph[0][0]))
    for k in range(1, len(ph)):
        prev_end, s, en = ph[k - 1][1], ph[k][0], ph[k][1]
        gap = y[prev_end:s]
        ge = e[prev_end:s]
        quiet = np.flatnonzero(ge <= a.quiet_db)
        cur = s + shift  # where the onset lands now
        k_grid = round((cur - ph[0][0]) / step)
        want = ph[0][0] + k_grid * step
        d = int(round(want - cur))
        note = ""
        if abs(d) <= tol or k_grid == 0:
            d, note = 0, "left alone (within tolerance)"
        if d != 0:
            q0 = quiet[0] if len(quiet) else None
            q1 = quiet[-1] + 1 if len(quiet) else None
            # shorten (d<0): remove -d samples; lengthen (d>0): repeat d samples of room tone
            a_, b_ = ((q0 + q1) // 2, (q0 + q1) // 2 - d) if q0 is not None else (0, 0)
            if d > 0:
                a_, b_ = (q0 + q1) // 2, (q0 + q1) // 2 - d
            ok = q0 is not None and (b_ <= q1) and (a_ - xf >= q0) and (b_ - xf >= q0) and (a_ <= q1)
            if not ok:
                d, note = 0, "SKIPPED: not enough quiet room tone in this gap"
            else:
                gap = splice(gap, a_, b_, xf)
                note = "moved by editing the gap"
        out = np.concatenate([out, gap, y[s:en]])
        shift += d
        placed.append((s, en, s + shift))
        rows.append(dict(phrase=k, src_start_s=round(s / sr, 3), out_start_s=round((s + shift) / sr, 3), shift_ms=round(shift / sr * 1000, 1),
                         grid_offset_ms_after=round(((s + shift - ph[0][0]) - round((s + shift - ph[0][0]) / step) * step) / sr * 1000, 1), note=note))
    out = np.concatenate([out, y[ph[-1][1] :]])

    # checks: each phrase must match its source exactly at its new position
    worst = 0.0
    for s, en, o in placed:
        diff = np.abs(out[o : o + (en - s)] - y[s:en]).max()
        worst = max(worst, float(diff))
    m = pyln.Meter(sr)
    l_in, l_out = m.integrated_loudness(y), m.integrated_loudness(out)
    max_step_in = float(np.abs(np.diff(y, axis=0)).max())
    max_step_out = float(np.abs(np.diff(out, axis=0)).max())
    rep = dict(bpm=a.bpm, subdiv=a.subdiv, phrases=rows, phrase_max_abs_difference=worst,
               phrases_bit_exact=bool(worst == 0.0), lufs_in=round(float(l_in), 2), lufs_out=round(float(l_out), 2),
               lufs_within_0p2=bool(abs(l_in - l_out) <= 0.2), max_sample_step_in=round(max_step_in, 5),
               max_sample_step_out=round(max_step_out, 5), no_bigger_step=bool(max_step_out <= max_step_in + 1e-9),
               length_in_s=round(len(y) / sr, 3), length_out_s=round(len(out) / sr, 3))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(a.output), out, sr, subtype=sf.info(str(a.input)).subtype)
    a.output.with_suffix(".report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
    return 0 if rep["phrases_bit_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
