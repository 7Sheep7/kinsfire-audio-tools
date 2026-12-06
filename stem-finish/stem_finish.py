#!/usr/bin/env python3
"""Finish a vocal stem for a mix (a stem, not a master): plain gain to a LUFS target, true-peak check,
a clean tail, float32 + 24-bit exports and a QC report. No limiter or glue.

  * target -18.0 LUFS, true peak ceiling -3 dBTP (both configurable)
  * if the gain would break the ceiling, gain is held back and the LUFS miss is reported (never a limiter)
  * tail: pad with silence until the last 50 ms is <= -70 dBFS, then a >= 10 ms fade; first 5 ms untouched

  python3 stem_finish.py vocal.wav -o out/stem [--lufs -18] [--tp -3] [--tail-pad-s 0.5]
Writes <o>_f32.wav, <o>_24.wav and <o>.qc.json.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

EPS = 1e-12
db = lambda x: 20 * np.log10(max(float(x), EPS))


def tp(y):
    return db(np.abs(resample_poly(y, 4, 1, axis=0)).max())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output-prefix", type=Path, required=True)
    ap.add_argument("--lufs", type=float, default=-18.0)
    ap.add_argument("--tp", type=float, default=-3.0)
    ap.add_argument("--tail-pad-s", type=float, default=0.5)
    ap.add_argument("--fade-ms", type=float, default=10.0)
    a = ap.parse_args()

    y, sr = sf.read(str(a.input), dtype="float64", always_2d=True)
    sha_in = hashlib.sha256(a.input.read_bytes()).hexdigest()
    if not np.isfinite(y).all():
        sys.exit("input has NaN/inf")
    meter = pyln.Meter(sr)
    l_in = float(meter.integrated_loudness(y))
    gain = a.lufs - l_in
    tp_in = tp(y)
    held = False
    if tp_in + gain > a.tp:
        gain = a.tp - tp_in
        held = True
    g = 10 ** (gain / 20)
    out = y * g

    # tail: pad then fade, leaving the first 5 ms untouched
    pad = np.zeros((int(a.tail_pad_s * sr), y.shape[1]))
    out = np.concatenate([out, pad])
    nf = int(a.fade_ms / 1000 * sr)
    out[-nf:] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(nf) / nf))[:, None]
    tail_db = db(np.abs(out[-int(0.05 * sr) :]).max())

    mono, mono_in = out.mean(axis=1), y.mean(axis=1)
    n = len(y)
    resid = out[:n] - y * g
    null_db = db(np.abs(resid[int(0.005 * sr) : n - nf]).max())
    corr = float(np.corrcoef(mono[:n], mono_in)[0, 1]) if mono_in.std() > 0 else 1.0
    lr = float(np.corrcoef(out[:, 0], out[:, 1])[0, 1]) if y.shape[1] == 2 and out[:, 0].std() > 0 and out[:, 1].std() > 0 else None
    fold = None
    if y.shape[1] == 2:
        fold = round(float(meter.integrated_loudness(mono[:, None] * np.ones((1, 2))) - meter.integrated_loudness(out)), 2)
    qc = dict(
        source_sha256=sha_in, sample_rate=sr, lufs_in=round(l_in, 2), gain_db=round(gain, 3), gain_held_by_ceiling=held,
        lufs_out=round(float(meter.integrated_loudness(out[:n])), 2), true_peak_dbtp=round(tp(out), 2),
        length_in_s=round(n / sr, 3), length_out_s=round(len(out) / sr, 3),
        polarity_corr_lag0=round(corr, 5), dc_offset=[round(float(v), 7) for v in out.mean(axis=0)],
        has_nan=False, clipped_samples=int(np.count_nonzero(np.abs(out) >= 0.999)),
        null_after_gain_db=round(null_db, 1), lr_correlation=None if lr is None else round(lr, 3), mono_fold_delta_lu=fold,
        tail_last_50ms_dbfs=round(tail_db, 1),
    )
    qc["pass"] = bool(abs(qc["lufs_out"] - a.lufs) <= 0.2 and qc["true_peak_dbtp"] <= a.tp + 1e-6 and tail_db <= -70 and null_db <= -60 and corr > 0 and qc["clipped_samples"] == 0)
    p = a.output_prefix
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(p) + "_f32.wav", out, sr, subtype="FLOAT")
    sf.write(str(p) + "_24.wav", out, sr, subtype="PCM_24")
    qc["sha256_f32"] = hashlib.sha256(Path(str(p) + "_f32.wav").read_bytes()).hexdigest()
    Path(str(p) + ".qc.json").write_text(json.dumps(qc, indent=2) + "\n")
    print(json.dumps(qc, indent=2))
    return 0 if qc["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
