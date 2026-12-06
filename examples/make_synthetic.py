#!/usr/bin/env python3
"""Generate synthetic test audio (no real recordings) for trying the tools.

  python3 examples/make_synthetic.py --kind voice  -o out/voice.wav
  python3 examples/make_synthetic.py --kind music  -o out/music.wav --seconds 30
  python3 examples/make_synthetic.py --kind phrases -o out/phrases.wav
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf


def tone(f0, dur, sr, amp, rng):
    t = np.arange(int(dur * sr)) / sr
    y = sum(amp / h * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6.28)) for h in range(1, 8))
    env = np.minimum(1, np.minimum(t / 0.03, (dur - t) / 0.05))
    return y * np.clip(env, 0, 1)


def voice(sr, rng, seconds):
    """Syllable-like harmonic bursts of uneven loudness, plus hum and rumble."""
    n = int(seconds * sr)
    y = np.zeros(n)
    pos, i = int(0.3 * sr), 0
    while pos < n - int(0.6 * sr):
        d = rng.uniform(0.25, 0.5)
        amp = 0.18 * 10 ** (rng.uniform(-6, 3) / 20)
        s = tone(220 * 2 ** (rng.choice([0, 2, 4, 5, 7]) / 12), d, sr, amp, rng)
        y[pos : pos + len(s)] += s
        pos += len(s) + int(rng.uniform(0.15, 0.4) * sr)
        i += 1
    t = np.arange(n) / sr
    y += 0.01 * np.sin(2 * np.pi * 60 * t) + 0.02 * np.sin(2 * np.pi * 25 * t)
    y += 0.0005 * rng.standard_normal(n)
    return y


def music(sr, rng, seconds):
    """Chord pad plus a click-track-like kick, stereo."""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    pad = sum(0.1 * np.sin(2 * np.pi * f * t) for f in (130.81, 164.81, 196.0, 261.63))
    pad *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.25 * t)
    kick = np.zeros(n)
    for b in np.arange(0, seconds, 0.5):
        k = int(b * sr)
        m = min(int(0.15 * sr), n - k)
        tk = np.arange(m) / sr
        kick[k : k + m] += 0.5 * np.sin(2 * np.pi * (50 + 80 * np.exp(-tk * 40)) * tk) * np.exp(-tk * 18)
    l = pad + kick + 0.002 * rng.standard_normal(n)
    r = 0.9 * pad + kick + 0.002 * rng.standard_normal(n)
    return np.stack([l, r], 1)


def phrases(sr, rng, seconds):
    """Three-syllable phrases sitting slightly off a 100 BPM grid, with clear gaps."""
    n = int(seconds * sr)
    y = np.zeros(n)
    beat = 0.6
    for k in range(4):
        start = (0.5 + k * 4 * beat) + (0 if k == 0 else rng.uniform(0.06, 0.16))
        pos = int(start * sr)
        for _ in range(3):
            s = tone(220, 0.3, sr, 0.15, rng)
            y[pos : pos + len(s)] += s
            pos += len(s) + int(0.1 * sr)
    return y + 0.0003 * rng.standard_normal(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["voice", "music", "phrases"], default="voice")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    y = {"voice": voice, "music": music, "phrases": phrases}[a.kind](a.sr, rng, a.seconds)
    y = y / max(1e-9, np.abs(y).max()) * 0.8
    a.output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(a.output), y, a.sr, subtype="PCM_24")
    print(f"wrote {a.output.name}: {len(y) / a.sr:.1f}s, {a.sr} Hz")


if __name__ == "__main__":
    main()
