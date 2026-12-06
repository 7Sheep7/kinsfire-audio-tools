#!/usr/bin/env bash
# Runs every tool on synthetic audio and checks the results. Needs ffmpeg and the requirements installed.
set -euo pipefail
cd "$(dirname "$0")/.."
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
py=python3
$py examples/make_synthetic.py --kind voice   -o "$T/voice.wav"   --seconds 20
$py examples/make_synthetic.py --kind music   -o "$T/music.wav"   --seconds 30
$py examples/make_synthetic.py --kind phrases -o "$T/phrases.wav" --seconds 14

echo "== old-record";     $py old-record/age_record.py "$T/voice.wav" -o "$T/aged.wav" --preset heavy --lead-in 1.0 >/dev/null
echo "== ab-player";      $py ab-player/ab_player.py --a "A=$T/music.wav" --b "B=$T/aged.wav" -o "$T/player.html" >/dev/null
echo "== vocal-cleanup";  $py vocal-cleanup/vocal_cleanup.py "$T/voice.wav" -o "$T/clean.wav" --auto-notch >/dev/null
echo "== take-check";     $py take-check/take_check.py "$T/phrases.wav" --bpm 100 >/dev/null
echo "== gap-timing";     $py gap-timing/gap_timing.py "$T/phrases.wav" -o "$T/tight.wav" --bpm 100 >/dev/null
echo "== stem-finish";    $py stem-finish/stem_finish.py "$T/clean.wav" -o "$T/stem" >/dev/null
echo "== reel-builder";   $py reel-builder/make_reel.py "$T/music.wav" --start 4 --duration 10 --hook "Test hook line" --footer "Artist - Test" -o "$T/reel.mp4" >/dev/null

$py - "$T" <<'PY'
import json, sys, pathlib
import numpy as np, soundfile as sf
T = pathlib.Path(sys.argv[1])
r = json.loads((T / "reel.json").read_text());       assert r["checks_pass"] and r["unequal_samples_between_fades"] == 0
g = json.loads((T / "tight.report.json").read_text()); assert g["phrases_bit_exact"] and g["lufs_within_0p2"] and g["no_bigger_step"]
c = json.loads((T / "clean.report.json").read_text()); assert c["spread_after_db"] < c["spread_before_db"] and c["true_peak_ok_minus1"]
s = json.loads((T / "stem.qc.json").read_text());    assert s["pass"]
y, sr = sf.read(T / "aged.wav"); assert sr == 48000 and np.isfinite(y).all()
assert (T / "player.html").stat().st_size > 100_000
print("all checks passed")
PY
