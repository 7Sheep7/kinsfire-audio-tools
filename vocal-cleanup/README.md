# vocal-cleanup

Gentle vocal cleanup in two parts. It uses gain and filters only: no spectral noise reduction, no compressor.

**A. Rumble and hum.** Zero-phase high-pass (18 dB/oct magnitude, default 80 Hz; check your singer's lowest pitch first). Optional narrow notches (`--notch 60`), or `--auto-notch`, which only notches a tone that is stable in the quiet gaps and more than 10 dB above its neighbours.

**B. Clip-gain riding.** The track is split into chunks (syllables/phrases). Each gets `gain = K * (target - level)`, clipped to +/-3 dB, with raised-cosine ramps in the gaps. Gaps and breaths stay at 0 dB. Louder-than-target chunks are only turned down.

Outputs: the WAV (24-bit), `<name>.gains.csv` (per-chunk gain table) and `<name>.report.json` (spread before/after, true peak).

```bash
python3 vocal_cleanup.py voice.wav -o clean.wav --hpf 80 --auto-notch --k 0.7
```

Use your ears. If the loudness spread lives inside syllables, that is the performance, and riding will not help.
