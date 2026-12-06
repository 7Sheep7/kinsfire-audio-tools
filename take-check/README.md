# take-check

Measures vocal takes and ranks them. **Metrics only: it never changes audio, and it cannot hear.** Your ear decides.

Per take: sample rate and bit depth, dual-mono check, duration, room-tone level, integrated LUFS, sample peak, 4x true peak, clipped runs, sung phrases (room tone + 20 dB), pitch per phrase (median Hz, spread in cents, offset from A440), and timing against a BPM grid anchored on the first phrase. A peak above -0.3 dBFS is flagged "gain down first".

```bash
python3 take_check.py take1.wav take2.wav --bpm 100 --json report.json
```

Ranking order: timing, pitch spread, clipping, headroom, noise.
