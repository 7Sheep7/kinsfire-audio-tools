# reel-builder

Builds a 1080x1920, 24 fps promo reel from an audio master.

- Window start and length are snapped to whole video frames. Length must be 9-12 s (never over 15).
- Audio is only cut and given raised-cosine fades (default 0.10 s in, 0.32 s out). No gain, EQ, limiter or resampling.
- Proof: it compares the samples between the fades with the master (expects 0 unequal), encodes AAC-LC 320k once, decodes it and checks the correlation (expects 0.999 or more).
- Master SHA-256 is checked before and after. Refuses to overwrite an existing output.
- Text: hook (auto-fit, balanced lines, fades in and out), footer, and an end card for the last 2 s. Background is a still image (cover-cropped) or a dark gradient.
- Writes `<name>.json` (hashes, sample range, checks) and `<name> - mockup.png`.

```bash
python3 make_reel.py master.wav --start 12.0 --duration 10 \
  --hook "Your hook goes here" --footer "Artist - Title" \
  --end-lines "Out now" "Link in bio" -o out/reel.mp4 [--image still.jpg] [--font MyFont-Bold.ttf]
```
