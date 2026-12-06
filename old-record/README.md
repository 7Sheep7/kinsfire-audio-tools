# old-record

Gives new audio the sound of an old 78-rpm disc, fully synthetic.

- Vocal chain: soft leveler, small synthetic room, 300-3500 Hz band with a horn bump, mild tanh saturation, gentle wow and flutter.
- Surface bed: fresh random hiss, a once-per-turn swish (78 rpm), low rumble, ticks and pops. Optional lead-in of surface only.
- It never uses an old recording, or noise lifted from one. The source is never overwritten; a `.json` of the settings is written next to the output.
- Presets: `light` (take already has some period character) and `heavy` (clean modern take). Use a dry vocal stem if you can.
- Output: 48 kHz stereo 16-bit WAV. Other sample rates are resampled with `soxr`.

```bash
python3 age_record.py voice.wav -o aged.wav --mode both --preset heavy --lead-in 2.0
python3 age_record.py voice.wav -o surface_only.wav --mode surface --surface leadin
```
