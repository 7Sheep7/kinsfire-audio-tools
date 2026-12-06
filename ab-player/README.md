# ab-player

One self-contained HTML file for comparing two versions of a track on a phone.

- Each version's integrated loudness (LUFS) is measured. The louder one is turned down to match (never boosted). Gain is applied with the Web Audio API, which works on iPhone Safari.
- Tapping A or B keeps your playback position. A "Loudness matched" switch lets you hear the real volume difference.
- Blue circle and orange triangle labels, so it does not rely on color alone.
- The audio is embedded as MP3, so the page can be large. Use `--max-seconds` to embed only a section.

```bash
python3 ab_player.py --a "Original=original.wav" --b "New mix=new_mix.wav" -o player.html --title "Mix check"
```

Open `player.html` on the phone. Share it only with people you trust, since the audio is inside the file.
