# stem-finish

Finishes a vocal stem for a mix (a stem, not a master).

- Plain gain to a LUFS target (default -18.0) with a true-peak ceiling (default -3 dBTP). No limiter or glue; if the ceiling would be broken, the gain is held back and the miss is reported.
- Tail: padded so the last 50 ms is -70 dBFS or lower, then a 10 ms fade. The first 5 ms is untouched.
- Exports 32-bit float and 24-bit WAVs, and a QC report: length, polarity, DC offset, clipping, null after gain, L/R correlation, mono fold-down, tail level, SHA-256.

```bash
python3 stem_finish.py vocal.wav -o out/stem --lufs -18 --tp -3
```
