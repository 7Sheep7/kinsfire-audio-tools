# gap-timing

Tightens timing by moving whole phrases, editing only the silences between them. No stretching, no pitch change, no gain: each phrase stays a sample-exact copy.

- Phrases are audio above -40 dBFS with gaps of 120 ms or more. The first phrase is the anchor and never moves.
- Cuts sit in quiet room tone (-45 dBFS or lower) with a 20 ms equal-power crossfade.
- A phrase within the tolerance (default 30 ms) of a grid point is left alone. If a gap has no room for the cut, the phrase is skipped and reported.
- Checks in the report: every phrase matches its source exactly, loudness within 0.2 LU, no bigger sample step than the input.

```bash
python3 gap_timing.py phrases.wav -o tight.wav --bpm 100 --subdiv 1 --tolerance-ms 30
```

Talk it over first: a loose feel can be the right feel.
