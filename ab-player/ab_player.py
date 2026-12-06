#!/usr/bin/env python3
"""Build ONE self-contained HTML page that A/B-compares audio versions on a phone.

* Loudness-matched: each version's integrated LUFS is measured and a gain is applied
  in the browser (Web Audio GainNode, which works on iPhone Safari; <audio>.volume does not).
* Switching keeps the playback position, so you hear the same moment in A and B.
* Colorblind-safe palette (Okabe-Ito blue/orange) plus letter and shape labels.
* Inputs are never modified; they are only read and encoded to MP3 inside the page.

  python3 ab_player.py --a "Original=orig.wav" --b "New mix=new.wav" -o player.html
"""
import argparse
import base64
import hashlib
import html
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

TEMPLATE = Path(__file__).with_name("player_template.html")


def lufs(path: Path) -> float:
    y, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return float(pyln.Meter(sr).integrated_loudness(y))


def to_mp3(path: Path, kbps: int, max_seconds: float | None) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "x.mp3"
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vn"]
        if max_seconds:
            cmd += ["-t", str(max_seconds)]
        cmd += ["-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", f"{kbps}k", str(out)]
        subprocess.run(cmd, check=True)
        return out.read_bytes()


def parse(spec: str) -> tuple[str, Path]:
    label, _, p = spec.partition("=")
    if not p:
        sys.exit(f"Use LABEL=FILE, got: {spec}")
    return label.strip(), Path(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help='Version A as "Label=file"')
    ap.add_argument("--b", required=True, help='Version B as "Label=file"')
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--kbps", type=int, default=256, help="MP3 bitrate inside the page")
    ap.add_argument("--max-seconds", type=float, default=None, help="Optional: only embed the first N seconds")
    ap.add_argument("--title", default="A/B listening player")
    a = ap.parse_args()

    items = []
    for key, spec in (("A", a.a), ("B", a.b)):
        label, path = parse(spec)
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        l = lufs(path)
        mp3 = to_mp3(path, a.kbps, a.max_seconds)
        if hashlib.sha256(path.read_bytes()).hexdigest() != before:
            sys.exit("source changed while reading; aborting")
        items.append(dict(key=key, label=label, lufs=round(l, 2), sha256=hashlib.sha256(mp3).hexdigest(), b64=base64.b64encode(mp3).decode()))
    if items[0]["sha256"] == items[1]["sha256"]:
        print("warning: A and B encode to identical audio", file=sys.stderr)

    target = min(i["lufs"] for i in items)  # turn the louder one down; never boost
    for i in items:
        i["gain_db"] = round(target - i["lufs"], 2)
    meta = [{k: v for k, v in i.items() if k != "b64"} for i in items]

    page = TEMPLATE.read_text()
    page = page.replace("__TITLE__", html.escape(a.title))
    page = page.replace("__TRACKS__", json.dumps(items))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(page)
    print(json.dumps(meta, indent=2))
    print(f"wrote {a.output.name} ({a.output.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
