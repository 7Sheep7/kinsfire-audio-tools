#!/usr/bin/env python3
"""Build a 9:16 (1080x1920) promo reel from an audio master and a still image or plain background.

What it guarantees
  * The music is only cut and faded. No gain, EQ, limiting or resampling of the middle.
  * It PROVES that: samples between the fades are compared to the master (0 unequal expected).
  * The master is read-only; its SHA-256 is checked before and after.
  * It refuses to overwrite any output.

  python3 make_reel.py master.wav --start 12.0 --duration 10 \
      --hook "Your hook text" --footer "Artist - Title" --end-lines "Out now" "Link in bio" \
      -o out/reel.mp4 [--image still.jpg] [--font /path/to/font.ttf]
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 24
SAFE_W = 760


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def font(path, size):
    for cand in [path, "DejaVuSerif-Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSerif-Bold.ttf"]:
        if cand:
            try:
                return ImageFont.truetype(str(cand), size)
            except OSError:
                pass
    return ImageFont.load_default(size)


def wrap_fit(draw, text, fpath, max_w, start=84, lines_max=3):
    """Balanced 2-3 line wrap, shrinking the font until the longest line fits max_w."""
    words = text.split()
    for size in range(start, 24, -2):
        f = font(fpath, size)
        for n in range(1, lines_max + 1):
            per = -(-len(words) // n)
            lines = [" ".join(words[i : i + per]) for i in range(0, len(words), per)]
            if max(draw.textlength(l, font=f) for l in lines) <= max_w:
                return lines, f
    return [text], font(fpath, 24)


def overlay(lines, f, y_center, band_h, alpha=150):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([0, y_center - band_h // 2, W, y_center + band_h // 2], fill=(0, 0, 0, alpha))
    lh = f.size * 1.25
    y = y_center - lh * len(lines) / 2
    for l in lines:
        d.text(((W - d.textlength(l, font=f)) / 2, y), l, font=f, fill=(250, 244, 226, 255))
        y += lh
    return im


def cut_with_fades(y, sr, start, dur, fade_in, fade_out):
    a, b = int(round(start * sr)), int(round((start + dur) * sr))
    seg = y[a:b].copy()
    n_in, n_out = int(fade_in * sr), int(fade_out * sr)
    g = np.ones(len(seg))
    g[:n_in] = 0.5 - 0.5 * np.cos(np.pi * np.arange(n_in) / n_in)
    g[len(seg) - n_out :] = 0.5 + 0.5 * np.cos(np.pi * np.arange(n_out) / n_out)
    out = seg * (g[:, None] if seg.ndim > 1 else g)
    mid = slice(n_in, len(seg) - n_out)
    unequal = int(np.count_nonzero(out[mid] != seg[mid]))
    return out, seg, unequal, (a, b)


def alpha_at(t, a0, a1, b0, b1):
    """Fade in a0..a1, hold, fade out b0..b1."""
    if t < a0 or t > b1:
        return 0.0
    if t < a1:
        return (t - a0) / (a1 - a0)
    if t > b0:
        return 1 - (t - b0) / (b1 - b0)
    return 1.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("master", type=Path)
    ap.add_argument("--start", type=float, required=True, help="Window start, seconds (snapped to a video frame)")
    ap.add_argument("--duration", type=float, default=10.0, help="9-12 s (max 15)")
    ap.add_argument("--hook", required=True)
    ap.add_argument("--footer", default="")
    ap.add_argument("--end-lines", nargs="*", default=["Out now", "Link in bio"])
    ap.add_argument("--image", type=Path, help="Still image, cover-cropped to 9:16. Default: dark gradient")
    ap.add_argument("--font", help="Path to a .ttf for all text")
    ap.add_argument("--fade-in", type=float, default=0.10)
    ap.add_argument("--fade-out", type=float, default=0.32)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--allow-short", action="store_true", help="Skip the 9-12 s guard (for tests)")
    a = ap.parse_args()

    if a.output.exists():
        sys.exit(f"refusing to overwrite {a.output.name}")
    if not a.allow_short and not (9 <= a.duration <= 12):
        sys.exit("duration must be 9-12 s (use --allow-short to bypass)")
    if a.duration > 15:
        sys.exit("duration must not exceed 15 s")

    h_before = sha(a.master)
    y, sr = sf.read(str(a.master), dtype="float64", always_2d=False)
    info = sf.info(str(a.master))
    nframes = int(round(a.duration * FPS))
    dur = nframes / FPS
    start = round(a.start * FPS) / FPS
    if (start + dur) * sr > len(y):
        sys.exit("window runs past the end of the master")
    faded, raw, unequal, (s0, s1) = cut_with_fades(y, sr, start, dur, a.fade_in, a.fade_out)

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        wav = td / "window.wav"
        sf.write(str(wav), faded, sr, subtype=info.subtype)
        m4a = td / "window.m4a"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", "320k", "-ar", "48000", str(m4a)], check=True)
        dec = td / "dec.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(m4a), "-ar", str(sr), str(dec)], check=True)
        d, _ = sf.read(str(dec), dtype="float64", always_2d=False)
        n = min(len(d), len(faded))
        # AAC adds a small encoder delay; search a few ms of lag
        best = max(
            (np.corrcoef((faded if faded.ndim == 1 else faded.mean(1))[: n - 4000], np.roll(d if d.ndim == 1 else d.mean(1), -lag)[: n - 4000])[0, 1], lag)
            for lag in range(0, 3000, 8)
        )
        corr, lag = float(best[0]), int(best[1])

        # Background
        if a.image:
            bg = Image.open(a.image).convert("RGB")
            s = max(W / bg.width, H / bg.height)
            bg = bg.resize((int(bg.width * s) + 1, int(bg.height * s) + 1))
            bg = bg.crop(((bg.width - W) // 2, (bg.height - H) // 2, (bg.width - W) // 2 + W, (bg.height - H) // 2 + H))
        else:
            col = np.linspace(0, 1, H)[:, None, None]
            arr = (np.array([18, 22, 40]) * (1 - col) + np.array([60, 40, 70]) * col) * np.ones((H, W, 3))
            bg = Image.fromarray(arr.astype("uint8"))
        bg = bg.convert("RGBA")

        meas = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        hook_lines, hf = wrap_fit(meas, a.hook, a.font, SAFE_W)
        hook_im = overlay(hook_lines, hf, 695, 400)
        foot_im = overlay([a.footer], font(a.font, 34), 1790, 90, alpha=0) if a.footer else None
        end_f = font(a.font, 64)
        end_im = overlay(a.end_lines, end_f, 1348, 220)

        vid = td / "video.mp4"
        enc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
             "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(vid)],
            stdin=subprocess.PIPE,
        )
        end_start = max(0.0, dur - 2.0)
        hook_out = max(0.8, end_start - 0.3)
        for i in range(nframes):
            t = i / FPS
            frame = bg.copy()
            for im, al in ((hook_im, alpha_at(t, 0.05, 0.35, hook_out - 0.4, hook_out)),
                           (foot_im, alpha_at(t, 0.05, 0.35, dur + 1, dur + 2) if foot_im else 0),
                           (end_im, alpha_at(t, end_start, end_start + 0.35, dur + 1, dur + 2))):
                if im is not None and al > 0:
                    layer = im.copy()
                    layer.putalpha(layer.getchannel("A").point(lambda v, al=al: int(v * al)))
                    frame = Image.alpha_composite(frame, layer)
            enc.stdin.write(frame.convert("RGB").tobytes())
        enc.stdin.close()
        if enc.wait() != 0:
            sys.exit("video encode failed")
        subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(vid), "-i", str(m4a), "-map", "0:v:0", "-map", "1:a:0",
                        "-c:v", "copy", "-c:a", "copy", "-t", f"{dur:.4f}", "-movflags", "+faststart", str(a.output)], check=True)
        mockup = a.output.with_name(a.output.stem + " - mockup.png")
        t_mock = min(dur - 2.5, 2.0)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t_mock:.2f}", "-i", str(a.output), "-frames:v", "1", str(mockup)], check=True)
        wav_hash, m4a_hash = sha(wav), sha(m4a)

    if sha(a.master) != h_before:
        sys.exit("master changed during the run; discard output")
    report = dict(
        master_sha256=h_before, window_start_s=start, duration_s=dur, frames=nframes, fps=FPS,
        sample_rate=sr, samples=[s0, s1], fade_in_s=a.fade_in, fade_out_s=a.fade_out,
        unequal_samples_between_fades=unequal, aac_vs_wav_correlation=round(corr, 5), aac_lag_samples=lag,
        faded_wav_sha256=wav_hash, m4a_sha256=m4a_hash, output=a.output.name, output_sha256=sha(a.output),
        checks_pass=bool(unequal == 0 and corr >= 0.999),
    )
    a.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
