"""How much do temporal FFT amplitude and phase vary across videos?

Same measure as amp_phase_variation.py, but the FFT runs over time only.

For each video (a folder of frames): grayscale, center-crop to 16:9, resize to
--width x --height, take the middle --frames frames, and run an FFT over time
for every pixel (norm="ortho"). That gives two vectors over all frequencies F
(frames x height x width): amplitude (raw, no log) and phase. Stacking them
gives an (N videos x F) matrix for each.

Variation ratio = (mean over F of the variance across videos) / (variance of all values)
    0: every video has the same vector
    1: the values vary across videos as much as they vary at all

Usage:
    python video_amp_phase_variation.py --video_dir ../datasets/DAVIS/DAVIS/JPEGImages/480p/
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from amp_phase_variation import report

EXTS = {".jpg", ".jpeg", ".png"}


def load_frame(path: Path, width: int, height: int) -> np.ndarray:
    """Grayscale, center-crop to width:height aspect, resize, values in [0, 1]."""
    im = Image.open(path).convert("L")
    w, h = im.size
    cw, ch = min(w, round(h * width / height)), min(h, round(w * height / width))
    left, top = (w - cw) // 2, (h - ch) // 2
    im = im.crop((left, top, left + cw, top + ch)).resize((width, height), Image.BICUBIC)
    return np.asarray(im, dtype=np.float64) / 255.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", type=Path, required=True, help="One sub-folder of frames per video")
    parser.add_argument("--frames", type=int, default=32, help="Middle window length (frames)")
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=90)
    args = parser.parse_args()

    videos = sorted(d for d in args.video_dir.iterdir() if d.is_dir())
    amps, phases, skipped = [], [], 0
    for v in videos:
        frames = sorted(p for p in v.iterdir() if p.suffix.lower() in EXTS)
        if len(frames) < args.frames:
            skipped += 1
            continue
        start = (len(frames) - args.frames) // 2
        clip = np.stack([load_frame(p, args.width, args.height) for p in frames[start : start + args.frames]])
        f = np.fft.fft(clip, axis=0, norm="ortho").flatten()  # FFT over time, per pixel
        amps.append(np.abs(f))
        phases.append(np.angle(f))
    amps, phases = np.stack(amps), np.stack(phases)  # (N, F)

    print(f"{len(videos)} videos, {len(amps)} used ({skipped} shorter than {args.frames} frames), "
          f"F = {amps.shape[1]} frequencies ({args.frames} frames x {args.height} x {args.width} pixels)\n")
    print(f"{'':10s} {'var across':>12s} {'var total':>12s} {'ratio':>10s}")
    report("amplitude", amps)
    report("phase", phases)


if __name__ == "__main__":
    main()
