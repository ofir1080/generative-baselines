"""How much do FFT amplitude and phase vary across a dataset?

For each image: center-crop to a square, resize to --size, grayscale, 2D FFT.
That gives two vectors over all frequencies F: log-amplitude and phase.
Stacking them gives an (N images x F) matrix for each.

Variation ratio = (mean over F of the variance across images) / (variance of all values)
    0: every image has the same vector
    1: the values vary across images as much as they vary at all

Usage:
    python amp_phase_variation.py --image_dir /home/ofir_abramovich/datasets/Aesthetic-4K/eval/size_4096/images
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png"}


def load_gray(path: Path, size: int) -> np.ndarray:
    im = Image.open(path)
    im.draft("L", (size, size))  # fast JPEG downscale
    im = im.convert("L")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((size, size), Image.BICUBIC), dtype=np.float64) / 255.0


def report(name: str, x: np.ndarray) -> None:
    """x: (N images, F frequencies)."""
    print(">>>>", x.shape)
    var_across_images = x.var(axis=0).mean()
    var_total = x.var()
    print(f"{name:10s} {var_across_images:12.4f} {var_total:12.4f} {var_across_images / var_total:10.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=Path, default='/home/ofir_abramovich/datasets/Aesthetic-4K/eval/size_4096/images')
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()

    # Skip byte-identical duplicate files.
    paths, seen = [], set()
    for p in sorted(args.image_dir.iterdir()):
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if p.suffix.lower() in EXTS and h not in seen:
            seen.add(h)
            paths.append(p)

    amps, phases = [], []
    for p in paths:
        f = np.fft.fft2(load_gray(p, args.size), norm="ortho").flatten()
        amps.append(np.abs(f))
        phases.append(np.angle(f))
    amps, phases = np.stack(amps), np.stack(phases)  # (N, F)

    print(f"{len(paths)} images, F = {amps.shape[1]} frequencies ({args.size}x{args.size})\n")
    print(f"{'':10s} {'var across':>12s} {'var total':>12s} {'ratio':>10s}")
    report("amplitude", amps)
    report("phase", phases)


if __name__ == "__main__":
    main()
