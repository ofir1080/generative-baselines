"""Mean L2 norm of the images in a folder.

Each image is read as RGB with values in [0, 1] and flattened to one vector;
its norm is sqrt(sum of squared values). The norm grows with the number of
pixels, so the per-pixel RMS (norm / sqrt(number of values)) is printed too.

With --size, images are center-cropped to a square and resized to size x size
first, so images of different sizes are comparable.

Usage:
    python image_mean_norm.py --image_dir outputs/sdxl
    python image_mean_norm.py --image_dir /home/ofir_abramovich/datasets/Aesthetic-4K/eval/size_4096/images --size 1024
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load(path: Path, size) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if size is not None:
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        im = im.resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.float64) / 255.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=Path, default='outputs/qwen_image')
    parser.add_argument("--size", type=int, default=None, help="Optional: center-crop and resize to size x size")
    args = parser.parse_args()

    paths = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in EXTS)
    if not paths:
        raise FileNotFoundError(f"No images in {args.image_dir}")

    norms, rms = [], []
    for p in paths:
        x = load(p, args.size)
        n = np.linalg.norm(x)
        norms.append(n)
        rms.append(n / np.sqrt(x.size))
    norms, rms = np.array(norms), np.array(rms)

    print(f"{len(paths)} images in {args.image_dir}" + (f", resized to {args.size}x{args.size}" if args.size else ""))
    print(f"L2 norm:       mean {norms.mean():.4f}  std {norms.std():.4f}  min {norms.min():.4f}  max {norms.max():.4f}")
    print(f"per-pixel RMS: mean {rms.mean():.4f}  std {rms.std():.4f}  min {rms.min():.4f}  max {rms.max():.4f}")


if __name__ == "__main__":
    main()
