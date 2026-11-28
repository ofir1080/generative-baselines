"""Per-frequency-bin FFT statistics over an image set.

Each image is center-cropped to a square, resized to --size x --size, and
transformed with a 2D FFT per RGB channel (pixel values in [0, 1]). For every
frequency bin we compute, across the dataset:
    amplitude |F|: mean and std
    phase angle(F) in (-pi, pi]: mean and std (plain arithmetic, as asked)
    phase, circular: mean direction and circular std sqrt(-2 ln R)

Phase wraps around, so the arithmetic mean/std is usually close to that of a
uniform distribution (mean ~0, std ~pi/sqrt(3) = 1.81); the circular stats are
the meaningful ones for phase.

Prints, for each statistic and channel, its min / mean / max over the frequency
bins. With --out, the full per-bin arrays are also saved to an .npz, in standard
FFT order (DC at [0, 0]), shape (3, size, size).

Usage:
    python fft_stats.py --image_dir /home/ofir_abramovich/datasets/Aesthetic-4K/eval/size_4096/images
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def load_square(path: Path, size: int) -> np.ndarray:
    """Center-crop to a square, resize to size x size, return float64 (3, size, size) in [0, 1]."""
    im = Image.open(path)
    im.draft("RGB", (size, size))  # fast JPEG downscale by a power of 2, never below `size`
    im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.float64).transpose(2, 0, 1) / 255.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="Optionally save the per-bin arrays to this .npz")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    paths = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in EXTS)
    if not paths:
        raise FileNotFoundError(f"No images in {args.image_dir}")
    dev = torch.device(args.device)
    shape = (3, args.size, args.size)

    # Running sums in float64; std = sqrt(E[x^2] - E[x]^2).
    amp_sum = torch.zeros(shape, dtype=torch.float64, device=dev)
    amp_sq = torch.zeros_like(amp_sum)
    ph_sum = torch.zeros_like(amp_sum)
    ph_sq = torch.zeros_like(amp_sum)
    unit_sum = torch.zeros(shape, dtype=torch.complex128, device=dev)  # sum of e^{i*phase}

    for k, path in enumerate(paths):
        x = torch.from_numpy(load_square(path, args.size)).to(dev)
        f = torch.fft.fft2(x)
        amp, ph = f.abs(), torch.angle(f)
        amp_sum += amp
        amp_sq += amp**2
        ph_sum += ph
        ph_sq += ph**2
        unit_sum += torch.polar(torch.ones_like(ph), ph)
        if (k + 1) % 20 == 0 or k + 1 == len(paths):
            print(f"[{k + 1}/{len(paths)}] {path.name}", flush=True)

    n = len(paths)
    amp_mean = amp_sum / n
    amp_std = (amp_sq / n - amp_mean**2).clamp_min(0).sqrt()
    ph_mean = ph_sum / n
    ph_std = (ph_sq / n - ph_mean**2).clamp_min(0).sqrt()
    resultant = unit_sum / n
    R = resultant.abs().clamp(1e-12, 1.0)  # mean resultant length: 1 = aligned, 0 = uniform
    ph_circ_mean = torch.angle(resultant)
    ph_circ_std = (-2 * R.log()).sqrt()

    out = {
        "amp_mean": amp_mean, "amp_std": amp_std,
        "phase_mean": ph_mean, "phase_std": ph_std,
        "phase_circ_mean": ph_circ_mean, "phase_circ_std": ph_circ_std, "phase_resultant_length": R,
    }
    out = {k: v.cpu().numpy().astype(np.float32) for k, v in out.items()}
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, **out, n_images=n, size=args.size, files=np.array([p.name for p in paths]))
        print(f"Saved {args.out}")

    print(f"\n{n} images, {args.size}x{args.size}. Per statistic: min / mean / max over frequency bins")
    print(f"{'statistic':24s} {'channel':>7s} {'min':>11s} {'mean':>11s} {'max':>11s}")
    for name, v in out.items():
        for c, ch in enumerate(["R", "G", "B", "all"]):
            x = v if ch == "all" else v[c]
            print(f"{name:24s} {ch:>7s} {x.min():11.4g} {x.mean():11.4g} {x.max():11.4g}")


if __name__ == "__main__":
    main()
