"""Does phase vary more across images than amplitude? Two numerical tests.

Byte-identical duplicate files are dropped first (Aesthetic-4K eval has 195
files but only 169 unique images; duplicates would score a perfect 1).

Images are center-cropped to a square and resized to --size (same loader as
fft_stats.py), FFT per RGB channel, pixel values in [0, 1].

Test 1, pairwise similarity over all image pairs (both on a unitless scale):
    amplitude: Pearson correlation of log-amplitude spectra across all bins
    amplitude, 1/f removed: same, after subtracting each image's own radial
                            profile (mean log-amplitude at each |frequency|)
    phase: coherence = mean over bins of cos(phi_i - phi_j)
           (1 = identical phases, 0 = unrelated)

Test 2, swap and reconstruct (Oppenheim & Lim), scored by PSNR / SSIM vs the
original image i:
    mean amplitude + own phase     (mean over the other N-1 images)
    own amplitude + phase of j     (j = another image; also scored vs image j)
    own amplitude + random phase   (phase of white noise's FFT)
    baseline: image j itself       (an unrelated image)

Usage:
    python fft_variation.py --image_dir /home/ofir_abramovich/datasets/Aesthetic-4K/eval/size_4096/images
"""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity

from fft_stats import EXTS, load_square


def summarize(name: str, x: torch.Tensor) -> None:
    x = x.double().cpu()
    q = torch.quantile(x, torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))
    print(f"  {name:34s} {x.mean():8.4f} {x.std():8.4f} {q[0]:8.4f} {q[1]:8.4f} {q[2]:8.4f}")


def header() -> None:
    print(f"  {'':34s} {'mean':>8s} {'std':>8s} {'p5':>8s} {'median':>8s} {'p95':>8s}")


def pairwise_corr(x: torch.Tensor) -> torch.Tensor:
    """Pearson correlation between rows of x (N, D) -> (N, N)."""
    x = x - x.mean(1, keepdim=True)
    x = x / x.norm(dim=1, keepdim=True)
    return x @ x.T


def radial_index(size: int, device) -> tuple[torch.Tensor, int]:
    """Integer |frequency| per bin, in FFT order, flattened."""
    f = torch.fft.fftfreq(size, device=device) * size
    r = torch.sqrt(f[:, None] ** 2 + f[None, :] ** 2).round().long().flatten()
    return r, int(r.max()) + 1


def remove_radial_profile(log_amp: torch.Tensor, size: int) -> torch.Tensor:
    """Subtract each (image, channel) radial mean of log-amplitude. log_amp: (N, 3, S, S)."""
    n, c = log_amp.shape[:2]
    flat = log_amp.reshape(n * c, size * size)
    r, nr = radial_index(size, flat.device)
    sums = torch.zeros(n * c, nr, device=flat.device).index_add_(1, r, flat)
    counts = torch.bincount(r, minlength=nr).clamp_min(1)
    profile = sums / counts
    return (flat - profile[:, r]).reshape_as(log_amp)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0, help="For the random-phase reconstruction")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    paths = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in EXTS)
    unique = {}
    for p in paths:
        unique.setdefault(hashlib.md5(p.read_bytes()).hexdigest(), p)
    print(f"{len(paths)} files, {len(unique)} unique images (duplicates dropped)")
    paths = sorted(unique.values())
    dev = torch.device(args.device)
    with ThreadPoolExecutor(8) as pool:
        imgs = list(pool.map(lambda p: load_square(p, args.size), paths))
    x = torch.from_numpy(np.stack(imgs)).float().to(dev)  # (N, 3, S, S)
    n = x.shape[0]
    print(f"{n} images, {args.size}x{args.size}, RGB\n")

    f = torch.fft.fft2(x)
    amp = f.abs()
    unit = f / amp.clamp_min(1e-12)  # e^{i*phase}

    # ---- Test 1: pairwise similarity ------------------------------------------------
    iu = torch.triu_indices(n, n, offset=1, device=dev)
    log_amp = amp.clamp_min(1e-8).log()
    amp_sim = pairwise_corr(log_amp.reshape(n, -1))[iu[0], iu[1]]
    amp_sim_flat = pairwise_corr(remove_radial_profile(log_amp, args.size).reshape(n, -1))[iu[0], iu[1]]
    del log_amp
    u = unit.reshape(n, -1)
    phase_coh = ((u @ u.conj().T).real / u.shape[1])[iu[0], iu[1]]
    del u

    print(f"Test 1: pairwise similarity over {iu.shape[1]} image pairs (1 = same, 0 = unrelated)")
    header()
    summarize("amplitude (log-amp correlation)", amp_sim)
    summarize("amplitude, 1/f trend removed", amp_sim_flat)
    summarize("phase (coherence)", phase_coh)
    print(f"  pairs where amplitude sim > phase coherence: {(amp_sim > phase_coh).float().mean() * 100:.1f}%")
    print(f"  pairs where amplitude sim (1/f removed) > phase coherence: "
          f"{(amp_sim_flat > phase_coh).float().mean() * 100:.1f}%\n")

    # ---- Test 2: swap and reconstruct -----------------------------------------------
    amp_sum = amp.sum(0)
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    rows = {k: ([], []) for k in [
        "mean amp + own phase   vs i", "own amp + phase of j   vs i", "own amp + phase of j   vs j",
        "own amp + random phase vs i", "baseline: image j      vs i",
    ]}

    def score(key, a: torch.Tensor, b: torch.Tensor):
        a_np, b_np = a.clamp(0, 1).cpu().numpy(), b.cpu().numpy()
        mse = float(((a_np - b_np) ** 2).mean())
        rows[key][0].append(10 * np.log10(1.0 / max(mse, 1e-12)))
        rows[key][1].append(structural_similarity(a_np, b_np, channel_axis=0, data_range=1.0))

    for i in range(n):
        j = (i + 1) % n
        mean_amp = (amp_sum - amp[i]) / (n - 1)  # leave image i out
        noise = torch.randn(x.shape[1:], generator=g).to(dev)
        noise_unit = torch.fft.fft2(noise)
        noise_unit = noise_unit / noise_unit.abs().clamp_min(1e-12)

        rec_mean_amp = torch.fft.ifft2(mean_amp * unit[i]).real
        rec_other_phase = torch.fft.ifft2(amp[i] * unit[j]).real
        rec_rand_phase = torch.fft.ifft2(amp[i] * noise_unit).real

        score("mean amp + own phase   vs i", rec_mean_amp, x[i])
        score("own amp + phase of j   vs i", rec_other_phase, x[i])
        score("own amp + phase of j   vs j", rec_other_phase, x[j])
        score("own amp + random phase vs i", rec_rand_phase, x[i])
        score("baseline: image j      vs i", x[j], x[i])
        if (i + 1) % 50 == 0:
            print(f"  [{i + 1}/{n}] reconstructed", flush=True)

    print("\nTest 2: swap and reconstruct (higher = closer)")
    for metric, k in [("PSNR (dB)", 0), ("SSIM", 1)]:
        print(f" {metric}")
        header()
        for key, vals in rows.items():
            summarize(key, torch.tensor(vals[k]))


if __name__ == "__main__":
    main()
