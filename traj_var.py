"""Total variation of the Fourier amplitude and phase trajectories of image latents.

Reads the intermediate latents saved by run_*.py --save_latents: one file per
prompt, <latent_dir>/<i:04d>.pt, shape (T, B, C, H, W), where T = steps + 1
(index 0 is x_T, index -1 is x_0) and C is the feature (channel) dim.

Each latent gets a 2D real FFT over (H, W), per channel, the same transform
run_*.py uses to swap phase. For the first sample of each file this gives two
length-T curves:
    amplitude[t] = || mean_C |F(latents[t])| ||_2
    phase[t]     = || mean_C angle(F(latents[t])) ||_2
with the norm over all remaining (frequency) dims. The curves are averaged over
all files, and the variation of the mean curve f is
sum_t |f[t+1] - f[t]|.

Usage:
    python traj_var.py --latent_dir outputs/sdxl/latents
    python traj_var.py --latent_dir outputs/sdxl_ref_phase/latents --save outputs/sdxl_ref_phase/traj_var.npz
"""

import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch


def traj_variation(f: np.ndarray) -> np.ndarray:
    """Total variation along the last axis: sum_t |f[t+1] - f[t]|."""
    return np.abs(np.diff(f, axis=-1)).sum(axis=-1)


def load_latents(path: Path) -> torch.Tensor:
    if path.suffix == ".npy":
        return torch.from_numpy(np.load(path))
    return torch.load(path, map_location="cpu")


def spatial_fft(latents: torch.Tensor) -> torch.Tensor:
    """(T, B, C, H, W) -> 2D real FFT over (H, W): (T, B, C, H, W//2+1)."""
    return torch.fft.rfft2(latents.double(), norm="ortho")


def fourier_trajectories(f: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Spectrum (T, B, C, ...) -> amplitude and phase curves of the first sample, each (T,).

    Mean over the feature dim C, then L2 norm over all remaining dims.
    """
    def curve(x: torch.Tensor) -> np.ndarray:
        return x[:, 0].mean(dim=1).flatten(start_dim=1).norm(dim=-1).numpy()

    return curve(f.abs()), curve(f.angle())


def report(name: str, traj: np.ndarray, tv: float) -> None:
    print(f"{name}:")
    print(f"  variation: {tv:.4f}")
    print(f"  start (x_T): {traj[0]:.4f}   end (x_0): {traj[-1]:.4f}")


def main(fft: Callable[[torch.Tensor], torch.Tensor] = spatial_fft, default_dir: str = "outputs/sdxl/latents"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent_dir", type=Path, default=Path(default_dir))
    parser.add_argument("--save", type=Path, default=None, help="Optional .npz with the mean trajectories and variations")
    args = parser.parse_args()

    paths = sorted(p for p in args.latent_dir.iterdir() if p.suffix in {".pt", ".npy"})
    if not paths:
        raise FileNotFoundError(f"No .pt/.npy files in {args.latent_dir}")

    amps, phases = [], []
    for p in paths:
        amp, phase = fourier_trajectories(fft(load_latents(p)))  # each (T,)
        amps.append(amp)
        phases.append(phase)

    lengths = {len(a) for a in amps}
    if len(lengths) != 1:
        raise ValueError(f"Trajectories have different lengths: {sorted(lengths)}")

    amp, phase = np.stack(amps).mean(axis=0), np.stack(phases).mean(axis=0)  # (T,)
    amp_tv, phase_tv = traj_variation(amp), traj_variation(phase)

    print(f"{len(paths)} files from {args.latent_dir}, T = {len(amp)}\n")
    report("amplitude", amp, amp_tv)
    report("phase", phase, phase_tv)

    if args.save:
        np.savez(
            args.save, files=np.array([p.name for p in paths]),
            amp_trajectory=amp, amp_variation=amp_tv,
            phase_trajectory=phase, phase_variation=phase_tv,
        )
        print(f"Saved to {args.save}")


if __name__ == "__main__":
    main()
