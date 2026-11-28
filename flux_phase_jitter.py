"""Per-step phase jitter of an image-model latent (FLUX.1-dev by default; also Qwen-Image): plain noise (z_T) vs reference-phase noise (z*_T).

    J_phi(t) = Std_k [ sum_c | wrap( phi_{t-1}(k, c) - phi_t(k, c) ) | ]

Same measure as kimodo_phase_jitter.py, with the FFT taken the way run_flux.py swaps the phase:
phi_t(k, c) is the phase of the 2D real FFT over (height, width) of latent channel c (16 channels,
128 x 128 at 1024 px); k runs over the 2D frequency bins. The four purely real bins ((0, 0), (0, W/2),
(H/2, 0), (H/2, W/2)) are left out of the std (--keep_real_bins keeps them).

Uses the trajectories run_flux.py saved with --save_latents (<run>/latents/<i:04d>.pt, (S+1, B, 16, H, W),
x_T first, stored in bf16), for the prompts present in both runs. Writes <run>/phase_jitter.npz and the figure.

    ~/miniconda3/envs/kimodo/bin/python flux_phase_jitter.py
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from kimodo_x0_norm import compare_mean


def wrap(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


def phase_jitter_2d(traj: torch.Tensor, keep_real_bins: bool) -> torch.Tensor:
    """traj (S+1, B, C, H, W), x_T first -> J (B, S)."""
    h, w = traj.shape[-2:]
    phi = torch.angle(torch.fft.rfft2(traj, dim=(-2, -1)))  # (S+1, B, C, H, W//2+1)
    dphi = wrap(phi[1:] - phi[:-1]).abs().sum(2)  # (S, B, H, W//2+1): |phase step| summed over channels
    keep = torch.ones(h, w // 2 + 1, dtype=torch.bool)
    if not keep_real_bins:
        rows = [0] + ([h // 2] if h % 2 == 0 else [])
        cols = [0] + ([w // 2] if w % 2 == 0 else [])
        for r in rows:
            for c in cols:
                keep[r, c] = False
    return dphi[..., keep].std(-1).T  # (B, S); unbiased std over the kept bins


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plain", type=Path, default=Path("outputs/flux"))
    parser.add_argument("--ref_phase", type=Path, default=Path("outputs/flux_ref_phase"))
    parser.add_argument("--out", type=Path, default=Path("outputs/flux_phase_jitter.png"))
    parser.add_argument("--keep_real_bins", action="store_true")
    parser.add_argument("--plot_only", action="store_true")
    args = parser.parse_args()
    runs = (args.plain, args.ref_phase)

    if not args.plot_only:
        names = sorted(set.intersection(*({p.name for p in (r / "latents").glob("*.pt")} for r in runs)))
        if not names:
            raise FileNotFoundError("no prompt has a saved trajectory in both runs")
        for run in runs:
            samples = {s["index"]: s for s in json.loads((run / "metadata.json").read_text())["samples"]}
            js, prompts = [], []
            for n in names:
                traj = torch.load(run / "latents" / n, map_location="cpu", weights_only=True).float()
                js.append(phase_jitter_2d(traj, args.keep_real_bins).numpy())
                prompts.append(samples[int(Path(n).stem)]["prompt"])
            J = np.stack(js)  # (P, B, S)
            np.savez(run / "phase_jitter.npz", J=J, prompts=np.array(prompts), frames=np.zeros(len(names)),
                     feature_dim=traj.shape[2], keep_real_bins=args.keep_real_bins)
            m = J.reshape(-1, J.shape[-1]).mean(0)
            s = J.shape[-1]
            marks = sorted({1, s // 5, s // 2, (4 * s) // 5, s})
            print(f"{run}: {len(names)} prompts, {s} steps; mean J: "
                  + " ".join(f"step{k}={m[k - 1]:.2f}" for k in marks), flush=True)

    compare_mean(args.plain, args.ref_phase, args.out, key="J", ylabel=r"$J_\phi$", log_x=False, log_y=True,
                 fname="phase_jitter.npz", noise_line=False)


if __name__ == "__main__":
    main()
