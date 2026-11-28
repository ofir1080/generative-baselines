"""Per-step phase jitter of the Kimodo latent, for the runs written by kimodo_x0_norm.py.

    J_phi(t) = Std_k [ sum_c wrap( phi_{t-1}(k, c) - phi_t(k, c) ) ]

phi_t(k, c) is the phase of the real FFT over time (frames) of the latent z_t, at frequency bin k and
feature channel c. Bins k = 0 (DC) and k = L/2 (Nyquist, L even) are real, so their phase is only 0 or pi;
they are left out of the std by default (--keep_real_bins keeps them).

The runs did not save z_t, only x0_hat per step (x0_pred/<i:04d>.pt). Kimodo samples with deterministic
DDIM (eta = 0), so z_t is rebuilt exactly from z_T (make_noise, same seed / reference / lambda) and x0_hat:
    eps = (z_t - sqrt(abar_t) x0_hat) / sqrt(1 - abar_t),   z_{t-1} = sqrt(abar_{t-1}) x0_hat + sqrt(1 - abar_{t-1}) eps
and is checked against the saved ||z_t|| (norms.npz: xt_norm).

Writes <run>/phase_jitter.npz (J: (P, B, steps)) for each run and the lambda-sweep figure.

    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 ~/miniconda3/envs/kimodo/bin/python kimodo_phase_jitter.py
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from kimodo_x0_norm import compare_lambdas
from run_kimodo import DEFAULT_MODEL, load_ref, make_noise


def default_runs() -> list[tuple[float, Path]]:
    o = Path("outputs")
    return ([(0.0, o / "kimodo_x0_norm_all")]
            + [(k / 9, o / f"kimodo_x0_norm_ref_phase_lam9_{k}") for k in range(1, 9)]
            + [(1.0, o / "kimodo_x0_norm_ref_phase_all")])


def wrap(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


def phase_jitter(traj: torch.Tensor, keep_real_bins: bool) -> torch.Tensor:
    """traj (S+1, B, L, D), z_T first -> J (B, S): std over k of sum_c wrap(phi_{t-1} - phi_t)."""
    phi = torch.angle(torch.fft.rfft(traj, dim=-2))  # (S+1, B, K, D)
    dphi = wrap(phi[1:] - phi[:-1]).abs().sum(-1)  # (S, B, K): later step minus earlier step, summed over channels
    if not keep_real_bins:
        length = traj.shape[-2]
        dphi = dphi[..., 1: -1 if length % 2 == 0 else None]
    return dphi.std(-1).T  # (B, S); torch.std is the unbiased (n - 1) std


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("outputs/kimodo_phase_jitter_lambda_sweep.png"))
    parser.add_argument("--keep_real_bins", action="store_true", help="Keep the DC (and Nyquist) bins in the std")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plot_only", action="store_true")
    args = parser.parse_args()
    runs = default_runs()
    fname = "phase_jitter_allbins.npz" if args.keep_real_bins else "phase_jitter.npz"

    if not args.plot_only:
        from kimodo import load_model

        model = load_model(DEFAULT_MODEL, device=args.device, default_family="Kimodo")
        diff = model.diffusion
        for lam, run in runs:
            meta = json.loads((run / "metadata.json").read_text())
            a = meta["args"]
            steps = int(a["steps"])
            diff.calc_diffusion_vars(diff.space_timesteps(torch.tensor(steps))[0])
            abar = diff.alphas_cumprod[:steps].double().cpu()
            abar_prev = diff.alphas_cumprod_prev[:steps].double().cpu()
            ref_dir = None if a["ref_dir"] in (None, "None") else Path(a["ref_dir"])
            saved = np.load(run / "norms.npz")
            js, worst = [], 0.0
            for s in meta["samples"]:
                idx = s["index"]
                ref = load_ref(model, ref_dir, idx) if ref_dir is not None else None
                z = make_noise(model, int(a["num_samples"]), s["frames"], s["seed"], ref,
                               float(a["phase_lambda"])).double().cpu()
                x0 = torch.load(run / "x0_pred" / f"{idx:04d}.pt", weights_only=True).double()  # (S, B, L, D)
                traj = [z]
                for j in range(steps):
                    t = steps - 1 - j
                    eps = (z - abar[t].sqrt() * x0[j]) / (1 - abar[t]).sqrt()
                    z = abar_prev[t].sqrt() * x0[j] + (1 - abar_prev[t]).sqrt() * eps
                    traj.append(z)
                traj = torch.stack(traj)  # (S+1, B, L, D)
                rebuilt = traj.flatten(2).norm(dim=-1).T.numpy()  # (B, S+1)
                worst = max(worst, float(np.abs(rebuilt / saved["xt_norm"][idx] - 1).max()))
                js.append(phase_jitter(traj, args.keep_real_bins).numpy())
            J = np.stack(js)  # (P, B, S)
            np.savez(run / fname, J=J, prompts=saved["prompts"], frames=saved["frames"],
                     feature_dim=saved["feature_dim"], phase_lambda=lam, keep_real_bins=args.keep_real_bins)
            m = J.reshape(-1, steps).mean(0)
            print(f"lambda={lam:.3f}: max rel. err of rebuilt ||z_t|| = {worst:.1e}; "
                  f"mean J: step1={m[0]:.2f} step10={m[9]:.2f} step50={m[49]:.2f} last={m[-1]:.2f}", flush=True)

    compare_lambdas(runs, args.out, key="J", ylabel=r"$J_\phi$", fname=fname, noise_line=False,
                    log_x=False, log_y=True)


if __name__ == "__main__":
    main()
