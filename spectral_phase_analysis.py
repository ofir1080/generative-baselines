"""Analyze phase-structured initialization and spectral denoising trajectories.

Requires: torch, numpy, matplotlib (plots only).

Conventions:
  * Input tensors are real-valued, with any number of leading batch/channel axes.
  * ``dims`` indicates the Fourier axes, e.g. (-1,) for a time series,
    (-2,) for motion [batch, frames, channels], or (-2, -1) for images.
  * A denoising trajectory ``states`` has shape [S+1, B, ...], starting
    at z_T and ending at z_0; Fourier axes are relative to this tensor.
  * Per-example energy is the sum of squares over every axis after batch.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch


def _self_conjugate_mask(x: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    """Mask Fourier bins that must be real for a real-valued spatial signal."""
    mask = torch.ones(x.shape, dtype=torch.bool, device=x.device)
    for dim in dims:
        dim = dim % x.ndim
        n = x.shape[dim]
        index = torch.arange(n, device=x.device)
        select = index == 0
        if n % 2 == 0:
            select = select | (index == n // 2)
        shape = [1] * x.ndim
        shape[dim] = n
        mask = mask & select.reshape(shape)
    return mask


def structured_phase_init(
    noise: torch.Tensor,
    reference: torch.Tensor,
    lam: float,
    dims: tuple[int, ...] = (-1,),
) -> torch.Tensor:
    """Keep noise FFT magnitudes; interpolate its phases toward reference.

    DC and other self-conjugate FFT bins are kept unchanged: their phase can
    only be 0 or pi for a real signal, so it cannot be interpolated smoothly
    while retaining both real-valuedness and exactly constant magnitude.
    """
    if noise.shape != reference.shape:
        raise ValueError("noise and reference must have the same shape")
    if noise.is_complex() or reference.is_complex():
        raise ValueError("expected real-valued tensors")
    if not (0.0 <= lam <= 1.0):
        raise ValueError("lam must be in [0, 1]")

    dims = tuple(d % noise.ndim for d in dims)
    F = torch.fft.fftn(noise, dim=dims, norm="ortho")
    R = torch.fft.fftn(reference, dim=dims, norm="ortho")

    # The principal angle is the shortest signed phase displacement.
    dphi = torch.angle(R * F.conj())
    new_phase = torch.angle(F) + lam * dphi
    candidate = torch.polar(F.abs(), new_phase)

    # Preserve the real-valued signal constraint at self-conjugate bins.
    special = _self_conjugate_mask(noise, dims)
    F_modified = torch.where(special, F, candidate)
    out_complex = torch.fft.ifftn(F_modified, dim=dims, norm="ortho")
    out = out_complex.real
    return out


def trajectory_metrics(
    states: torch.Tensor,
    dims: tuple[int, ...] = (-1,),
    eps: float = 1e-10,
) -> dict[str, torch.Tensor]:
    """Exact Parseval energy ledger for steps [noise -> ... -> output].

    ``states``: [num_states, batch, ...], with >=2 states.
    Returned per-step values are [num_steps, batch]; energy [num_states,batch].
    All channel and signal dimensions are summed, never averaged.
    """
    if states.ndim < 3 or states.shape[0] < 2:
        raise ValueError("states must have shape [S+1, B, ...] with S >= 1")
    if states.is_complex():
        raise ValueError("states must be real")
    dims = tuple(d % states.ndim for d in dims)
    if 0 in dims or 1 in dims:
        raise ValueError("Fourier axes cannot be state or batch axes")

    Z = torch.fft.fftn(states, dim=dims, norm="ortho")
    current, nxt = Z[:-1], Z[1:]
    delta = nxt - current
    A = current.abs()

    # For zero bins the radial basis is arbitrary; choose phase 0.
    unit = torch.where(A > eps, current / A.clamp_min(eps),
                       torch.ones_like(current))
    local_delta = delta * unit.conj()
    r, q = local_delta.real, local_delta.imag

    reduce_dims = tuple(range(2, Z.ndim))
    energy = Z.abs().square().sum(dim=reduce_dims)
    signed_radial = (2.0 * A * r).sum(dim=reduce_dims)
    radial_update_sq = r.square().sum(dim=reduce_dims)
    tangential_update_sq = q.square().sum(dim=reduce_dims)
    update_sq = radial_update_sq + tangential_update_sq

    # A-weighted directional alignment in [-1,1], independent of update scale.
    weighted_dot = (A * r).sum(dim=reduce_dims)
    weighted_length = (A * delta.abs()).sum(dim=reduce_dims)
    radial_alignment = weighted_dot / weighted_length.clamp_min(eps)

    # Energy identity: E_{s+1}-E_s = 2 A r + (r^2+q^2) summed over bins.
    energy_change = energy[1:] - energy[:-1]
    residual = energy_change - signed_radial - update_sq

    return {
        "energy": energy,
        "energy_change": energy_change,
        "signed_radial": signed_radial,
        "radial_update_sq": radial_update_sq,
        "tangential_update_sq": tangential_update_sq,
        "update_sq": update_sq,
        "radial_alignment": radial_alignment,
        "cumulative_radial": signed_radial.sum(dim=0),
        "cumulative_update_sq": update_sq.sum(dim=0),
        "identity_residual": residual,
    }


def compare_lambdas(
    trajectories: Mapping[float, torch.Tensor],
    dims: tuple[int, ...] = (-1,),
) -> dict[float, dict[str, float]]:
    """Summarize trajectories collected using matched seeds and conditioning.

    trajectories[lam]: [num_states, batch, ...] from z_T^lam to z_0^lam.
    Requires a lam=0 baseline. Comparisons use latent-space energy.
    """
    if 0.0 not in trajectories:
        raise ValueError("Supply a lambda=0 trajectory as baseline")
    metrics = {lam: trajectory_metrics(states, dims=dims)
               for lam, states in trajectories.items()}
    base_energy = metrics[0.0]["energy"][-1].mean().item()
    base_radial = metrics[0.0]["cumulative_radial"].mean().item()
    base_update = metrics[0.0]["cumulative_update_sq"].mean().item()
    results = {}
    for lam, m in sorted(metrics.items()):
        mean_radial = m["cumulative_radial"].mean().item()
        mean_update = m["cumulative_update_sq"].mean().item()
        # Weighted mean per update: 0/0 when no updates handled by clamp.
        mean_alignment = m["radial_alignment"].mean().item()
        results[lam] = {
            "initial_energy": m["energy"][0].mean().item(),
            "final_energy": m["energy"][-1].mean().item(),
            "excess_final_energy": m["energy"][-1].mean().item() - base_energy,
            "cumulative_signed_radial": mean_radial,
            "cumulative_update_sq": mean_update,
            "excess_radial": mean_radial - base_radial,
            "excess_update_sq": mean_update - base_update,
            "mean_radial_alignment": mean_alignment,
            "max_identity_error": m["identity_residual"].abs().max().item(),
        }
    return results


def plot_lambda_comparison(summary: Mapping[float, dict[str, float]]) -> None:
    """Two separate figures: final energy and its exact decomposition."""
    import matplotlib.pyplot as plt

    lambdas = sorted(summary)
    excess = [summary[l]["excess_final_energy"] for l in lambdas]
    radial = [summary[l]["excess_radial"] for l in lambdas]
    update = [summary[l]["excess_update_sq"] for l in lambdas]

    plt.figure()
    plt.plot(lambdas, excess, "o-")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Phase interpolation strength λ")
    plt.ylabel("Excess final energy vs. λ=0")
    plt.tight_layout()

    plt.figure()
    plt.plot(lambdas, radial, "o-", label="Signed radial contribution")
    plt.plot(lambdas, update, "s-", label="Squared update contribution")
    plt.axhline(0, linestyle="--")
    plt.xlabel("Phase interpolation strength λ")
    plt.ylabel("Excess accumulated energy contribution")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(42)
    noise = torch.randn(4, 64, 3)       # [batch, frames, channels]
    reference = torch.randn_like(noise)
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        start = structured_phase_init(noise, reference, lam, dims=(-2,))
        # Demo only: substitute your real diffusion/flow sampler trajectory.
        target = (1.0 + lam) * torch.tanh(start)
        states = torch.stack([start + a * (target - start)
                              for a in torch.linspace(0, 1, 12)], dim=0)
        m = trajectory_metrics(states, dims=(-2,))
        assert torch.allclose(noise.square().sum((1, 2)),
                              start.square().sum((1, 2)), atol=1e-4, rtol=1e-5)
        assert m["identity_residual"].abs().max().item() < 2e-3
        print(f"lambda={lam:.2f}, initial energy={m['energy'][0].mean():.3f}, "
              f"final energy={m['energy'][-1].mean():.3f}")

    image_noise = torch.randn(2, 3, 16, 20)
    image_ref = torch.randn_like(image_noise)
    for lam in (0.0, 0.4, 1.0):
        modified = structured_phase_init(image_noise, image_ref, lam,
                                         dims=(-2, -1))
        assert torch.allclose(image_noise.square().sum((1, 2, 3)),
                              modified.square().sum((1, 2, 3)),
                              atol=1e-4, rtol=1e-5)
    print("All synthetic energy checks passed.")
