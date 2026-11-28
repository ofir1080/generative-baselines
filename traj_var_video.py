"""Total variation of the temporal Fourier amplitude and phase trajectories of video latents.

Same measure as traj_var.py, but for the video latents saved by run_wan22.py /
run_ltx25.py --save_latents: shape (T, B, C, T', H, W), where T = steps + 1 and
T' is the latent time axis.

The FFT runs over T' only, separately for every channel and spatial position,
the same transform run_wan22.py / run_ltx25.py use to swap phase. For the first
sample of each file:
    amplitude[t] = || mean_C |F_T'(latents[t])| ||_2
    phase[t]     = || mean_C angle(F_T'(latents[t])) ||_2
with the norm over (frequency, H, W). The curves are averaged over all
files, and the variation of the mean curve f is sum_t |f[t+1] - f[t]|.

Usage:
    python traj_var_video.py --latent_dir outputs/wan22/latents
    python traj_var_video.py --latent_dir outputs/ltx25_ref_phase/latents --save outputs/ltx25_ref_phase/traj_var.npz
"""

import torch

import traj_var


def temporal_fft(latents: torch.Tensor) -> torch.Tensor:
    """(T, B, C, T', H, W) -> real FFT over T': (T, B, C, T'//2+1, H, W)."""
    if latents.ndim != 6:
        raise ValueError(f"Expected video latents (T, B, C, T', H, W), got shape {tuple(latents.shape)}")
    return torch.fft.rfft(latents.double(), dim=3, norm="ortho")


if __name__ == "__main__":
    traj_var.main(fft=temporal_fft, default_dir="outputs/ltx25/latents")
