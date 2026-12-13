"""Wan2.2-T2V-A14B with reference-phase control (see common.py and video_common.py).

40 steps (as outputs/wan22), CFG 4 for the high-noise expert and 3 for the low-noise one, 480x832, 81 frames at 16
fps. Grid: the normalized video latent (16, T', H/8, W/8), T' = (num_frames - 1) / 4 + 1. The VAE runs in fp32.
Phase FFTs over --phase_dims (default thw, the 3D (T', H', W') FFT). References: outputs/wan22/<R:04d>_0.mp4 (the
root run_wan22.py on plain noise, same seeds, so --lambda 0 reproduces them).

Wan2.2 samples with UniPC (multistep, order 2, with a corrector). In inject mode the state after the injection step
is set to (1 - s') x0' + s' eps exactly and UniPC's history is cleared, so it restarts at first order (see
common.patch_scheduler). The two experts switch at t = 875 (boundary_ratio 0.875).

Usage:
    # prompt 3 with the layout and motion of reference 7, prompt's colours (inject at sigma 0.9)
    python advanced_baselines/run_wan22.py --prompt 3 --ref_id 7 --sigma 0.9 --lambda 1 --chroma_direct
    # per-frame spatial phase only
    python advanced_baselines/run_wan22.py --prompt 3 --ref_id 7 --sigma 0.9 --phase_dims hw
    # half-way phase swap into the starting noise (no --sigma); --lambda 0 is the plain-noise baseline
    python advanced_baselines/run_wan22.py --prompt 3 --ref_id 7 --lambda 0.5
    # also record the spatial spectrum (2D FFT per latent frame, frames averaged) of z_t at every step -> <out_dir>/spectrum/<name>.{npz,png,pdf}
    python advanced_baselines/run_wan22.py --prompt 3 --ref_id 7 --sigma 0.9 --chroma_direct --spectrum
    # mean spatial spectrum over saved trajectories (no model; CPU) -> outputs/wan22_spectrum/mean_spectrum.*
    python advanced_baselines/run_wan22.py --spectrum_from_latents outputs/wan22/latents
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import cpu_randn, main  # noqa: E402
from spectrum import add_spectrum_args, offline_cli, with_spectrum  # noqa: E402
from video_common import VideoModel, add_video_args, check_frames  # noqa: E402


@with_spectrum
class Wan22(VideoModel):
    """Wan2.2-T2V-A14B with reference-phase control."""

    name = "wan22"
    model_id = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    ref_dir = "outputs/wan22"
    steps = 40
    guidance = 4.0
    height, width = 480, 832

    @classmethod
    def add_args(cls, parser):
        add_video_args(parser, num_frames=81, fps=16)
        add_spectrum_args(parser)
        parser.add_argument("--guidance_2", type=float, default=3.0, help="CFG of the low-noise expert (default 3)")
        parser.add_argument("--negative_prompt", default=None, help="Default: the pipeline's")

    def __init__(self, args, device):
        check_frames(args, 4, 16)
        super().__init__(args, device)
        from diffusers import AutoencoderKLWan, WanPipeline
        vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16)
        self._offload(pipe)
        self.pipe, self.scheduler, self.vae = pipe, pipe.scheduler, pipe.vae
        cfg = vae.config
        self.lat_mean = torch.tensor(cfg.latents_mean).view(1, -1, 1, 1, 1).float()
        self.lat_std = torch.tensor(cfg.latents_std).view(1, -1, 1, 1, 1).float()
        self.shape = (cfg.z_dim, (args.num_frames - 1) // pipe.vae_scale_factor_temporal + 1,
                      args.height // pipe.vae_scale_factor_spatial, args.width // pipe.vae_scale_factor_spatial)
        self.extra_metadata["guidance_2"] = args.guidance_2

    def noise_grid(self, seed, batch):
        return cpu_randn((batch, *self.shape), seed)

    def to_grid(self, t):  # the pipeline's latents are the grid
        return t

    def from_grid(self, g):
        return g

    def encode(self, px):  # posterior mean, normalized as the pipeline's latents
        dev = self.exec_device
        lat = self.vae.encode(px.to(dev, self.vae.dtype)).latent_dist.mode().float()
        return (lat - self.lat_mean.to(dev)) / self.lat_std.to(dev)

    def decode(self, g):
        dev = self.exec_device
        lat = g.float().to(dev) * self.lat_std.to(dev) + self.lat_mean.to(dev)
        return self.vae.decode(lat.to(self.vae.dtype)).sample

    def generate(self, prompt, start):
        a = self.args
        return self.pipe(prompt=prompt, negative_prompt=a.negative_prompt, height=a.height, width=a.width,
                         num_frames=a.num_frames, num_inference_steps=a.steps, guidance_scale=a.guidance,
                         guidance_scale_2=a.guidance_2, latents=start.to(self.device, torch.float32),
                         output_type="np").frames


if __name__ == "__main__":
    if offline_cli():  # --spectrum_from_latents / --replot_spectrum: no model needed
        sys.exit(0)
    main(Wan22)
