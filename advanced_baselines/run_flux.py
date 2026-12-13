"""FLUX.1-dev / FLUX.2 [klein] 4B / FLUX 3 Image Klein with reference-phase control (see common.py).

--version 1 (default): FLUX.1-dev, 50 steps, guidance 3.5. Grid: (16, H/8, W/8).
--version 2: FLUX.2 [klein] 4B (distilled), 4 steps. Grid: the VAE's (32, H/8, W/8) layout of the batch-norm
             normalized latent the transformer samples in (2x2 patchified, (128, H/16, W/16)).
--version 3: FLUX 3 Image Klein (distilled, diffusers ModularPipeline), 16 steps, same VAE and grid as FLUX.2.
             Prompts are encoded as given (BFL's prompt upsampler is dropped).

With few steps (FLUX.2: 4) only a handful of noise levels exist; the injection happens at the first one <= --sigma,
and the log line says which.

Usage:
    # prompt 109 with the structure of reference 18, prompt's colours (inject at sigma 0.9)
    python advanced_baselines/run_flux.py --prompt 109 --ref_id 18 --sigma 0.9 --lambda 1 --chroma_direct
    # same with FLUX.3
    python advanced_baselines/run_flux.py --version 3 --prompt 109 --ref_id 18 --sigma 0.9 --lambda 1 --chroma_direct
    # half-way phase swap into the starting noise (no --sigma); --lambda 0 is the plain-noise baseline
    python advanced_baselines/run_flux.py --prompt 109 --ref_id 18 --lambda 0.5
    # also record the spectrum of z_t at every step -> <out_dir>/spectrum/<name>.{npz,png} (heatmaps)
    python advanced_baselines/run_flux.py --prompt 109 --ref_id 18 --sigma 0.9 --chroma_direct --spectrum
    # mean spectrum over saved trajectories (no model; CPU) -> outputs/flux_spectrum/mean_spectrum.{npz,png}
    python advanced_baselines/run_flux.py --spectrum_from_latents outputs/flux/latents
    # re-draw saved heatmaps (needs matplotlib; the qi env has none)
    python advanced_baselines/run_flux.py --replot_spectrum outputs/.../spectrum/*.npz
"""

import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (Model, cpu_randn, grid_to_tokens, main, pack2x2, patchify, tokens_to_grid, unpack2x2,  # noqa: E402
                    unpatchify)
from spectrum import add_spectrum_args, offline_cli, with_spectrum  # noqa: E402


def add_version(parser, choices, default):
    parser.add_argument("--version", choices=choices, default=default, help="Model version")


def add_common_args(parser, choices, default):
    add_version(parser, choices, default)
    add_spectrum_args(parser)


@with_spectrum
class Flux1(Model):
    """FLUX.1-dev with reference-phase control."""

    name = "flux1"
    model_id = "black-forest-labs/FLUX.1-dev"
    ref_dir = "outputs/flux"
    steps = 50
    guidance = 3.5

    @classmethod
    def add_args(cls, parser):
        add_common_args(parser, ["1", "2", "3"], "1")

    def __init__(self, args, device):
        super().__init__(args, device)
        from diffusers import FluxPipeline
        self.pipe = FluxPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.scheduler, self.vae = self.pipe.scheduler, self.pipe.vae
        self.h, self.w = args.height // 8, args.width // 8

    def noise_grid(self, seed, batch):
        return cpu_randn((batch, 16, self.h, self.w), seed)

    def to_grid(self, t):
        return unpack2x2(t, self.h, self.w)

    def from_grid(self, g):
        return pack2x2(g)

    def pil_to_pixels(self, image):
        return self.pipe.image_processor.preprocess(image.convert("RGB"), height=self.args.height, width=self.args.width)

    def encode(self, px):
        cfg = self.vae.config
        lat = self.vae.encode(px.to(self.device, self.vae.dtype)).latent_dist.mode()
        return ((lat - cfg.shift_factor) * cfg.scaling_factor).float()

    def decode(self, g):
        cfg = self.vae.config
        return self.vae.decode((g / cfg.scaling_factor + cfg.shift_factor).to(self.device, self.vae.dtype)).sample

    def generate(self, prompt, start):
        return self.pipe(prompt=prompt, height=self.args.height, width=self.args.width,
                         num_inference_steps=self.args.steps, guidance_scale=self.args.guidance,
                         max_sequence_length=512, latents=pack2x2(start).to(self.device, torch.bfloat16)).images

    @contextlib.contextmanager
    def skip_early_calls(self, sigma_start):
        """SDEdit overwrites the state at the first step landing on a level <= sigma_start, so the transformer calls up
        to and including that step are useless: return zeros for them (the scheduler patch discards the result)."""
        tr, calls = self.pipe.transformer, [0]
        orig = tr.forward

        def forward(*a, **kw):
            sig = self.scheduler.sigmas
            last = next(i for i in range(len(sig) - 1) if float(sig[i + 1]) <= sigma_start + 1e-6)
            if calls[0] <= last:
                calls[0] += 1
                return (torch.zeros_like(kw["hidden_states"]),)
            return orig(*a, **kw)

        tr.forward = forward
        try:
            yield
        finally:
            del tr.forward


class _Flux2VAE(Model):
    """FLUX.2 / FLUX.3 VAE and latent layout. Grid = unpatchify(normalized patchified latent), (B, 32, H/8, W/8)."""

    def _setup(self, pipe):
        self.pipe, self.scheduler, self.vae = pipe, pipe.scheduler, pipe.vae
        self.h, self.w = self.args.height // 16, self.args.width // 16  # token grid
        bn = self.vae.bn
        self.bn_mean = bn.running_mean.view(1, -1, 1, 1).float().to(self.device)
        self.bn_std = torch.sqrt(bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).float().to(self.device)

    def noise_grid(self, seed, batch):
        return unpatchify(cpu_randn((batch, 128, self.h, self.w), seed))

    def to_grid(self, t):  # (B, h*w, 128) raster tokens -> (B, 32, 2h, 2w)
        return unpatchify(tokens_to_grid(t, self.h, self.w))

    def from_grid(self, g):
        return grid_to_tokens(patchify(g))

    def pil_to_pixels(self, image):
        image = image.convert("RGB").resize((self.args.width, self.args.height), Image.BICUBIC)
        return torch.from_numpy(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None]

    def encode(self, px):
        lat = patchify(self.vae.encode(px.to(self.device, self.vae.dtype)).latent_dist.mode().float())
        return unpatchify((lat - self.bn_mean) / self.bn_std)

    def decode(self, g):
        lat = unpatchify(patchify(g.float().to(self.device)) * self.bn_std + self.bn_mean)
        return self.vae.decode(lat.to(self.vae.dtype)).sample


@with_spectrum
class Flux2(_Flux2VAE):
    """FLUX.2 [klein] 4B with reference-phase control."""

    name = "flux2_klein"
    model_id = "black-forest-labs/FLUX.2-klein-4B"
    ref_dir = "outputs/flux2_klein"
    steps = 4
    guidance = 1.0

    @classmethod
    def add_args(cls, parser):
        add_common_args(parser, ["1", "2", "3"], "1")

    def __init__(self, args, device):
        super().__init__(args, device)
        from diffusers import Flux2KleinPipeline
        pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(device)
        pipe.set_progress_bar_config(disable=True)
        self._setup(pipe)

    def generate(self, prompt, start):
        return self.pipe(prompt=prompt, height=self.args.height, width=self.args.width,
                         num_inference_steps=self.args.steps, guidance_scale=self.args.guidance,
                         max_sequence_length=512, latents=patchify(start).to(self.device, torch.bfloat16)).images


@with_spectrum
class Flux3(_Flux2VAE):
    """FLUX 3 Image Klein with reference-phase control."""

    name = "flux3_klein"
    model_id = "black-forest-labs/flux-3-image-klein"
    ref_dir = "outputs/flux3_klein"
    steps = 16
    guidance = None  # distilled: no CFG

    @classmethod
    def add_args(cls, parser):
        add_common_args(parser, ["1", "2", "3"], "1")

    def __init__(self, args, device):
        super().__init__(args, device)
        from diffusers import ModularPipeline
        pipe = ModularPipeline.from_pretrained(args.model)
        if "prompt_upsampler" in pipe.blocks.sub_blocks:
            blocks = pipe.blocks
            blocks.sub_blocks.pop("prompt_upsampler")  # encode the prompt as given
            pipe = blocks.init_pipeline(args.model)
        pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
        pipe.to(device)
        if args.guidance is not None:  # base model only
            pipe.guider = pipe.guider.new(guidance_scale=args.guidance)
        self._setup(pipe)

    def generate(self, prompt, start):
        return self.pipe(prompt=prompt, height=self.args.height, width=self.args.width,
                         num_inference_steps=self.args.steps, num_images_per_prompt=1,
                         latents=patchify(start).to(self.device, torch.bfloat16), output="images")


if __name__ == "__main__":
    if offline_cli():  # --spectrum_from_latents / --replot_spectrum: no model needed
        sys.exit(0)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--version", default="1")
    version = pre.parse_known_args()[0].version
    main({"1": Flux1, "2": Flux2, "3": Flux3}[version])
