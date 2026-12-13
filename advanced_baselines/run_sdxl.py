"""SDXL base 1.0 with reference-phase control (see common.py). 50 steps, guidance 5. Grid: (4, H/8, W/8) scaled
latents.

SDXL is not flow matching: its Euler scheduler uses x = x0 + sigma * eps with epsilon prediction (sigma from ~14.6
down to 0). --sigma S is read on the flow-matching scale: the injection happens at the first step with
sigma / (1 + sigma) <= S, the level with the same signal-to-noise ratio as a flow-matching state at S.

Usage:
    python advanced_baselines/run_sdxl.py --prompt 109 --ref_id 18 --sigma 0.9 --lambda 1 --chroma_direct
    python advanced_baselines/run_sdxl.py --prompt 109 --ref_id 18 --lambda 0.5   # phase swap into the noise
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Model, cpu_randn, main  # noqa: E402


class SDXL(Model):
    """SDXL base 1.0 with reference-phase control."""

    name = "sdxl"
    kind = "ve_eps"
    model_id = "stabilityai/stable-diffusion-xl-base-1.0"
    ref_dir = "outputs/sdxl"
    steps = 50
    guidance = 5.0

    def __init__(self, args, device):
        super().__init__(args, device)
        from diffusers import StableDiffusionXLPipeline
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            args.model, torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.scheduler, self.vae = self.pipe.scheduler, self.pipe.vae
        if self.scheduler.config.prediction_type != "epsilon":
            raise ValueError("expected an epsilon-prediction scheduler")
        self.h, self.w = args.height // 8, args.width // 8

    def noise_grid(self, seed, batch):
        return cpu_randn((batch, 4, self.h, self.w), seed)  # the pipeline scales it by init_noise_sigma

    def to_grid(self, t):
        return t

    def from_grid(self, g):
        return g

    def pil_to_pixels(self, image):
        return self.pipe.image_processor.preprocess(image.convert("RGB"), height=self.args.height, width=self.args.width)

    def _fp32_vae(self, fn):
        """The SDXL VAE overflows in fp16, so it runs in fp32 (as the pipeline does with force_upcast)."""
        dtype = self.vae.dtype
        self.vae.to(torch.float32)
        try:
            return fn()
        finally:
            self.vae.to(dtype)

    def encode(self, px):
        sf = self.vae.config.scaling_factor
        return self._fp32_vae(lambda: self.vae.encode(px.to(self.device, torch.float32)).latent_dist.mode() * sf)

    def decode(self, g):
        sf = self.vae.config.scaling_factor
        return self._fp32_vae(lambda: self.vae.decode(g.float().to(self.device) / sf).sample)

    def generate(self, prompt, start):
        return self.pipe(prompt=prompt, height=self.args.height, width=self.args.width,
                         num_inference_steps=self.args.steps, guidance_scale=self.args.guidance,
                         latents=start.to(self.device, torch.float16)).images


if __name__ == "__main__":
    main(SDXL)
