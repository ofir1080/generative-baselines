"""Qwen-Image / Qwen-Image-2.1 with reference-phase control (see common.py).

--version 1 (default): Qwen-Image, 20 steps, true CFG 4 (negative prompt " "). Grid: (16, H/8, W/8), normalized
             with the VAE's latents_mean / latents_std (the space the pipeline samples in).
--version 2.1 (or 2): Qwen-Image-2.1, 40 steps, no CFG. Grid: (64, H/16, W/16), normalized; the VAE reads and
             writes RGBA (alpha is kept as is by --chroma_direct's gray()).
Both default to CPU offload of whole components (--offload model), which fits a 48 GB GPU. Qwen-Image-2.1 needs the
`qi` conda env (diffusers from git main, transformers >= 5.17).

At 20 steps (Qwen-Image, 1024 px) the noise levels are 1, .97224, .94301, .91221, .87969, .84531, .80891, ...; the
injection happens at the first one <= --sigma, so pick --sigma just above one (0.8090 injects at 0.809).

Usage:
    python advanced_baselines/run_qwen_image.py --prompt 109 --ref_id 18 --sigma 0.809 --lambda 1 --chroma_direct
    python advanced_baselines/run_qwen_image.py --version 2.1 --prompt 109 --ref_id 18 --sigma 0.9 --lambda 1 --chroma_direct
    python advanced_baselines/run_qwen_image.py --prompt 109 --ref_id 18 --lambda 0.5   # phase swap into the noise
"""

import argparse
import functools
import inspect
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Model, cpu_randn, grid_to_tokens, main, pack2x2, tokens_to_grid, unpack2x2  # noqa: E402


def add_args(parser):
    parser.add_argument("--version", choices=["1", "2", "2.1"], default="1", help="Model version")
    parser.add_argument("--offload", choices=["model", "sequential", "none"], default="model",
                        help="model: move whole components to the GPU when used; sequential: lowest memory, very "
                             "slow; none: everything on the GPU")


def _drop_unknown_kwargs_class(cls):
    """Subclass of an attention processor whose __call__ ignores kwargs it doesn't take (some diffusers builds pass
    Qwen-Image's processors extras such as `do_classifier_free_guidance`). functools.wraps keeps the signature, which
    Attention.forward reads to decide what to forward."""
    original = cls.__call__
    params = inspect.signature(original).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None
    allowed = set(params)

    @functools.wraps(original)
    def __call__(self, *args, **kwargs):
        return original(self, *args, **{k: v for k, v in kwargs.items() if k in allowed})

    return type(cls.__name__, (cls,), {"__call__": __call__, "_drops_unknown_kwargs": True})


def patch_attn_processors(transformer):
    patched = {}
    for module in transformer.modules():
        proc = getattr(module, "processor", None)
        if proc is None or not callable(proc) or getattr(proc, "_drops_unknown_kwargs", False):
            continue
        cls = type(proc)
        if cls not in patched:
            patched[cls] = _drop_unknown_kwargs_class(cls)
        if patched[cls] is not None:
            proc.__class__ = patched[cls]


class _QwenVAE(Model):
    """Shared Qwen VAE handling: one-frame video VAE, latents normalized by latents_mean / latents_std."""

    rgba = False

    def _setup(self, pipe):
        if self.args.offload == "model":
            pipe.enable_model_cpu_offload(device=self.device)
        elif self.args.offload == "sequential":
            pipe.enable_sequential_cpu_offload(device=self.device)
        else:
            pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)
        self.pipe, self.scheduler, self.vae = pipe, pipe.scheduler, pipe.vae
        cfg = self.vae.config
        self.lat_mean = torch.tensor(cfg.latents_mean).view(1, -1, 1, 1).float()
        self.lat_std = torch.tensor(cfg.latents_std).view(1, -1, 1, 1).float()

    def pil_to_pixels(self, image):
        image = image.convert("RGBA" if self.rgba else "RGB")
        return self.pipe.image_processor.preprocess(image, height=self.args.height, width=self.args.width)

    def encode(self, px):
        dev = self.pipe._execution_device  # vae.encode triggers the offload hook
        lat = self.vae.encode(px.unsqueeze(2).to(dev, self.vae.dtype)).latent_dist.mode()[:, :, 0].float()
        return (lat - self.lat_mean.to(lat.device)) / self.lat_std.to(lat.device)

    def decode(self, g):
        dev = self.pipe._execution_device
        lat = g.float().to(dev) * self.lat_std.to(dev) + self.lat_mean.to(dev)
        return self.vae.decode(lat.unsqueeze(2).to(self.vae.dtype)).sample[:, :, 0]


class QwenImage(_QwenVAE):
    """Qwen-Image with reference-phase control."""

    name = "qwen_image"
    model_id = "Qwen/Qwen-Image"
    ref_dir = "outputs/qwen_image"
    steps = 20
    guidance = 4.0

    @classmethod
    def add_args(cls, parser):
        add_args(parser)

    def __init__(self, args, device):
        super().__init__(args, device)
        from diffusers import QwenImagePipeline
        pipe = QwenImagePipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
        patch_attn_processors(pipe.transformer)
        self._setup(pipe)
        self.h, self.w = 2 * (args.height // 16), 2 * (args.width // 16)

    def noise_grid(self, seed, batch):
        return cpu_randn((batch, 16, self.h, self.w), seed)

    def to_grid(self, t):
        return unpack2x2(t, self.h, self.w)

    def from_grid(self, g):
        return pack2x2(g)

    def generate(self, prompt, start):
        return self.pipe(prompt=prompt, negative_prompt=" ", true_cfg_scale=self.args.guidance,
                         height=self.args.height, width=self.args.width, num_inference_steps=self.args.steps,
                         max_sequence_length=512, latents=pack2x2(start).to(self.device, torch.bfloat16)).images


class QwenImage21(_QwenVAE):
    """Qwen-Image-2.1 with reference-phase control."""

    name = "qwen_image21"
    model_id = "Qwen/Qwen-Image-2.1"
    ref_dir = "outputs/qwen_image21"
    steps = 40
    guidance = 1.0  # meant to run without CFG
    rgba = True

    @classmethod
    def add_args(cls, parser):
        add_args(parser)

    def __init__(self, args, device):
        super().__init__(args, device)
        from diffusers import QwenImage21Pipeline
        pipe = QwenImage21Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
        if pipe.config.get("sample_sigmas") is not None:
            raise ValueError(f"{args.model} defines sample_sigmas; --steps would be ignored")
        self._setup(pipe)
        self.h, self.w = 2 * (args.height // 32), 2 * (args.width // 32)

    def noise_grid(self, seed, batch):
        return cpu_randn((batch, 64, self.h, self.w), seed)

    def to_grid(self, t):  # 2.1 takes latents unpatched: tokens are a plain raster flatten
        return tokens_to_grid(t, self.h, self.w)

    def from_grid(self, g):
        return grid_to_tokens(g)

    def generate(self, prompt, start):
        return self.pipe(prompt=prompt, negative_prompt=None, true_cfg_scale=self.args.guidance,
                         height=self.args.height, width=self.args.width, num_inference_steps=self.args.steps,
                         latents=grid_to_tokens(start).to(self.device, torch.bfloat16), use_kv_cache=True).images


if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--version", default="1")
    version = pre.parse_known_args()[0].version
    main(QwenImage if version == "1" else QwenImage21)
