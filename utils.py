from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image


@torch.no_grad()
def encode_img_sdxl(pipe, image: Image.Image, height: int = 1024, width: int = 1024) -> torch.Tensor:
    """Encode a PIL image to SDXL latent space: shape (1, 4, H/8, W/8), already scaled.

    The SDXL VAE overflows in fp16, so encoding runs in fp32 (as the pipeline does
    when `vae.config.force_upcast` is set). Uses the posterior mean, not a sample,
    so the result is deterministic.
    """
    vae = pipe.vae
    pixels = pipe.image_processor.preprocess(image, height=height, width=width)  # [-1, 1], (1, 3, H, W)
    orig_dtype = vae.dtype
    vae.to(torch.float32)
    try:
        latent = vae.encode(pixels.to(vae.device, torch.float32)).latent_dist.mean
    finally:
        vae.to(orig_dtype)
    return latent * vae.config.scaling_factor


@torch.no_grad()
def encode_img_flux(pipe, image: Image.Image, height: int = 1024, width: int = 1024) -> torch.Tensor:
    """Encode a PIL image to FLUX latent space: shape (1, 16, H/8, W/8), already shifted and scaled.

    Unpacked, matching what FluxPipeline decodes after `_unpack_latents`. Uses the
    posterior mean, not a sample, so the result is deterministic.
    """
    vae = pipe.vae
    pixels = pipe.image_processor.preprocess(image, height=height, width=width)  # [-1, 1], (1, 3, H, W)
    latent = vae.encode(pixels.to(vae.device, vae.dtype)).latent_dist.mean
    return (latent - vae.config.shift_factor) * vae.config.scaling_factor


@torch.no_grad()
def encode_img_qwen_image(pipe, image: Image.Image, height: int = 1328, width: int = 1328) -> torch.Tensor:
    """Encode a PIL image to Qwen-Image latent space: shape (1, 16, H/8, W/8), already normalized.

    Unpacked, with the VAE's single frame axis dropped. Normalized with the VAE's
    latents_mean/latents_std, as QwenImagePipeline does before decoding. Uses the
    posterior mean, not a sample, so the result is deterministic. Works with CPU
    offload, since vae.encode triggers the offload hook.
    """
    vae = pipe.vae
    pixels = pipe.image_processor.preprocess(image, height=height, width=width)  # [-1, 1], (1, 3, H, W)
    pixels = pixels.unsqueeze(2).to(pipe._execution_device, vae.dtype)  # (1, 3, 1, H, W): one video frame
    latent = vae.encode(pixels).latent_dist.sample()
    scaling_factor = vae.config.get("scaling_factor", 0.18215)
    latent = latent * scaling_factor
    return latent.squeeze(2)
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(latent.device, latent.dtype)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(latent.device, latent.dtype)
    return ((latent - mean) / std).squeeze(2)


@torch.no_grad()
def encode_img_qwen_image21(pipe, image: Image.Image, height: int = 1024, width: int = 1024) -> torch.Tensor:
    """Encode a PIL image to Qwen-Image-2.1 latent space: shape (1, 64, H/16, W/16), normalized.

    The VAE reads RGBA, so RGB images get an opaque alpha channel. Normalized with the VAE's
    latents_mean/latents_std, as QwenImage21Pipeline does before decoding. Uses the posterior
    mean (the pipeline's "argmax" mode), so the result is deterministic. Works with CPU offload,
    since vae.encode triggers the offload hook.
    """
    vae = pipe.vae
    pixels = pipe.image_processor.preprocess(image.convert("RGBA"), height=height, width=width)  # (1, 4, H, W)
    pixels = pixels.unsqueeze(2).to(pipe._execution_device, vae.dtype)  # (1, 4, 1, H, W): one video frame
    latent = vae.encode(pixels).latent_dist.mode()
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(latent.device, latent.dtype)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(latent.device, latent.dtype)
    return ((latent - mean) / std).squeeze(2)


def rescale_trajectory(trajectory: torch.Tensor, sigmas: torch.Tensor, c: float) -> torch.Tensor:
    """Re-express a flow-matching trajectory (steps+1, ...) so the clean latent is c times larger
    but the noise is unchanged.

    Step i is multiplied by c / (1 + (c - 1) * sigma_i): 1 at the noise (sigma=1), c at the
    clean latent (sigma=0). The result is exactly the trajectory Euler sampling would produce
    in that rescaled space, so it can be analyzed like any other trajectory. Divide the last
    step by c to get back the latent the pipeline decodes.
    """
    scale = c / (1 + (c - 1) * sigmas.float())
    scale = scale.view(-1, *[1] * (trajectory.ndim - 1))
    return (trajectory.float() * scale).to(trajectory.dtype)


@torch.no_grad()
def encode_video_wan(pipe, frames: list, height: int, width: int) -> torch.Tensor:
    """Encode a video (list of PIL frames) to Wan latent space: shape (1, 16, T', H/8, W/8), normalized.

    T' = (len(frames) - 1) // 4 + 1. Normalized with the VAE's latents_mean/latents_std,
    as WanPipeline does before decoding. Uses the posterior mean, not a sample, so the
    result is deterministic. Works with CPU offload, since vae.encode triggers the hook.
    """
    vae = pipe.vae
    pixels = pipe.video_processor.preprocess_video(frames, height=height, width=width)  # [-1, 1], (1, 3, T, H, W)
    latent = vae.encode(pixels.to(pipe._execution_device, vae.dtype)).latent_dist.mean
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(latent.device, latent.dtype)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(latent.device, latent.dtype)
    return (latent - mean) / std


def patchify_flux2(latents: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, 4C, H/2, W/2): fold each 2x2 patch into channels (FLUX.2 / FLUX.3 layout)."""
    b, c, h, w = latents.shape
    latents = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(b, c * 4, h // 2, w // 2)


def unpatchify_flux2(latents: torch.Tensor) -> torch.Tensor:
    """(B, 4C, H, W) -> (B, C, 2H, 2W): inverse of `patchify_flux2`."""
    b, c, h, w = latents.shape
    latents = latents.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
    return latents.reshape(b, c // 4, h * 2, w * 2)


@torch.no_grad()
def encode_img_flux2(vae, image: Image.Image, height: int = 1024, width: int = 1024) -> torch.Tensor:
    """Encode a PIL image to FLUX.2 / FLUX.3 latent space: shape (1, 128, H/16, W/16).

    Patchified 2x2 and batch-norm normalized, i.e. the space the transformer denoises in
    and the shape `latents=` expects (both models share this VAE). The image is resized
    to (width, height) without cropping. Uses the posterior mean, so it is deterministic.
    """
    image = image.convert("RGB").resize((width, height), Image.BICUBIC)
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None]
    latent = vae.encode(pixels.to(vae.device, vae.dtype)).latent_dist.mode()
    latent = patchify_flux2(latent)
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(latent.device, latent.dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(latent.device, latent.dtype)
    return (latent - mean) / std


@contextmanager
def record_scheduler_steps(scheduler):
    """Collect the latents after every `scheduler.step` call (moved to CPU) into the yielded list.

    Works with any pipeline that steps through `scheduler.step`, so it needs no pipeline
    patch. The starting latents are not included; prepend them yourself.
    """
    states = []
    original = scheduler.step

    def step(*args, **kwargs):
        out = original(*args, **kwargs)
        prev = out[0] if isinstance(out, tuple) else out.prev_sample
        states.append(prev.detach().cpu())
        return out

    scheduler.step = step
    try:
        yield states
    finally:
        del scheduler.step  # drop the instance override; the class method is back


@contextmanager
def record_x0_predictions(scheduler):
    """Collect the model's predicted clean latent at every `scheduler.step` call (packed, on CPU).

    Works with any pipeline using FlowMatchEulerDiscreteScheduler (FLUX, Qwen-Image); nests inside
    `record_scheduler_steps`. With CFG, model_output is the guided prediction.
    x_t = sigma * noise + (1 - sigma) * x0 and the model predicts v = noise - x0, so
    x0_hat = x_t - sigma_t * v, with sigma_t the scheduler's current sigma.
    """
    preds = []
    original = scheduler.step
    had_override = "step" in vars(scheduler)  # another recorder already wrapped it

    def step(model_output, timestep, sample, *args, **kwargs):
        if scheduler.step_index is None:
            scheduler._init_step_index(timestep)
        sigma = scheduler.sigmas[scheduler.step_index].to(sample.device, torch.float32)
        preds.append((sample.float() - sigma * model_output.float()).cpu())
        return original(model_output, timestep, sample, *args, **kwargs)

    scheduler.step = step
    try:
        yield preds
    finally:
        if had_override:
            scheduler.step = original
        else:
            del scheduler.step
