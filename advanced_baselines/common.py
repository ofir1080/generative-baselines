"""Shared core of the advanced baselines: reference-phase control for text-to-image models.

Every run_*.py here is a thin model adapter (a `Model` subclass) on top of this file. A run takes a prompt P and a
reference image R (<ref_dir>/<R:04d>_0.png, an earlier output of the same model) and works in one of two modes:

swap (no --sigma): the starting noise keeps its own amplitude spectrum and takes a phase interpolated from its own
    (lambda = 0, plain noise) to the reference latent's (lambda = 1), along the shorter arc of the circle.

inject (--sigma S): sampling starts from plain noise. At the first step whose noise level is <= S, the model's clean
    estimate x0 is changed once and the model's noise estimate is kept, so the next state is (1 - s') x0' + s' eps,
    a genuine "signal + noise" state at the noise level the model is told. Only the phase of x0 changes; its own
    amplitude spectrum is kept:
        per frequency, |X'| = |X|,  angle X' = angle X + lambda * wrap(angle X_ref - angle X)
    so lambda = 0 leaves x0 alone and lambda = 1 gives x0's amplitude with the reference's phase. The zero frequency
    (per-channel mean) keeps x0's value: its phase is only a sign, and taking the reference's would flip channel
    means at x0's magnitude (dark or desaturated images); --no-keep_dc moves it too.
    --inject_amp (the earlier behaviour) also moves the amplitude, toward the reference's ring-RMS envelope (radial
    power spectrum only): |X'| = (1 - lambda) |X| + lambda |X_phi|; at lambda = 1 x0 is replaced by x_phi.
    --chroma_direct keeps the prompt's colours: only the luminance latent L = VAE(gray(decode(x0))) is moved, toward
    the x_phi of VAE(gray(I_ref)), and the colour part d = x0 - L is added back: x0' = L' + d. Without it the full
    latent is moved, so the reference's colours come in too.

All phase operations are per-channel FFTs over `Model.fft_dims` of the model's latent grid (`Model.to_grid`): 2D (H, W)
for the image models; the video models (run_wan22.py, run_ltx25.py) choose with --phase_dims. Noise levels are
flow-matching sigmas (x_s = (1 - s) x0 + s eps); for SDXL (variance exploding, x = x0 + sigma eps) the matching
level is sigma / (1 + sigma).
"""

import argparse
import json
import math
import random
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS = ROOT / "austhetic-4k-eval.txt"
LUMA = (0.299, 0.587, 0.114)  # as PIL's convert("L")


# ---------------------------------------------------------------------------------------------------------- basics

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def wrap(x):
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


def gray_pixels(px: torch.Tensor) -> torch.Tensor:
    """(B, 3 or 4, ...) in [-1, 1] (images (B, C, H, W), videos (B, C, T, H, W)) -> the same with RGB replaced by its
    luma in all three channels (alpha kept)."""
    w = torch.tensor(LUMA, device=px.device, dtype=px.dtype).view(1, 3, *[1] * (px.dim() - 2))
    y = (px[:, :3].clamp(-1, 1) * w).sum(1, keepdim=True).expand(-1, 3, *px.shape[2:])
    return torch.cat([y, px[:, 3:]], 1)


# --------------------------------------------------------------------------------------------------- latent layouts

def pack2x2(x: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, (H/2)(W/2), 4C): 2x2 patch tokens (FluxPipeline / QwenImagePipeline._pack_latents)."""
    b, c, h, w = x.shape
    return x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)


def unpack2x2(t: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Inverse of pack2x2, for a (B, C, h, w) grid."""
    b, _, c4 = t.shape
    return t.view(b, h // 2, w // 2, c4 // 4, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, c4 // 4, h, w)


def patchify(x: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) -> (B, 4C, H/2, W/2): each 2x2 patch folded into channels (FLUX.2 / FLUX.3 layout)."""
    b, c, h, w = x.shape
    return x.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)


def unpatchify(x: torch.Tensor) -> torch.Tensor:
    """Inverse of patchify."""
    b, c, h, w = x.shape
    return x.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, h * 2, w * 2)


def tokens_to_grid(t: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """(B, h*w, C) raster-order tokens -> (B, C, h, w)."""
    return t.transpose(1, 2).unflatten(-1, (h, w))


def grid_to_tokens(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(2).transpose(1, 2)


def cpu_randn(shape, seed: int) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32)


# ------------------------------------------------------------------------------------------------- phase operations

IMAGE_DIMS = (-2, -1)


def _radius(sizes, device):
    """Distance from the zero frequency, in frequency-index units, on an FFT grid of the given sizes."""
    grids = torch.meshgrid(*[torch.fft.fftfreq(n, device=device) * n for n in sizes], indexing="ij")
    return sum(g ** 2 for g in grids).sqrt()


def ring_rms_amp(x: torch.Tensor, dims=IMAGE_DIMS) -> torch.Tensor:
    """|FFT(x)| over `dims` replaced by its RMS over rings (shells, for 3 dims) of integer radius, per channel: x's
    radial power spectrum with none of its bin-specific structure. Same shape as the FFT."""
    dims = tuple(d % x.dim() for d in dims)
    last = tuple(range(x.dim() - len(dims), x.dim()))
    p = (torch.fft.fftn(x.float(), dim=dims).abs() ** 2).movedim(dims, last)
    ring = _radius(p.shape[-len(dims):], p.device).round().long().flatten()
    n = int(ring.max()) + 1
    flat = p.flatten(-len(dims))
    sums = torch.zeros(*flat.shape[:-1], n, device=p.device).scatter_add_(-1, ring.expand_as(flat), flat)
    cnt = torch.zeros(n, device=p.device).scatter_add_(0, ring, torch.ones_like(ring, dtype=torch.float))
    return (sums / cnt.clamp_min(1))[..., ring].view_as(p).sqrt().movedim(last, dims)


def phase_image(ref: torch.Tensor, dims=IMAGE_DIMS) -> torch.Tensor:
    """x_phi: the phase of `ref` with its ring-RMS amplitude (real, since both parts are Hermitian-consistent)."""
    f = torch.fft.fftn(ref.float(), dim=dims)
    return torch.fft.ifftn(torch.polar(ring_rms_amp(ref, dims), torch.angle(f)), dim=dims).real


def swap_phase(noise: torch.Tensor, ref: torch.Tensor, lam: float, dims=IMAGE_DIMS) -> torch.Tensor:
    """Amplitude of `noise`; phase moved from the noise's (lam = 0) to the reference's (lam = 1) along the shorter
    arc (lam > 1 extrapolates). Per channel, FFT over `dims`."""
    nf, rf = torch.fft.fftn(noise.float(), dim=dims), torch.fft.fftn(ref.float(), dim=dims)
    ph = torch.angle(nf)
    return torch.fft.ifftn(torch.polar(nf.abs(), ph + lam * wrap(torch.angle(rf) - ph)), dim=dims).real


def _zero_freq(x: torch.Tensor, dims):
    """Index of the zero frequency over `dims` (all of the other axes)."""
    idx = [slice(None)] * x.dim()
    for d in dims:
        idx[d] = 0
    return tuple(idx)


def lowpass_weight(x: torch.Tensor, dims, cutoff: float) -> torch.Tensor:
    """exp(-(r / cutoff)^2), r the RMS over `dims` of the normalized frequency (1 = Nyquist), shaped to broadcast
    against FFT(x). Depends on |f| only, so a phase shift scaled by it keeps the spectrum Hermitian."""
    dims = sorted(d % x.dim() for d in dims)
    grids = torch.meshgrid(*[torch.fft.fftfreq(x.shape[d], device=x.device) * 2 for d in dims], indexing="ij")
    w = torch.exp(-(sum(g ** 2 for g in grids) / len(dims)) / cutoff ** 2)
    shape = [1] * x.dim()
    for d in dims:
        shape[d] = x.shape[d]
    return w.view(shape)


def move_toward(x: torch.Tensor, target: torch.Tensor, lam: float, phase_only: bool = False,
                keep_dc: bool = False, dims=IMAGE_DIMS, lowpass=None) -> torch.Tensor:
    """Per frequency (FFT over `dims`): amplitude (1 - lam)|X| + lam|T|, phase angle X + lam * wrap(angle T - angle X).
    lam = 0 returns x, lam = 1 returns target. With phase_only the amplitude stays |X|. With keep_dc the zero
    frequency (the per-channel mean) stays x's: its "phase" is only a sign (0 or pi), so taking the target's would
    flip the channel mean at x's own magnitude. With lowpass = c, lam is scaled per frequency by exp(-(r/c)^2): only
    the low frequencies (layout, motion) move; the high ones (detail) keep x's phase."""
    xf, tf = torch.fft.fftn(x.float(), dim=dims), torch.fft.fftn(target.float(), dim=dims)
    if lowpass is not None:
        lam = lam * lowpass_weight(x, dims, lowpass)
    amp = xf.abs() if phase_only else ((1 - lam) * xf.abs() + lam * tf.abs()).clamp_min(0)
    ph = torch.angle(xf)
    out = torch.polar(amp, ph + lam * wrap(torch.angle(tf) - ph))
    if keep_dc:
        dc = _zero_freq(out, dims)
        out[dc] = xf[dc]
    return torch.fft.ifftn(out, dim=dims).real


def _on_spatial(fn, x: torch.Tensor) -> torch.Tensor:
    """Apply fn to x viewed as (N, 1, H, W) over its last two axes (any leading shape)."""
    return fn(x.reshape(-1, 1, *x.shape[-2:])).reshape(x.shape)


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur (std `sigma` grid pixels, reflect padding) over the last two axes."""
    r = min(int(3 * sigma + 0.5), x.shape[-2] - 1, x.shape[-1] - 1)
    t = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()

    def f(y):
        y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
        return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return _on_spatial(f, x.float())


def guided_filter(p: torch.Tensor, guide: torch.Tensor, radius: int, eps: float) -> torch.Tensor:
    """He et al.'s guided filter over the last two axes: p is smoothed except where `guide` (broadcast to p's shape)
    has edges, so p's own edges are averaged out within `radius` and its transitions snap to the guide's."""
    def box(x):
        return _on_spatial(lambda y: F.avg_pool2d(y, 2 * radius + 1, 1, radius, count_include_pad=False), x)
    g = guide.float().expand_as(p)
    p = p.float()
    mg, mp = box(g), box(p)
    a = (box(g * p) - mg * mp) / (box(g * g) - mg * mg + eps)
    b = mp - a * mg
    return box(a) * g + box(b)


class Inject:
    """The one-time change of x0 in inject mode (see the module docstring). x_phi and x0 are model grids.

    chroma_blur / chroma_guided (with gray_fn only) filter the colour d = x0 - lum before it is added back: d is
    x0's full-resolution colour, so it carries the prompt's object edges, and added to a luminance with the
    reference's edges it gives a double image. chroma_blur > 0 Gaussian-blurs d (std in grid pixels);
    chroma_guided > 0 guided-filters d with the new luminance as guide (radius in grid pixels, guided_eps), so the
    colour's transitions follow the reference's edges. Both: blur first."""

    def __init__(self, x_phi: torch.Tensor, lam: float, gray_fn=None, phase_only: bool = True, keep_dc: bool = False,
                 dims=IMAGE_DIMS, chroma_blur: float = 0.0, chroma_guided: int = 0, guided_eps: float = 1e-3,
                 lowpass=None):
        self.x_phi, self.lam, self.gray_fn, self.phase_only = x_phi.float(), lam, gray_fn, phase_only
        self.keep_dc, self.dims, self.lowpass = keep_dc, dims, lowpass
        self.chroma_blur, self.chroma_guided, self.guided_eps = chroma_blur, chroma_guided, guided_eps

    def filter_chroma(self, d: torch.Tensor, lum_new: torch.Tensor) -> torch.Tensor:
        if self.chroma_blur > 0:
            d = gaussian_blur(d, self.chroma_blur)
        if self.chroma_guided > 0:
            d = guided_filter(d, lum_new.mean(1, keepdim=True), self.chroma_guided, self.guided_eps)
        return d

    def __call__(self, x0: torch.Tensor) -> torch.Tensor:
        x_phi = self.x_phi.to(x0.device)
        if self.gray_fn is None:
            return move_toward(x0, x_phi, self.lam, self.phase_only, self.keep_dc, self.dims, self.lowpass)
        lum = self.gray_fn(x0).float()  # VAE(gray(decode(x0)))
        lum_new = move_toward(lum, x_phi, self.lam, self.phase_only, self.keep_dc, self.dims, self.lowpass)
        return lum_new + self.filter_chroma(x0 - lum, lum_new)  # luminance moved, colour d = x0 - lum kept (filtered)


# ------------------------------------------------------------------------------------------------ scheduler patches

@contextmanager
def patch_scheduler(model, hook: Inject, sigma_inject: float):
    """Apply `hook` once, at the first scheduler step whose (flow-matching) noise level is <= sigma_inject.

    Single-step schedulers (Euler): the model output of that step is rewritten so the scheduler's own update lands
    exactly on (1 - s') x0' + s' eps (flow matching) or x0' + sigma' eps (SDXL's Euler), with eps the model's noise
    estimate. Multistep schedulers (UniPC, Wan2.2): the step runs as usual to advance the scheduler, its result is
    replaced by (1 - s') x0' + s' eps, and the solver history is cleared, so the next step restarts at first order
    without the corrector (the history holds the pre-injection x0 estimates).
    Other steps pass through untouched. The previous scheduler.step is restored on exit.

    The patch is a method bound to the scheduler, so a deep copy (LTX-2 copies the scheduler for its audio latents)
    is bound to the copy and passes through to the copy's own step.
    """
    sch = model.scheduler
    prev = sch.step
    had_override = "step" in vars(sch)
    multistep = hasattr(sch, "model_outputs") and hasattr(sch, "lower_order_nums")
    done = [False]

    def step(self, model_output, timestep, sample, *args, **kwargs):
        if self is not sch:
            return type(self).step(self, model_output, timestep, sample, *args, **kwargs)
        if done[0]:
            return prev(model_output, timestep, sample, *args, **kwargs)
        if sch.step_index is None:
            sch._init_step_index(timestep)
        s = float(sch.sigmas[sch.step_index])
        sn = float(sch.sigmas[sch.step_index + 1])
        level = s / (1 + s) if model.kind == "ve_eps" else s
        if level > sigma_inject + 1e-6:
            return prev(model_output, timestep, sample, *args, **kwargs)
        done[0] = True
        model.inject_level = level
        z, out = model.to_grid(sample.float()), model.to_grid(model_output.float())
        if model.kind == "flow":  # out = v,  z = (1 - s) x0 + s eps
            x0, eps = z - s * out, z + (1 - s) * out
            target = (1 - sn) * hook(x0) + sn * eps
        else:  # SDXL Euler, epsilon prediction: out = eps,  z = x0 + s eps
            x0, eps = z - s * out, out
            target = hook(x0) + sn * eps
        if multistep:
            if model.kind != "flow":
                raise NotImplementedError("multistep injection is implemented for flow matching only")
            prev(model_output, timestep, sample, *args, **kwargs)  # advances the step index; its update is dropped
            sch.model_outputs = [None] * len(sch.model_outputs)
            sch.lower_order_nums = 0
            sch.last_sample = None
            new = model.from_grid(target).to(sample.dtype)
            return_dict = kwargs.get("return_dict", args[0] if args else True)
            if not return_dict:
                return (new,)
            from diffusers.schedulers.scheduling_utils import SchedulerOutput
            return SchedulerOutput(prev_sample=new)
        new_out = (target - z) / (sn - s)  # both updates are z' = z + (sn - s) * out
        return prev(model.from_grid(new_out).to(model_output.dtype), timestep, sample, *args, **kwargs)

    sch.step = types.MethodType(step, sch)
    try:
        yield
    finally:
        if had_override:
            sch.step = prev
        else:
            del sch.step


@contextmanager
def patch_scheduler_sdedit(model, x_ref: torch.Tensor, noise: torch.Tensor, sigma_start: float):
    """Classic SDEdit on a flow-matching Euler scheduler: at the first step that LANDS on a level s' <= sigma_start
    (the same level `patch_scheduler` injects at), the state becomes (1 - s') x_ref + s' noise, the reference's own
    latent noised with the run's starting noise (same seed as the prompt-only / inject runs). Sampling then
    continues from s' with the prompt as usual. The steps before it are on pure noise and are thrown away, so
    `model.skip_early_calls` lets a model skip its transformer there (outputs identical).
    """
    sch = model.scheduler
    prev = sch.step
    had_override = "step" in vars(sch)
    if hasattr(sch, "model_outputs"):
        raise NotImplementedError("SDEdit is implemented for single-step (Euler) flow schedulers")
    done = [False]

    def step(self, model_output, timestep, sample, *args, **kwargs):
        if self is not sch or done[0]:
            return prev(model_output, timestep, sample, *args, **kwargs) if self is sch else \
                type(self).step(self, model_output, timestep, sample, *args, **kwargs)
        if sch.step_index is None:
            sch._init_step_index(timestep)
        s, sn = float(sch.sigmas[sch.step_index]), float(sch.sigmas[sch.step_index + 1])
        if sn > sigma_start + 1e-6:
            return prev(model_output, timestep, sample, *args, **kwargs)
        done[0] = True
        model.inject_level = sn
        z = model.to_grid(sample.float())
        target = (1 - sn) * x_ref.to(z.device) + sn * noise.to(z.device)
        prev(model_output, timestep, sample, *args, **kwargs)  # advances the step index; its update is dropped
        new = model.from_grid(target).to(sample.dtype)  # the state is set directly: no dependence on the dropped state
        return_dict = kwargs.get("return_dict", args[0] if args else True)
        if not return_dict:
            return (new,)
        from diffusers.schedulers.scheduling_utils import SchedulerOutput
        return SchedulerOutput(prev_sample=new)

    sch.step = types.MethodType(step, sch)
    try:
        with model.skip_early_calls(sigma_start):
            yield
    finally:
        if had_override:
            sch.step = prev
        else:
            del sch.step


# ------------------------------------------------------------------------------------------------------ the adapter

class Model:
    """One text-to-image model. Subclasses set the class attributes and implement the methods below.

    Grids are float32 (B, C, h, w) latents in the space the model samples in, on the spatial layout the FFTs run on.
    """

    name = "model"
    model_id = None  # default --model
    kind = "flow"  # "flow" (flow matching, v prediction) or "ve_eps" (SDXL: x = x0 + sigma eps, eps prediction)
    ref_dir = None  # default reference folder: outputs of this model on plain noise
    steps = 50
    guidance = None
    height = width = 1024  # default --height / --width
    prompts = DEFAULT_PROMPTS  # default --prompts
    fft_dims = IMAGE_DIMS  # grid axes the phase FFTs run over (an instance may set its own, e.g. from a flag)
    ref_ext = out_ext = ".png"  # reference <ref_dir>/<R:04d>_0<ref_ext>; outputs <name><out_ext>

    def __init__(self, args, device):
        self.args, self.device = args, device
        self.inject_level = None

    @classmethod
    def add_args(cls, parser):
        """Model-specific flags (optional)."""

    @classmethod
    def tag_suffix(cls, args) -> str:
        """Appended to each output folder name (e.g. the video models' FFT axes)."""
        return ""

    # --- latents
    def noise_grid(self, seed: int, batch: int) -> torch.Tensor:
        """N(0, 1) starting noise as a grid (CPU generator, so the same noise on any GPU)."""
        raise NotImplementedError

    def to_grid(self, t: torch.Tensor) -> torch.Tensor:
        """A tensor as the scheduler sees it -> grid."""
        raise NotImplementedError

    def from_grid(self, g: torch.Tensor) -> torch.Tensor:
        """Grid -> the scheduler's layout (inverse of to_grid)."""
        raise NotImplementedError

    # --- VAE
    def pil_to_pixels(self, image: Image.Image) -> torch.Tensor:
        """PIL -> (1, C, H, W) in [-1, 1] at the run's size."""
        raise NotImplementedError

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) pixels in [-1, 1] -> grid (posterior mode, deterministic)."""
        raise NotImplementedError

    def decode(self, grid: torch.Tensor) -> torch.Tensor:
        """Grid -> (B, C, H, W) pixels in [-1, 1]."""
        raise NotImplementedError

    def load_reference(self, path: Path) -> torch.Tensor:
        """Reference file -> pixels for `encode` (images: (1, C, H, W) in [-1, 1])."""
        return self.pil_to_pixels(Image.open(path))

    def save(self, output, path: Path) -> None:
        """One element of `generate`'s list -> file."""
        output.save(path)

    @torch.no_grad()
    def gray_latent(self, grid: torch.Tensor) -> torch.Tensor:
        """VAE(gray(decode(grid)))."""
        return self.encode(gray_pixels(self.decode(grid).float())).float()

    # --- sampling
    def generate(self, prompt: str, start_grid: torch.Tensor) -> list:
        """Run the pipeline from `start_grid` (B, ...) and return its outputs (PIL images; anything `save` takes)."""
        raise NotImplementedError

    @contextmanager
    def skip_early_calls(self, sigma_start: float):
        """Optional speed-up for SDEdit: skip the transformer on the steps whose result is overwritten. Default: no."""
        yield


# ---------------------------------------------------------------------------------------------------------- driver

def build_parser(model_cls) -> argparse.ArgumentParser:
    doc = sys.modules["__main__"].__doc__ or model_cls.__doc__
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", type=int, default=None, metavar="P_ID",
                   help="Prompt index (line of --prompts). Default: every prompt")
    p.add_argument("--ref_id", type=int, default=None,
                   help="Reference image <ref_dir>/<REF_ID:04d>_0.png. Default: the prompt's own index")
    p.add_argument("--sigma", type=float, nargs="+", default=None, metavar="S",
                   help="Inject mode: change x0 once, at the first step with noise level <= S (e.g. 0.9). "
                        "Without it: swap mode (the reference phase goes into the starting noise). Several values "
                        "sweep, one folder each")
    p.add_argument("--sdedit", type=float, nargs="+", default=None, metavar="S",
                   help="Classic SDEdit baseline (flow models): start from the reference's own latent noised to the "
                        "first level <= S, (1 - s) ref + s noise (same noise as the other modes), and sample from "
                        "there with the prompt. Several values sweep, one folder each. Excludes --sigma")
    p.add_argument("--lambda", dest="lam", type=float, nargs="+", default=[1.0],
                   help="How far to move the phase toward the reference's: 0 = none, 1 = the reference's (default). "
                        "Several values sweep, one folder each")
    p.add_argument("--pairs", nargs="+", default=None, metavar="P:R",
                   help="Prompt:reference pairs to run in one process (instead of --prompt / --ref_id)")
    p.add_argument("--chroma_direct", action="store_true",
                   help="Inject mode: move only the luminance VAE(gray(.)) of x0, toward the gray reference's; keep "
                        "the prompt's colour d = x0 - VAE(gray(decode(x0)))")
    p.add_argument("--lowpass", type=float, default=None, metavar="C",
                   help="Inject mode: scale the phase move per frequency by exp(-(r/C)^2), r the normalized frequency "
                        "(1 = Nyquist): only low frequencies (layout, motion) take the reference's phase, detail "
                        "keeps x0's. e.g. 0.25. Default: all frequencies")
    p.add_argument("--chroma_blur", type=float, default=0.0, metavar="STD",
                   help="With --chroma_direct: Gaussian-blur the kept colour d (std in grid pixels) so it carries no "
                        "prompt edges (which otherwise show as a second, ghosted image). 0 = off")
    p.add_argument("--chroma_guided", type=int, default=0, metavar="R",
                   help="With --chroma_direct: guided-filter the kept colour d with the new (reference-phase) "
                        "luminance as guide, radius R grid pixels, so colour edges follow the reference's. 0 = off")
    p.add_argument("--guided_eps", type=float, default=1e-3,
                   help="Guided filter regularizer (in squared grid units; smaller = colour follows the guide's "
                        "edges more closely)")
    p.add_argument("--inject_amp", action="store_true",
                   help="Inject mode: also move x0's amplitude toward the reference's ring-RMS envelope (the earlier "
                        "behaviour). Default: phase only, x0 keeps its own amplitude spectrum")
    p.add_argument("--keep_dc", action=argparse.BooleanOptionalAction, default=True,
                   help="Inject mode: x0 keeps its own zero frequency (per-channel mean), since its phase is only a "
                        "sign and the reference's would flip channel means (dark or desaturated images). Default on; "
                        "--no-keep_dc lets the zero frequency take the reference's phase too")
    p.add_argument("--seed", type=int, default=42, help="Run k of prompt P uses seed + P + k")
    p.add_argument("--num_seeds", type=int, default=1, help="Runs per prompt")
    p.add_argument("--prompts", type=Path, default=model_cls.prompts)
    p.add_argument("--ref_dir", type=Path, default=None,
                   help=f"Folder of references <i:04d>_0{model_cls.ref_ext} (default: {model_cls.ref_dir})")
    p.add_argument("--out_dir", type=Path, default=None,
                   help="Default: outputs/advanced_baselines/<model>/<mode>. With a sweep: <out_dir>/<mode>")
    p.add_argument("--steps", type=int, default=None, help=f"Sampling steps (default {model_cls.steps})")
    p.add_argument("--guidance", type=float, default=None, help=f"Guidance scale (default {model_cls.guidance})")
    p.add_argument("--model", default=None, help=f"Model id or path (default {model_cls.model_id})")
    p.add_argument("--height", type=int, default=model_cls.height)
    p.add_argument("--width", type=int, default=model_cls.width)
    p.add_argument("--skip_existing", action="store_true", help="Skip outputs that already exist")
    p.add_argument("--device", default="cuda")
    model_cls.add_args(p)
    return p


def mode_tag(sigma, lam, chroma_direct, inject_amp=False, keep_dc=False, chroma_blur=0.0, chroma_guided=0,
             guided_eps=1e-3, lowpass=None, sdedit=False) -> str:
    if sdedit:
        return f"sdedit_s{sigma:g}"
    if sigma is None:
        return f"swap_l{lam:g}"
    return (f"inject_s{sigma:g}_l{lam:g}" + ("_cd" if chroma_direct else "")
            + (f"_cb{chroma_blur:g}" if chroma_blur > 0 else "")
            + (f"_cg{chroma_guided}" + (f"e{guided_eps:g}" if guided_eps != 1e-3 else "") if chroma_guided > 0 else "")
            + ("" if inject_amp else "_ph") + ("_dc" if keep_dc else "")
            + ("" if lowpass is None else f"_lp{lowpass:g}"))


def main(model_cls):
    parser = build_parser(model_cls)
    args = parser.parse_args()
    sdedit = args.sdedit is not None
    if sdedit and (args.sigma is not None or args.chroma_direct or args.inject_amp or args.lowpass is not None):
        parser.error("--sdedit is its own mode: drop --sigma and the inject options")
    if sdedit and model_cls.kind != "flow":
        parser.error("--sdedit is implemented for flow-matching models")
    sigmas = args.sdedit if sdedit else ([None] if args.sigma is None else args.sigma)
    if any(s is not None and not 0.0 < s < 1.0 for s in sigmas):
        parser.error("--sigma / --sdedit must be in (0, 1)")
    if args.chroma_direct and args.sigma is None:
        parser.error("--chroma_direct only applies in inject mode; pass --sigma")
    if (args.chroma_blur > 0 or args.chroma_guided > 0) and not args.chroma_direct:
        parser.error("--chroma_blur / --chroma_guided filter the colour kept by --chroma_direct; pass it too")
    if args.lowpass is not None and (args.sigma is None or args.lowpass <= 0):
        parser.error("--lowpass needs inject mode (--sigma) and a value > 0")
    if args.chroma_blur < 0 or args.chroma_guided < 0:
        parser.error("--chroma_blur / --chroma_guided must be >= 0")
    if args.inject_amp and args.sigma is None:
        parser.error("--inject_amp only applies in inject mode; pass --sigma")
    if any(lam < 0 for lam in args.lam):
        parser.error("--lambda must be >= 0")
    if args.pairs and (args.prompt is not None or args.ref_id is not None):
        parser.error("--pairs sets the prompt and reference; drop --prompt / --ref_id")
    if args.steps is None:
        args.steps = model_cls.steps
    if args.guidance is None:
        args.guidance = model_cls.guidance
    args.model = args.model or model_cls.model_id
    args.ref_dir = Path(args.ref_dir or ROOT / model_cls.ref_dir)
    base = Path(args.out_dir or ROOT / "outputs" / "advanced_baselines" / model_cls.name)
    settings = [(s, lam) for s in sigmas for lam in ([1.0] if sdedit else args.lam)]
    # One folder per (sigma, lambda); with a single setting and an explicit --out_dir, that folder is --out_dir itself.
    out_dirs = {(s, lam): base if (args.out_dir and len(settings) == 1) else base / (mode_tag(s, lam, args.chroma_direct, args.inject_amp, args.keep_dc, args.chroma_blur, args.chroma_guided, args.guided_eps, args.lowpass, sdedit) + model_cls.tag_suffix(args))
                for s, lam in settings}
    if any(d.resolve() == args.ref_dir.resolve() for d in out_dirs.values()):
        parser.error("--out_dir must differ from --ref_dir")

    prompts = load_prompts(args.prompts)
    if args.pairs:
        jobs = [tuple(int(v) for v in pr.split(":")) for pr in args.pairs]
    else:
        jobs = [(p, p if args.ref_id is None else args.ref_id)
                for p in (range(len(prompts)) if args.prompt is None else [args.prompt])]
    set_seed(args.seed)
    model = model_cls(args, torch.device(args.device))

    ref_cache = {}

    def reference(r: int, inject: bool) -> torch.Tensor:
        """The reference's grid (inject mode: x_phi, of the gray reference with --chroma_direct), cached."""
        gray = inject and args.chroma_direct
        key = (r, inject)
        if key not in ref_cache:
            path = args.ref_dir / f"{r:04d}_0{model.ref_ext}"
            if not path.exists():
                raise FileNotFoundError(f"reference not found: {path}")
            with torch.no_grad():
                px = model.load_reference(path)
                grid = model.encode(gray_pixels(px) if gray else px).float().cpu()
            if len(ref_cache) > 4:
                ref_cache.clear()
            ref_cache[key] = phase_image(grid, model.fft_dims) if inject else grid
        return ref_cache[key]

    for p, r in jobs:
        for k in range(args.num_seeds):
            seed = args.seed + p + k
            name = f"p{p:04d}_r{r:04d}_seed{seed}{model.out_ext}"
            for (sigma, lam), out_dir in out_dirs.items():
                if args.skip_existing and (out_dir / name).exists():
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                ref = reference(r, inject=sigma is not None and not sdedit)
                noise = model.noise_grid(seed, 1)
                model.inject_level = None
                with torch.inference_mode():
                    if sigma is None:
                        images = model.generate(prompts[p], swap_phase(noise, ref, lam, model.fft_dims))
                    elif sdedit:
                        with patch_scheduler_sdedit(model, ref, noise, sigma):
                            images = model.generate(prompts[p], noise)
                    else:
                        gray_fn = model.gray_latent if args.chroma_direct else None
                        hook = Inject(ref, lam, gray_fn, phase_only=not args.inject_amp, keep_dc=args.keep_dc,
                                      dims=model.fft_dims, chroma_blur=args.chroma_blur,
                                      chroma_guided=args.chroma_guided, guided_eps=args.guided_eps, lowpass=args.lowpass)
                        with patch_scheduler(model, hook, sigma):
                            images = model.generate(prompts[p], noise)
                if sigma is not None and model.inject_level is None:
                    raise RuntimeError(f"no step reached noise level <= {sigma}; nothing was injected")
                model.save(images[0], out_dir / name)
                if hasattr(model, "after_save"):  # optional per-run extras (e.g. run_flux.py --spectrum)
                    model.after_save(out_dir, name)
                rec = {"file": name, "prompt_index": p, "ref_index": r, "seed": seed, "prompt": prompts[p],
                       "mode": "sdedit" if sdedit else "swap" if sigma is None else "inject", "lambda": lam, "sigma": sigma,
                       "inject_level": model.inject_level, "chroma_direct": args.chroma_direct,
                       "inject_amp": args.inject_amp, "keep_dc": args.keep_dc,
                       "chroma_blur": args.chroma_blur, "chroma_guided": args.chroma_guided,
                       "guided_eps": args.guided_eps, "lowpass": args.lowpass,
                       "steps": args.steps, "guidance": args.guidance, "model": model_cls.name,
                       **getattr(model, "extra_metadata", {})}
                with open(out_dir / "metadata.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                lvl = "" if model.inject_level is None else f" (injected at {model.inject_level:.4f})"
                print(f"{model_cls.name} prompt={p} ref={r} seed={seed}{lvl} -> {out_dir / name}", flush=True)
