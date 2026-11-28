"""Run Qwen-Image on every prompt in austhetic-4k-eval.txt.

Latents are created here (not by the pipeline) from a seeded generator, so each
prompt's starting noise is reproducible: prompt i uses seed `base_seed + i`.

Qwen-Image (~20B transformer + 7B text encoder, ~58 GB in bf16) does not fit on
one 48 GB GPU, so by default components are moved to the GPU only while in use
(--offload model).

By default the noise's Fourier phase is replaced by the phase of a reference image's
latent (--no_phase turns this off and uses plain noise): prompt i uses
<ref_dir>/{i:04d}_0.png (e.g. outputs/qwen_image/0181_0.png for prompt 181).
The noise keeps its own amplitude spectrum, so its per-channel energy is unchanged.
--ref_id r makes every prompt take its phase from <ref_dir>/{r:04d}_0.png instead (mixing prompt and reference).

  --lambda_phase l   the phase is interpolated between the noise's (l=0) and the reference's (l=1),
                     along the shorter arc of the circle. An integer l = N > 1 sweeps lambda over
                     linspace(lambda_min, lambda_max, N), one subfolder <out_dir>/lambda_<value:.3f> per value
  --lambda_min a     bottom of that sweep (default 0)
  --lambda_max m     top of that sweep (default 1). m > 1 extrapolates past the reference phase:
                     lambda=2 gives phase_ref + (phase_ref - phase_noise)

Usage:
    python run_qwen_image.py --seed 42 --ref_dir outputs/qwen_image --out_dir outputs/qwen_image_ref_phase
    python run_qwen_image.py --seed 42 --no_phase --out_dir outputs/qwen_image   # plain noise
    # one prompt, many seeds, with the model's x0 prediction at every step
    python run_qwen_image.py --prompt_index 10 --num_seeds 1 --save_latents --save_x0 --out_dir outputs/qwen_image_ref_phase_sample10_x0
    python run_qwen_image.py --no_phase --save_latents --rescale 1.9 --out_dir outputs/qwen_image_rescaled
    # prompt 10 with the phase of reference image 181, half-way between noise and reference phase
    python run_qwen_image.py --prompt_index 10 --ref_id 181 --lambda_phase 0.5 --out_dir outputs/qwen_image_p10_ref181_lam0.5
    # 10 lambdas over [0, 2] -> <out_dir>/lambda_0.000 ... lambda_2.000
    python run_qwen_image.py --prompt_index 10 --num_seeds 4 --lambda_phase 10 --lambda_max 2 --out_dir outputs/qwen_image_lam0-2_sample10
"""

import argparse
import functools
import inspect
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import QwenImagePipeline
from PIL import Image, ImageFilter

from utils import encode_img_qwen_image, record_scheduler_steps, record_x0_predictions, rescale_trajectory

DEFAULT_MODEL = "Qwen/Qwen-Image"
DEFAULT_PROMPTS = Path(__file__).parent / "austhetic-4k-eval.txt"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


_PATCHED = "_drops_unknown_kwargs"


def _drop_unknown_kwargs_class(cls):
    """Subclass of an attention processor class whose __call__ ignores kwargs it doesn't accept.

    Works around diffusers builds where the Qwen-Image pipeline/transformer pass
    extra kwargs (e.g. `do_classifier_free_guidance`) the processor doesn't take.
    functools.wraps keeps the original signature visible, because diffusers'
    Attention.forward reads it to decide which kwargs to forward.
    """
    original = cls.__call__
    params = inspect.signature(original).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return None  # already accepts anything
    allowed = set(params)

    @functools.wraps(original)
    def __call__(self, *args, **kwargs):
        return original(self, *args, **{k: v for k, v in kwargs.items() if k in allowed})

    return type(cls.__name__, (cls,), {"__call__": __call__, _PATCHED: True})


def patch_attn_processors(transformer) -> int:
    """Patch every attention module's processor in place. Returns how many were patched."""
    patched_classes = {}
    count = 0
    for module in transformer.modules():
        proc = getattr(module, "processor", None)
        if proc is None or not callable(proc) or getattr(proc, _PATCHED, False):
            continue
        cls = type(proc)
        if cls not in patched_classes:
            patched_classes[cls] = _drop_unknown_kwargs_class(cls)
        if patched_classes[cls] is not None:
            proc.__class__ = patched_classes[cls]
            count += 1
    return count


def load_encode(pipe, path: Path, height: int, width: int, blur_sigma: float = 0.0) -> torch.Tensor:
    """Load an image and encode it to Qwen-Image latents, shape (1, 16, H/8, W/8).

    With blur_sigma > 0, the image is Gaussian-blurred first and the blurred copy
    is saved next to the original as <name>_blur<sigma>.png.
    """
    image = Image.open(path).convert("RGB")
    if blur_sigma > 0.0:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
        image.save(path.with_name(f"{path.stem}_blur{blur_sigma}{path.suffix}"))
    return encode_img_qwen_image(pipe, image, height=height, width=width)


def load_ref_latents(pipe, ref_dir: Path, idx: int, height, width, blur_sigma):
    """Encode <ref_dir>/<idx:04d>_0.png -> (1, 16, H/8, W/8). Shared by every image of the prompt."""
    path = ref_dir / f"{idx:04d}_0.png"
    if not path.exists():
        raise FileNotFoundError(f"Reference image not found: {path}")
    return load_encode(pipe, path, height, width, blur_sigma).float()


def replace_phase(noise: torch.Tensor, ref: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    """Keep the amplitude of `noise`, take the phase of `ref` (2D FFT per channel).

    With `lam` != 1, the phase is phase_noise + lam * d, where d = phase_ref - phase_noise wrapped
    to [-pi, pi) (the shorter arc): lam=0 is the noise's phase, lam=1 the reference's, lam > 1
    extrapolates past the reference.
    """
    # Both inputs are real, so the half spectrum from rfft2 holds all the information.
    noise_f = torch.fft.rfft2(noise.float())
    ref_f = torch.fft.rfft2(ref.float())
    noise_phase, ref_phase = torch.angle(noise_f), torch.angle(ref_f)
    if lam != 1.0:
        diff = torch.remainder(ref_phase - noise_phase + torch.pi, 2 * torch.pi) - torch.pi
        ref_phase = noise_phase + lam * diff
    # (With lam != 1, the few self-conjugate bins (DC, Nyquist) whose phases differ by pi get a non-real
    # value; irfft2 keeps only its real part.)
    mixed = torch.polar(noise_f.abs(), ref_phase)
    # s= restores the original width, which rfft2 halves (odd widths would otherwise come back one short).
    return torch.fft.irfft2(mixed, s=noise.shape[-2:])


def unpack_latents(packed: torch.Tensor, lat_h: int, lat_w: int) -> torch.Tensor:
    """(..., (H/16)*(W/16), 64) -> (..., 16, H/8, W/8): inverse of QwenImagePipeline._pack_latents."""
    *lead, _, c4 = packed.shape
    c = c4 // 4
    x = packed.reshape(-1, lat_h // 2, lat_w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(*lead, c, lat_h, lat_w)


def make_latents(pipe, seed, height, width, batch_size, device, dtype, ref_latents=None, lambda_phase=1.0):
    """Initial N(0, 1) noise, packed to shape (B, (H/16)*(W/16), 64).

    QwenImagePipeline uses user-supplied latents exactly as given, so they
    must already be packed into 2x2 patches (unlike FluxPipeline, which packs
    them itself). Flow matching needs no sigma scaling. If `ref_latents` is
    given, the noise's phase is replaced with the reference's phase (before packing),
    interpolated from the noise's phase by `lambda_phase`.
    """
    channels = pipe.transformer.config.in_channels // 4  # 64 packed -> 16 latent channels
    # Latent H/W must be divisible by 2 for packing (same rule the pipeline uses).
    lat_h = 2 * (height // (pipe.vae_scale_factor * 2))
    lat_w = 2 * (width // (pipe.vae_scale_factor * 2))
    generator = torch.Generator(device="cpu").manual_seed(seed)  # CPU = same noise on any GPU
    noise = torch.randn((batch_size, channels, lat_h, lat_w), generator=generator, dtype=torch.float32)
    if ref_latents is not None:
        noise = replace_phase(noise, ref_latents.cpu(), lambda_phase)
    packed = pipe._pack_latents(noise, batch_size, channels, lat_h, lat_w)
    return packed.to(device, dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/qwen_image_ref_phase"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_images_per_prompt", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--true_cfg_scale", type=float, default=4.0, help="CFG; <=1 disables it")
    parser.add_argument("--negative_prompt", default=" ", help="CFG only runs when a negative prompt is set")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--offload",
        choices=["model", "sequential", "none"],
        default="model",
        help="model: move whole components to GPU when used (fits 48 GB); "
        "sequential: lowest memory, very slow; none: keep everything on GPU (needs ~60 GB+)",
    )
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save all latents, x_T to x_0, as <out_dir>/latents/<i:04d>.pt, shape (steps+1, B, 16, H/8, W/8)",
    )
    parser.add_argument(
        "--rescale", type=float, default=None, metavar="C",
        help="With --save_latents: save trajectories rescaled so the clean latent is C times larger "
        "and the noise is unchanged (see rescale_trajectory). 1.9 matches FLUX's final norm. "
        "Images are not affected",
    )
    parser.add_argument(
        "--save_x0", action="store_true",
        help="Also save the model's predicted x0 at every step as <out_dir>/x0_pred/<i:04d>.pt, "
             "shape (steps, B, 16, H/8, W/8), float32; entry s is predicted from latent s (not rescaled)",
    )
    parser.add_argument(
        "--prompt_index", type=int, default=None,
        help="Run only this prompt, --num_seeds times. Run k uses seed + prompt_index + k and is saved as "
             "<k:04d>_0.png / latents/<k:04d>.pt; every run takes its phase from <ref_dir>/<prompt_index:04d>_0.png (or --ref_id)",
    )
    parser.add_argument("--num_seeds", type=int, default=1, help="Runs per prompt with --prompt_index")
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose images already exist")
    parser.add_argument(
        "--ref_dir", type=Path, default=Path("outputs/qwen_image"),
        help="Prompt i takes its noise phase from <ref_dir>/<i:04d>_0.png",
    )
    parser.add_argument("--no_phase", action="store_true", help="Use plain noise, without the reference phase")
    parser.add_argument("--ref_blur", type=float, default=0.0, help="Gaussian blur radius for the reference image")
    parser.add_argument(
        "--ref_id", type=int, default=None,
        help="Take the phase from <ref_dir>/<ref_id:04d>_0.png for every prompt, instead of the prompt's own "
             "reference (default: the prompt's index)",
    )
    parser.add_argument(
        "--lambda_phase", type=float, default=1.0,
        help="Interpolate the phase between the noise's (0.0) and the reference's (1.0), along the shorter arc. "
             "An integer N > 1 sweeps lambda over linspace(--lambda_min, --lambda_max, N), saving each value "
             "in <out_dir>/lambda_<value:.3f>",
    )
    parser.add_argument("--lambda_min", type=float, default=0.0, help="Bottom of the --lambda_phase N sweep")
    parser.add_argument(
        "--lambda_max", type=float, default=1.0,
        help="Top of the --lambda_phase N sweep. Values > 1 extrapolate past the reference phase",
    )
    args = parser.parse_args()
    if args.lambda_phase < 0.0:
        parser.error("--lambda_phase must be >= 0")
    if args.lambda_phase > 1.0 and not args.lambda_phase.is_integer():
        parser.error("--lambda_phase > 1 is a number of sweep points and must be an integer")
    if (args.lambda_min != 0.0 or args.lambda_max != 1.0) and args.lambda_phase <= 1.0:
        parser.error("--lambda_min / --lambda_max set the range of a sweep; also pass --lambda_phase N (N > 1 sweep points)")
    if not 0.0 <= args.lambda_min < args.lambda_max:
        parser.error("need 0 <= --lambda_min < --lambda_max")
    if args.ref_id is not None and args.ref_id < 0:
        parser.error("--ref_id must be >= 0")
    if args.no_phase and (args.lambda_phase != 1.0 or args.ref_id is not None):
        parser.error("--lambda_phase / --ref_id modify the phase swap; drop --no_phase")
    if args.rescale is not None and not args.save_latents:
        parser.error("--rescale only changes the saved latents, so it needs --save_latents")
    if args.rescale is not None and args.rescale <= 0:
        parser.error("--rescale must be positive")

    set_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    pipe = QwenImagePipeline.from_pretrained(args.model, torch_dtype=dtype)
    print(f"Wrapped {patch_attn_processors(pipe.transformer)} attention processors")
    if args.offload == "model":
        pipe.enable_model_cpu_offload(device=device)
    elif args.offload == "sequential":
        pipe.enable_sequential_cpu_offload(device=device)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    # Outputs share names with the references, so writing into ref_dir would overwrite them.
    if not args.no_phase and args.out_dir.resolve() == args.ref_dir.resolve():
        raise ValueError("--out_dir must differ from --ref_dir")

    prompts = load_prompts(args.prompts)

    # One run per lambda: a single value writes to out_dir, a sweep to out_dir/lambda_<value>.
    if args.lambda_phase > 1.0:
        lambdas = [float(v) for v in np.linspace(args.lambda_min, args.lambda_max, int(args.lambda_phase))]
        run_dirs = [args.out_dir / f"lambda_{lam:.3f}" for lam in lambdas]
        print(f"lambda_phase sweep: {[round(v, 4) for v in lambdas]}")
    else:
        lambdas, run_dirs = [args.lambda_phase], [args.out_dir]
    for run_dir in run_dirs:
        run_dir.mkdir(parents=True, exist_ok=True)
        if True: # args.save_latents:
            (run_dir / "latents").mkdir(exist_ok=True)
        if args.save_x0:
            (run_dir / "x0_pred").mkdir(exist_ok=True)

    # Same latent H/W as make_latents.
    lat_h = 2 * (args.height // (pipe.vae_scale_factor * 2))
    lat_w = 2 * (args.width // (pipe.vae_scale_factor * 2))

    metadata = []
    sigmas = None  # noise level of each saved step, 1 -> 0; the same for every prompt
    # jobs: (output index, prompt index, seed)
    if args.prompt_index is None:
        jobs = [(idx, idx, args.seed + idx) for idx in range(len(prompts))]
    else:
        p = args.prompt_index
        jobs = [(k, p, args.seed + p + k) for k in range(args.num_seeds)]

    ref_cache = {}
    for out_idx, idx, prompt_seed in jobs:
        prompt = prompts[idx]
        names = [f"{out_idx:04d}_{k}.png" for k in range(args.num_images_per_prompt)]
        ref_idx = None if args.no_phase else (idx if args.ref_id is None else args.ref_id)
        metadata.append({"index": out_idx, "prompt_index": idx, "ref_index": ref_idx, "prompt": prompt,
                         "seed": prompt_seed, "files": names})

        # Every lambda uses the same seed, so the runs differ only in the phase interpolation.
        for lam, run_dir in zip(lambdas, run_dirs):
            if args.skip_existing and all((run_dir / n).exists() for n in names):
                continue

            ref_latents = None
            if not args.no_phase:
                if ref_idx not in ref_cache:
                    ref_cache = {ref_idx: load_ref_latents(pipe, args.ref_dir, ref_idx, args.height, args.width,
                                                           args.ref_blur)}
                ref_latents = ref_cache[ref_idx]
            latents = make_latents(
                pipe, prompt_seed, args.height, args.width, args.num_images_per_prompt, device, dtype, ref_latents,
                lambda_phase=lam,
            )

            with torch.inference_mode(), record_scheduler_steps(pipe.scheduler) as states, \
                    record_x0_predictions(pipe.scheduler) as x0_preds:
                out = pipe(
                    prompt=prompt,
                    negative_prompt=args.negative_prompt,
                    true_cfg_scale=args.true_cfg_scale,
                    height=args.height,
                    width=args.width,
                    num_inference_steps=args.steps,
                    max_sequence_length=args.max_sequence_length,
                    num_images_per_prompt=args.num_images_per_prompt,
                    latents=latents,
                )
            images = out.images
            if args.save_latents:
                if len(states) != args.steps:
                    raise RuntimeError(f"recorded {len(states)} scheduler steps, expected {args.steps}")
                packed = torch.cat([latents.cpu()[None], torch.stack(states).to(latents.dtype)])  # x_T first
                trajectory = unpack_latents(packed, lat_h, lat_w)  # (steps+1, B, 16, H/8, W/8)
                sigmas = pipe.scheduler.sigmas.float().cpu()  # (steps+1,), set by this call
                if len(sigmas) != len(trajectory):
                    raise RuntimeError(f"got {len(sigmas)} sigmas for {len(trajectory)} saved steps")
                if args.rescale is not None:
                    trajectory = rescale_trajectory(trajectory, sigmas, args.rescale)
                torch.save(trajectory, run_dir / "latents" / f"{out_idx:04d}.pt")

            if args.save_x0:
                torch.save(unpack_latents(torch.stack(x0_preds), lat_h, lat_w), run_dir / "x0_pred" / f"{out_idx:04d}.pt")

            for img, name in zip(images, names):
                img.save(run_dir / name)
            lam_info = f" lambda={lam:.3f}" if len(lambdas) > 1 else ""
            print(f"[{out_idx + 1}/{len(jobs)}]{lam_info} prompt={idx} ref={ref_idx} seed={prompt_seed} {prompt[:70]}")

    for lam, run_dir in zip(lambdas, run_dirs):
        run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        if len(lambdas) > 1:
            run_info["lambda_sweep_points"] = int(args.lambda_phase)
            run_info["lambda_phase"] = lam  # the value used in this folder
        with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump({
                "args": run_info,
                # Saved trajectories were multiplied by rescale / (1 + (rescale - 1) * sigma) per step.
                "rescale": args.rescale,
                "sigmas": None if sigmas is None else [round(s, 6) for s in sigmas.tolist()],
                "samples": metadata,
            }, f, indent=2)


if __name__ == "__main__":
    main()
