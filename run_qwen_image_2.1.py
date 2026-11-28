"""Run Qwen-Image-2.1 on every prompt in austhetic-4k-eval.txt.

Needs the `qi` conda env (diffusers from git main, transformers >= 5.17):
    conda activate qi

Latents are created here (not by the pipeline) from a seeded generator, so each
prompt's starting noise is reproducible: prompt i uses seed `base_seed + i`.

Qwen-Image-2.1 is a 7B single-stream DiT with a Qwen3-VL 8B text encoder (~33 GB in
bf16). Its VAE is new: 64 latent channels at 1/16 resolution, reading RGBA. The
transformer takes latents unpatched, so a 1024x1024 image is a (64, 64, 64) latent:
the same 262,144 values (noise norm 512) as Qwen-Image's (16, 128, 128).
The model is meant to run without CFG (--true_cfg_scale 1, the default).

By default the noise's Fourier phase is replaced by the phase of a reference image's
latent (--no_phase turns this off and uses plain noise): prompt i uses
<ref_dir>/{i:04d}_0.png (e.g. outputs/qwen_image21/0181_0.png for prompt 181).
The noise keeps its own amplitude spectrum, so its per-channel energy is unchanged.

Usage:
    python run_qwen_image_2.1.py --seed 42 --no_phase --out_dir outputs/qwen_image21   # plain noise
    python run_qwen_image_2.1.py --seed 42 --ref_dir outputs/qwen_image21 --out_dir outputs/qwen_image21_ref_phase
    python run_qwen_image_2.1.py --no_phase --save_latents --out_dir outputs/qwen_image21
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import QwenImage21Pipeline
from PIL import Image, ImageFilter

from utils import encode_img_qwen_image21, record_scheduler_steps, rescale_trajectory

DEFAULT_MODEL = "Qwen/Qwen-Image-2.1"
DEFAULT_PROMPTS = Path(__file__).parent / "austhetic-4k-eval.txt"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_encode(pipe, path: Path, height: int, width: int, blur_sigma: float = 0.0) -> torch.Tensor:
    """Load an image and encode it to Qwen-Image-2.1 latents, shape (1, 64, H/16, W/16).

    With blur_sigma > 0, the image is Gaussian-blurred first and the blurred copy
    is saved next to the original as <name>_blur<sigma>.png.
    """
    image = Image.open(path)
    if blur_sigma > 0.0:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
        image.save(path.with_name(f"{path.stem}_blur{blur_sigma}{path.suffix}"))
    return encode_img_qwen_image21(pipe, image, height=height, width=width)


def load_ref_latents(pipe, ref_dir: Path, idx: int, height, width, blur_sigma):
    """Encode <ref_dir>/<idx:04d>_0.png -> (1, 64, H/16, W/16). Shared by every image of the prompt."""
    path = ref_dir / f"{idx:04d}_0.png"
    if not path.exists():
        raise FileNotFoundError(f"Reference image not found: {path}")
    return load_encode(pipe, path, height, width, blur_sigma).float()


def replace_phase(noise: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Keep the amplitude of `noise`, take the phase of `ref` (2D FFT per channel)."""
    # Both inputs are real, so the half spectrum from rfft2 holds all the information.
    noise_f = torch.fft.rfft2(noise.float())
    ref_f = torch.fft.rfft2(ref.float())
    mixed = torch.polar(noise_f.abs(), torch.angle(ref_f))
    # s= restores the original width, which rfft2 halves (odd widths would otherwise come back one short).
    return torch.fft.irfft2(mixed, s=noise.shape[-2:])


def latent_size(pipe, height: int, width: int) -> tuple[int, int]:
    """Latent H/W for an image size, using the pipeline's rounding (pixels to a multiple of 32, then /16)."""
    multiple = pipe.vae_scale_factor * 2
    return 2 * (height // multiple), 2 * (width // multiple)


def unpack_latents(packed: torch.Tensor, lat_h: int, lat_w: int) -> torch.Tensor:
    """(..., H/16 * W/16, 64) -> (..., 64, H/16, W/16): inverse of QwenImage21Pipeline._pack_latents."""
    return packed.transpose(-1, -2).unflatten(-1, (lat_h, lat_w))


def make_latents(pipe, seed, height, width, batch_size, device, dtype, ref_latents=None):
    """Initial N(0, 1) noise, packed to shape (B, (H/16)*(W/16), 64).

    QwenImage21Pipeline uses user-supplied latents exactly as given, so they must
    already be packed. For 2.1 packing is a plain spatial flatten (no 2x2 patches).
    Flow matching needs no sigma scaling. If `ref_latents` is given, the noise's
    phase is replaced with the reference's phase (before packing).
    """
    channels = pipe.transformer.config.in_channels  # 64: the transformer reads latents unpatched
    lat_h, lat_w = latent_size(pipe, height, width)
    generator = torch.Generator(device="cpu").manual_seed(seed)  # CPU = same noise on any GPU
    noise = torch.randn((batch_size, channels, lat_h, lat_w), generator=generator, dtype=torch.float32)
    if ref_latents is not None:
        noise = replace_phase(noise, ref_latents.cpu())
    packed = pipe._pack_latents(noise, batch_size, channels, lat_h, lat_w)
    return packed.to(device, dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/qwen_image21"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_images_per_prompt", type=int, default=1)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--true_cfg_scale", type=float, default=1.0,
                        help="CFG; the model is meant to run without it (1). >1 also needs --negative_prompt")
    parser.add_argument("--negative_prompt", default=None)
    parser.add_argument("--height", type=int, default=1024, help="Native resolution is 2048")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--no_kv_cache", action="store_true",
                        help="Recompute the text tokens every step. Same quality, slower; samples differ slightly")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--offload",
        choices=["model", "sequential", "none"],
        default="model",
        help="model: move whole components to GPU when used (needs ~20 GB); "
        "sequential: lowest memory, very slow; none: keep everything on GPU (needs ~36 GB)",
    )
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save all latents, x_T to x_0, as <out_dir>/latents/<i:04d>.pt, shape (steps+1, B, 64, H/16, W/16)",
    )
    parser.add_argument(
        "--rescale", type=float, default=None, metavar="C",
        help="With --save_latents: save trajectories rescaled so the clean latent is C times larger "
        "and the noise is unchanged (see utils.rescale_trajectory). Images are not affected",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose images already exist")
    parser.add_argument(
        "--ref_dir", type=Path, default=Path("outputs/qwen_image21"),
        help="Prompt i takes its noise phase from <ref_dir>/<i:04d>_0.png",
    )
    parser.add_argument("--no_phase", action="store_true", help="Use plain noise, without the reference phase")
    parser.add_argument("--ref_blur", type=float, default=0.0, help="Gaussian blur radius for the reference image")
    args = parser.parse_args()
    if args.rescale is not None and not args.save_latents:
        parser.error("--rescale only changes the saved latents, so it needs --save_latents")
    if args.rescale is not None and args.rescale <= 0:
        parser.error("--rescale must be positive")

    set_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    pipe = QwenImage21Pipeline.from_pretrained(args.model, torch_dtype=dtype)
    if pipe.config.get("sample_sigmas") is not None:
        # The model's own schedule overrides num_inference_steps, which would break --steps.
        raise ValueError(f"{args.model} defines sample_sigmas; --steps would be ignored")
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
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_latents:
        (args.out_dir / "latents").mkdir(exist_ok=True)
    lat_h, lat_w = latent_size(pipe, args.height, args.width)

    metadata = []
    sigmas = None  # noise level of each saved step, 1 -> 0; the same for every prompt
    for idx, prompt in enumerate(prompts):
        prompt_seed = args.seed + idx
        names = [f"{idx:04d}_{k}.png" for k in range(args.num_images_per_prompt)]
        metadata.append({"index": idx, "prompt": prompt, "seed": prompt_seed, "files": names})

        if args.skip_existing and all((args.out_dir / n).exists() for n in names):
            continue

        ref_latents = None
        if not args.no_phase:
            ref_latents = load_ref_latents(pipe, args.ref_dir, idx, args.height, args.width, args.ref_blur)
        latents = make_latents(
            pipe, prompt_seed, args.height, args.width, args.num_images_per_prompt, device, dtype, ref_latents
        )

        with torch.inference_mode(), record_scheduler_steps(pipe.scheduler) as states:
            out = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                true_cfg_scale=args.true_cfg_scale,
                height=args.height,
                width=args.width,
                num_inference_steps=args.steps,
                num_images_per_prompt=args.num_images_per_prompt,
                latents=latents,
                use_kv_cache=not args.no_kv_cache,
            )
        images = out.images
        if args.save_latents:
            if len(states) != args.steps:
                raise RuntimeError(f"recorded {len(states)} scheduler steps, expected {args.steps}")
            packed = torch.cat([latents.cpu()[None], torch.stack(states).to(latents.dtype)])  # x_T first
            trajectory = unpack_latents(packed, lat_h, lat_w)  # (steps+1, B, 64, H/16, W/16)
            sigmas = pipe.scheduler.sigmas.float().cpu()  # (steps+1,), set by this call
            if len(sigmas) != len(trajectory):
                raise RuntimeError(f"got {len(sigmas)} sigmas for {len(trajectory)} saved steps")
            if args.rescale is not None:
                trajectory = rescale_trajectory(trajectory, sigmas, args.rescale)
            torch.save(trajectory, args.out_dir / "latents" / f"{idx:04d}.pt")

        for img, name in zip(images, names):
            img.save(args.out_dir / name)  # RGBA: the VAE decodes an alpha channel
        print(f"[{idx + 1}/{len(prompts)}] seed={prompt_seed} {prompt[:70]}", flush=True)

    run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "args": run_info,
            # Saved trajectories were multiplied by rescale / (1 + (rescale - 1) * sigma) per step.
            "rescale": args.rescale,
            "sigmas": None if sigmas is None else [round(s, 6) for s in sigmas.tolist()],
            "samples": metadata,
        }, f, indent=2)


if __name__ == "__main__":
    main()
