"""Run SDXL on every prompt in austhetic-4k-eval.txt.

Latents are created here (not by the pipeline) from a seeded generator, so each
prompt's starting noise is reproducible: prompt i uses seed `base_seed + i`.

By default the noise's Fourier phase is replaced by the phase of a reference image's
latent (--no_phase turns this off and uses plain noise): prompt i uses <ref_dir>/{i:04d}_0.png (e.g. outputs/sdxl/0181_0.png for prompt 181).
The noise keeps its own amplitude spectrum, so its per-channel energy is unchanged.

Usage:
    python run_sdxl.py --seed 42 --ref_dir outputs/sdxl --out_dir outputs/sdxl_ref_phase
    python run_sdxl.py --seed 42 --no_phase --out_dir outputs/sdxl   # plain noise
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image, ImageFilter

from utils import encode_img_sdxl

DEFAULT_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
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
    """Load an image and encode it to SDXL latents, shape (1, 4, H/8, W/8).

    With blur_sigma > 0, the image is Gaussian-blurred first and the blurred copy
    is saved next to the original as <name>_blur<sigma>.png.
    """
    image = Image.open(path).convert("RGB")
    if blur_sigma > 0.0:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
        image.save(path.with_name(f"{path.stem}_blur{blur_sigma}{path.suffix}"))
    return encode_img_sdxl(pipe, image, height=height, width=width)


def load_ref_latents(pipe, ref_dir: Path, idx: int, height, width, blur_sigma):
    """Encode <ref_dir>/<idx:04d>_0.png -> (1, 4, H/8, W/8). Shared by every image of the prompt."""
    path = ref_dir / f"{idx:04d}_0.png"
    if not path.exists():
        raise FileNotFoundError(f"Reference image not found: {path}")
    return load_encode(pipe, path, height, width, blur_sigma).float()


def replace_phase(noise: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Keep the amplitude of `noise`, take the phase of `ref` (2D FFT per channel)."""
    noise_f = torch.fft.fft2(noise.float())
    ref_f = torch.fft.fft2(ref.float())
    mixed = torch.polar(noise_f.abs(), torch.angle(ref_f))
    # Both inputs are real, so the mixed spectrum is Hermitian and the inverse is real.
    return torch.fft.ifft2(mixed).real


def make_latents(pipe, seed, height, width, batch_size, device, dtype, ref_latents=None):
    """Initial Gaussian noise in latent space, shape (B, C, H/8, W/8).

    The pipeline scales these by scheduler.init_noise_sigma itself, so we
    pass plain N(0, 1) noise. If `ref_latents` is given, the noise's phase is
    replaced with the reference's phase.
    """
    channels = pipe.unet.config.in_channels
    scale = pipe.vae_scale_factor
    shape = (batch_size, channels, height // scale, width // scale)
    generator = torch.Generator(device="cpu").manual_seed(seed)  # CPU = same noise on any GPU
    latents = torch.randn(shape, generator=generator, dtype=torch.float32)

    if ref_latents is not None:
        latents = replace_phase(latents, ref_latents.cpu())

    return latents.to(device, dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/sdxl"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_images_per_prompt", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--negative_prompt", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save all latents, x_T to x_0, as <out_dir>/latents/<i:04d>.pt, shape (steps+1, B, 4, H/8, W/8)",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose images already exist")
    parser.add_argument(
        "--ref_dir", type=Path, default=Path("outputs/sdxl"),
        help="Prompt i takes its noise phase from <ref_dir>/<i:04d>_0.png",
    )
    parser.add_argument("--no_phase", action="store_true", help="Use plain noise, without the reference phase")
    parser.add_argument("--ref_blur", type=float, default=0.0, help="Gaussian blur radius for the reference image")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.float16

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model, torch_dtype=dtype, variant="fp16", use_safetensors=True
    ).to(device)
    pipe.set_progress_bar_config(disable=True)

    # Outputs share names with the references, so writing into ref_dir would overwrite them.
    if not args.no_phase and args.out_dir.resolve() == args.ref_dir.resolve():
        raise ValueError("--out_dir must differ from --ref_dir")

    prompts = load_prompts(args.prompts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_latents:
        (args.out_dir / "latents").mkdir(exist_ok=True)

    metadata = []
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

        with torch.inference_mode():
            out = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                height=args.height,
                width=args.width,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                num_images_per_prompt=args.num_images_per_prompt,
                latents=latents,
            )
        images = out.images
        if args.save_latents:
            torch.save(out.intermediate_latents, args.out_dir / "latents" / f"{idx:04d}.pt")

        for img, name in zip(images, names):
            img.save(args.out_dir / name)
        print(f"[{idx + 1}/{len(prompts)}] seed={prompt_seed} {prompt[:70]}")

    run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"args": run_info, "samples": metadata}, f, indent=2)


if __name__ == "__main__":
    main()
