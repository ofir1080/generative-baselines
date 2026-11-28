"""Run FLUX.2 [klein] 4B on every prompt in austhetic-4k-eval.txt.

Latents are created here (not by the pipeline) from a seeded generator, so each
prompt's starting noise is reproducible: prompt i uses seed `base_seed + i`.

By default the noise's Fourier phase is replaced by the phase of a reference image's
latent (--no_phase turns this off and uses plain noise): prompt i uses
<ref_dir>/{i:04d}_0.png (e.g. outputs/flux2_klein/0181_0.png for prompt 181).
The phase swap is done on the VAE's spatial grid (32 x H/8 x W/8, before 2x2 patchifying),
and the noise keeps its own amplitude spectrum, so its per-channel energy is unchanged.

Latents live in the transformer's space: 2x2-patchified and batch-norm normalized,
shape (B, 128, H/16, W/16). --save_latents saves x_T..x_0 in that space.

Needs a diffusers build with Flux2KleinPipeline (newer than 0.35).

Usage:
    python run_flux2_klein.py --seed 42 --no_phase --out_dir outputs/flux2_klein   # plain noise
    python run_flux2_klein.py --seed 42 --ref_dir outputs/flux2_klein --out_dir outputs/flux2_klein_ref_phase
    python run_flux2_klein.py --no_phase --model black-forest-labs/FLUX.2-klein-base-4B --steps 50 --guidance_scale 4.0
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import Flux2KleinPipeline
from PIL import Image, ImageFilter

from utils import encode_img_flux2, patchify_flux2, record_scheduler_steps, unpatchify_flux2

DEFAULT_MODEL = "black-forest-labs/FLUX.2-klein-4B"
DEFAULT_PROMPTS = Path(__file__).parent / "austhetic-4k-eval.txt"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_ref_latents(vae, ref_dir: Path, idx: int, height, width, blur_sigma) -> torch.Tensor:
    """Encode <ref_dir>/<idx:04d>_0.png -> (1, 128, H/16, W/16). Shared by every image of the prompt.

    With blur_sigma > 0, the image is Gaussian-blurred first and the blurred copy
    is saved next to the original as <name>_blur<sigma>.png.
    """
    path = ref_dir / f"{idx:04d}_0.png"
    if not path.exists():
        raise FileNotFoundError(f"Reference image not found: {path}")
    image = Image.open(path).convert("RGB")
    if blur_sigma > 0.0:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
        image.save(path.with_name(f"{path.stem}_blur{blur_sigma}{path.suffix}"))
    return encode_img_flux2(vae, image, height, width).float()


def replace_phase(noise: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Keep the amplitude of `noise`, take the phase of `ref`. Both (B, 128, h, w), patchified.

    The 2D FFT runs per channel on the unpatchified (32, 2h, 2w) grid, so frequencies are
    those of the actual spatial layout, then the result is patchified back.
    """
    noise_f = torch.fft.fft2(unpatchify_flux2(noise.float()))
    ref_f = torch.fft.fft2(unpatchify_flux2(ref.float()))
    mixed = torch.polar(noise_f.abs(), torch.angle(ref_f))
    # Both inputs are real, so the mixed spectrum is Hermitian and the inverse is real.
    return patchify_flux2(torch.fft.ifft2(mixed).real)


def make_latents(pipe, seed, height, width, batch_size, device, dtype, ref_latents=None):
    """Initial N(0, 1) noise, shape (B, 128, H/16, W/16), as Flux2KleinPipeline expects `latents`."""
    channels = pipe.vae.config.latent_channels * 4  # 32 VAE channels, 2x2-patchified
    scale = pipe.vae_scale_factor * 2
    shape = (batch_size, channels, height // scale, width // scale)
    generator = torch.Generator(device="cpu").manual_seed(seed)  # CPU = same noise on any GPU
    latents = torch.randn(shape, generator=generator, dtype=torch.float32)

    if ref_latents is not None:
        latents = replace_phase(latents, ref_latents.cpu())

    return latents.to(device, dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/flux2_klein"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_images_per_prompt", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4, help="4 for the distilled model, 50 for base")
    parser.add_argument(
        "--guidance_scale", type=float, default=1.0,
        help="CFG scale; ignored by the distilled model (use ~4.0 for base)",
    )
    parser.add_argument("--height", type=int, default=1024, help="Multiple of 16")
    parser.add_argument("--width", type=int, default=1024, help="Multiple of 16")
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save all latents, x_T to x_0, as <out_dir>/latents/<i:04d>.pt, shape (steps+1, B, 128, H/16, W/16)",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose images already exist")
    parser.add_argument(
        "--ref_dir", type=Path, default=Path("outputs/flux2_klein"),
        help="Prompt i takes its noise phase from <ref_dir>/<i:04d>_0.png",
    )
    parser.add_argument("--no_phase", action="store_true", help="Use plain noise, without the reference phase")
    parser.add_argument("--ref_blur", type=float, default=0.0, help="Gaussian blur radius for the reference image")
    args = parser.parse_args()

    if args.height % 16 or args.width % 16:
        raise ValueError("--height and --width must be multiples of 16")
    # Outputs share names with the references, so writing into ref_dir would overwrite them.
    if not args.no_phase and args.out_dir.resolve() == args.ref_dir.resolve():
        raise ValueError("--out_dir must differ from --ref_dir")

    set_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)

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
            ref_latents = load_ref_latents(pipe.vae, args.ref_dir, idx, args.height, args.width, args.ref_blur)
        latents = make_latents(
            pipe, prompt_seed, args.height, args.width, args.num_images_per_prompt, device, dtype, ref_latents
        )

        with torch.inference_mode(), record_scheduler_steps(pipe.scheduler) as states:
            out = pipe(
                prompt=prompt,
                height=args.height,
                width=args.width,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                max_sequence_length=args.max_sequence_length,
                num_images_per_prompt=args.num_images_per_prompt,
                latents=latents,
            )

        if args.save_latents:
            if len(states) != args.steps:
                raise RuntimeError(f"recorded {len(states)} scheduler steps, expected {args.steps}")
            # Tokens are in raster order: (B, h*w, 128) -> (B, 128, h, w).
            b, c, h, w = latents.shape
            tokens = torch.stack(states)  # (steps, B, h*w, 128)
            grid = tokens.view(len(states), b, h, w, c).permute(0, 1, 4, 2, 3)
            trajectory = torch.cat([latents.cpu()[None], grid.to(latents.dtype)])  # x_T first
            torch.save(trajectory, args.out_dir / "latents" / f"{idx:04d}.pt")

        for img, name in zip(out.images, names):
            img.save(args.out_dir / name)
        print(f"[{idx + 1}/{len(prompts)}] seed={prompt_seed} {prompt[:70]}")

    run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"args": run_info, "samples": metadata}, f, indent=2)


if __name__ == "__main__":
    main()
