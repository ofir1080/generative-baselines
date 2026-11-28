"""Run FLUX on every prompt in austhetic-4k-eval.txt.

Latents are created here (not by the pipeline) from a seeded generator, so each
prompt's starting noise is reproducible: prompt i uses seed `base_seed + i`.

By default the noise's Fourier phase is replaced by the phase of a reference image's
latent (--no_phase turns this off and uses plain noise): prompt i uses
<ref_dir>/{i:04d}_0.png (e.g. outputs/flux/0181_0.png for prompt 181).
--ref_id r makes every prompt take its phase from <ref_dir>/{r:04d}_0.png instead (mixing prompt and reference).
The noise keeps its own amplitude spectrum, so its per-channel energy is unchanged.

Variants of the phase swap (all off by default, which gives the full swap above):
  --phase_frac p     only a random fraction p of the frequency bins takes the reference phase
  --phase_band lo hi only bins with radial frequency lo <= r < hi (cycles per latent frame) take it
  --lambda_phase l   the swapped bins take a phase interpolated between the noise's (l=0) and the
                     reference's (l=1), along the shorter arc of the circle. An integer l = N > 1 sweeps
                     lambda over linspace(lambda_min, lambda_max, N), one subfolder <out_dir>/lambda_<value:.3f> per value
  --lambda_min a     bottom of that sweep (default 0)
  --lambda_max m     top of that sweep (default 1). m > 1 extrapolates past the reference phase:
                     lambda=2 gives phase_ref + (phase_ref - phase_noise)
  --fresh_noise f    afterwards, a share f of the energy is replaced by independent N(0, 1) noise
  --start_sigma s    sampling starts at noise level s instead of 1: the initial latent is used as the
                     state at sigma=s and the default schedule is followed from there (fewer steps)
  --start_amp c      the initial latent is multiplied by c at the very end (phases unchanged, also works with
                     --no_phase). c=1 is the default; c < 1 shrinks the start amplitude

Usage:
    python run_flux.py --seed 42 --ref_dir outputs/flux --out_dir outputs/flux_ref_phase
    python run_flux.py --seed 42 --no_phase --out_dir outputs/flux   # plain noise
    # one prompt, many seeds: prompt 10 with 20 seeds, files 0000_0.png ... 0019_0.png
    python run_flux.py --prompt_index 10 --num_seeds 20 --save_latents --out_dir outputs/flux_ref_phase_sample10
    python run_flux.py --no_phase --model black-forest-labs/FLUX.1-schnell --steps 4 --guidance_scale 0 --max_sequence_length 256
    # partial swaps and a later start, prompt 10 seed 52
    python run_flux.py --prompt_index 10 --phase_frac 0.75 --save_x0 --out_dir outputs/flux_ref_phase_p0.75_sample10_x0
    python run_flux.py --prompt_index 10 --phase_band 0 16 --save_x0 --out_dir outputs/flux_ref_phase_low16_sample10_x0
    python run_flux.py --prompt_index 10 --lambda_phase 0.5 --save_x0 --out_dir outputs/flux_ref_phase_lam0.5_sample10_x0
    # lambda sweep 0, 0.25, ..., 1 -> outputs/flux_ref_phase_lamsweep_sample10/lambda_0.000 ... lambda_1.000
    python run_flux.py --prompt_index 10 --num_seeds 8 --lambda_phase 5 --out_dir outputs/flux_ref_phase_lamsweep_sample10
    # 10 lambdas over [0, 2] (0, 0.222, ..., 2)
    python run_flux.py --prompt_index 10 --lambda_phase 10 --lambda_max 2 --out_dir outputs/flux_ref_phase_lam0-2_sample10
    # prompt 10 with the phase of reference image 181
    python run_flux.py --prompt_index 10 --ref_id 181 --num_seeds 8 --out_dir outputs/flux_p10_ref181
    python run_flux.py --prompt_index 10 --fresh_noise 0.25 --save_x0 --out_dir outputs/flux_ref_phase_fresh0.25_sample10_x0
    python run_flux.py --prompt_index 10 --start_sigma 0.6 --save_x0 --out_dir outputs/flux_ref_phase_start0.6_sample10_x0
    # start amplitude scan: prompt 10, 8 seeds (files 0000_0.png ... 0007_0.png, same seeds as the c=1 run)
    python run_flux.py --prompt_index 10 --num_seeds 8 --start_amp 0.5 --save_latents --out_dir outputs/flux_ref_phase_amp0.5_sample10
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import FluxPipeline
from diffusers.pipelines.flux.pipeline_flux import calculate_shift
from PIL import Image, ImageFilter

from utils import encode_img_flux, record_scheduler_steps, record_x0_predictions

DEFAULT_MODEL = "black-forest-labs/FLUX.1-dev"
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
    """Load an image and encode it to FLUX latents, shape (1, 16, H/8, W/8).

    With blur_sigma > 0, the image is Gaussian-blurred first and the blurred copy
    is saved next to the original as <name>_blur<sigma>.png.
    """
    image = Image.open(path).convert("RGB")
    if blur_sigma > 0.0:
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
        image.save(path.with_name(f"{path.stem}_blur{blur_sigma}{path.suffix}"))
    return encode_img_flux(pipe, image, height=height, width=width)


def load_ref_latents(pipe, ref_dir: Path, idx: int, height, width, blur_sigma):
    """Encode <ref_dir>/<idx:04d>_0.png -> (1, 16, H/8, W/8). Shared by every image of the prompt."""
    path = ref_dir / f"{idx:04d}_0.png"
    if not path.exists():
        raise FileNotFoundError(f"Reference image not found: {path}")
    return load_encode(pipe, path, height, width, blur_sigma).float()


def replace_phase(noise: torch.Tensor, ref: torch.Tensor, mask: torch.Tensor | None = None,
                  lam: float = 1.0) -> torch.Tensor:
    """Keep the amplitude of `noise`, take the phase of `ref` (2D FFT per channel).

    With `mask` (bool, (H, W), symmetric under k -> -k), only those bins take the reference
    phase; the others keep the noise's own phase.
    With `lam` < 1, the swapped bins take phase_noise + lam * d, where d = phase_ref - phase_noise
    wrapped to [-pi, pi) (the shorter arc): lam=0 is the noise's phase, lam=1 the reference's,
    lam > 1 extrapolates past the reference.
    """
    noise_f = torch.fft.fft2(noise.float())
    ref_f = torch.fft.fft2(ref.float())
    noise_phase, ref_phase = torch.angle(noise_f), torch.angle(ref_f)
    if lam != 1.0:
        diff = torch.remainder(ref_phase - noise_phase + torch.pi, 2 * torch.pi) - torch.pi
        ref_phase = noise_phase + lam * diff
    phase = ref_phase if mask is None else torch.where(mask, ref_phase, noise_phase)
    mixed = torch.polar(noise_f.abs(), phase)
    # Both inputs are real and the mask is symmetric, so the mixed spectrum is Hermitian and the inverse is real.
    # (With lam < 1, the few self-conjugate bins (DC, Nyquist) whose phases differ by pi get a non-real value;
    # .real keeps its real part.)
    return torch.fft.ifft2(mixed).real


def phase_mask(h, w, frac=1.0, band=None, generator=None):
    """Bool (h, w): the FFT bins that take the reference phase, or None for all of them.

    band = (lo, hi) keeps radial frequencies lo <= r < hi, in cycles per latent frame.
    frac < 1 keeps each bin with probability frac, the same bins for every channel.
    Bins k and -k are always chosen together, so the swapped spectrum stays Hermitian.
    """
    if frac >= 1.0 and band is None:
        return None
    fy = torch.fft.fftfreq(h)[:, None] * h
    fx = torch.fft.fftfreq(w)[None, :] * w
    mask = torch.ones(h, w, dtype=torch.bool)
    if band is not None:
        r = (fx ** 2 + fy ** 2).sqrt()
        mask &= (r >= band[0]) & (r < band[1])
    if frac < 1.0:
        u = torch.rand(h, w, generator=generator)
        u_neg = torch.roll(torch.flip(u, (0, 1)), (1, 1), (0, 1))  # u_neg[k] = u[-k]
        iy, ix = torch.arange(h)[:, None], torch.arange(w)[None, :]
        own, neg = iy * w + ix, ((h - iy) % h) * w + (w - ix) % w
        u = torch.where(own <= neg, u, u_neg)  # of each pair {k, -k}, both use the draw of the lower index
        mask &= u < frac
    return mask


def start_schedule(pipe, steps: int, start_sigma: float, image_seq_len: int):
    """Sigmas to pass as FluxPipeline(sigmas=...) so that sampling starts at noise level `start_sigma`.

    The pipeline shifts whatever sigmas it gets (resolution-dependent shift with mu), so these are
    pre-inverted: after the shift the schedule is [start_sigma] followed by the steps of the default
    `steps`-step schedule that lie below it. Returns (sigmas to pass, resulting noise levels).
    """
    cfg = pipe.scheduler.config
    if not cfg.get("use_dynamic_shifting", False) or cfg.get("time_shift_type", "exponential") != "exponential":
        raise ValueError("--start_sigma assumes the scheduler's exponential dynamic shifting (FLUX.1)")
    mu = calculate_shift(
        image_seq_len,
        cfg.get("base_image_seq_len", 256),
        cfg.get("max_image_seq_len", 4096),
        cfg.get("base_shift", 0.5),
        cfg.get("max_shift", 1.15),
    )
    default = np.linspace(1.0, 1 / steps, steps)  # what the pipeline uses when no sigmas are given
    shifted = np.exp(mu) / (np.exp(mu) + (1 / default - 1))
    shifted = np.concatenate([[start_sigma], shifted[shifted < start_sigma - 1e-6]])
    return 1 / (1 + np.exp(mu) * (1 / shifted - 1)), shifted


def make_latents(pipe, seed, height, width, batch_size, device, dtype, ref_latents=None,
                 phase_frac=1.0, phase_band=None, lambda_phase=1.0, fresh_noise=0.0, start_amp=1.0):
    """Initial Gaussian noise in latent space, shape (B, 16, H/8, W/8).

    Returned unpacked; pack them with `pipe._pack_latents` before calling the
    pipeline (FluxPipeline passes user-supplied latents through unpacked). Flow matching starts from plain N(0, 1),
    so no sigma scaling is needed. If `ref_latents` is given, the noise's phase
    is replaced with the reference's phase (only in the bins chosen by phase_frac / phase_band,
    interpolated from the noise's phase by lambda_phase),
    then a share `fresh_noise` of the energy is replaced by independent noise.
    Finally everything is multiplied by `start_amp` (1 = unchanged).
    """
    channels = pipe.transformer.config.in_channels // 4  # 64 packed -> 16 latent channels
    # Latent H/W must be divisible by 2 for packing (same rule the pipeline uses).
    lat_h = 2 * (height // (pipe.vae_scale_factor * 2))
    lat_w = 2 * (width // (pipe.vae_scale_factor * 2))
    shape = (batch_size, channels, lat_h, lat_w)
    generator = torch.Generator(device="cpu").manual_seed(seed)  # CPU = same noise on any GPU
    latents = torch.randn(shape, generator=generator, dtype=torch.float32)

    if ref_latents is not None:
        # The mask and the fresh noise are drawn after the main noise, so the noise is the same as without them.
        mask = phase_mask(lat_h, lat_w, phase_frac, phase_band, generator)
        latents = replace_phase(latents, ref_latents.cpu(), mask, lambda_phase)
        if fresh_noise > 0.0:
            fresh = torch.randn(shape, generator=generator, dtype=torch.float32)
            latents = (1 - fresh_noise) ** 0.5 * latents + fresh_noise ** 0.5 * fresh

    if start_amp != 1.0:
        latents = latents * start_amp
    return latents.to(device, dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/flux"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_images_per_prompt", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=3.5, help="Distilled guidance (FLUX.1-dev)")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--max_sequence_length", type=int, default=512, help="T5 tokens (use 256 for schnell)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save all latents, x_T to x_0, as <out_dir>/latents/<i:04d>.pt, shape (steps+1, B, 16, H/8, W/8); fewer steps with --start_sigma",
    )
    parser.add_argument(
        "--save_x0", action="store_true",
        help="Also save the model's predicted x0 at every step as <out_dir>/x0_pred/<i:04d>.pt, "
             "shape (steps, B, 16, H/8, W/8); entry s is predicted from latent s of the trajectory "
             "(fewer steps with --start_sigma)",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose images already exist")
    parser.add_argument(
        "--ref_dir", type=Path, default=Path("outputs/flux"),
        help="Prompt i takes its noise phase from <ref_dir>/<i:04d>_0.png",
    )
    parser.add_argument(
        "--ref_id", type=int, default=None,
        help="Take the phase from <ref_dir>/<ref_id:04d>_0.png for every prompt, instead of the prompt's own "
             "reference (default: the prompt's index)",
    )
    parser.add_argument("--no_phase", action="store_true", help="Use plain noise, without the reference phase")
    parser.add_argument(
        "--prompt_index", type=int, default=None,
        help="Run only this prompt, --num_seeds times. Run k uses seed + prompt_index + k and is saved as "
             "<k:04d>_0.png / latents/<k:04d>.pt; every run takes its phase from <ref_dir>/<prompt_index:04d>_0.png (or --ref_id)",
    )
    parser.add_argument("--num_seeds", type=int, default=1, help="Runs per prompt with --prompt_index")
    parser.add_argument("--ref_blur", type=float, default=0.0, help="Gaussian blur radius for the reference image")
    parser.add_argument(
        "--phase_frac", type=float, default=1.0,
        help="Fraction of FFT bins (chosen at random, the same for every channel) that take the reference "
             "phase; the others keep the noise's own phase",
    )
    parser.add_argument(
        "--phase_band", type=float, nargs=2, default=None, metavar=("LO", "HI"),
        help="Only bins with radial frequency LO <= r < HI, in cycles per latent frame "
             "(0 to ~91 at 1024px), take the reference phase",
    )
    parser.add_argument(
        "--lambda_phase", type=float, default=1.0,
        help="Interpolate the phase of the swapped bins between the noise's (0.0) and the reference's (1.0), "
             "along the shorter arc. An integer N > 1 sweeps lambda over linspace(--lambda_min, --lambda_max, N), saving "
             "each value in <out_dir>/lambda_<value:.3f>",
    )
    parser.add_argument(
        "--lambda_min", type=float, default=0.0,
        help="Bottom of the --lambda_phase N sweep",
    )
    parser.add_argument(
        "--lambda_max", type=float, default=1.0,
        help="Top of the --lambda_phase N sweep. Values > 1 extrapolate past the reference phase",
    )
    parser.add_argument(
        "--fresh_noise", type=float, default=0.0,
        help="After the phase swap, replace this share of the energy by independent N(0, 1) noise: "
             "x_T = sqrt(1 - f) * swapped + sqrt(f) * fresh",
    )
    parser.add_argument(
        "--start_sigma", type=float, default=1.0,
        help="Noise level to start sampling at. Below 1, the initial latent is used as the state at this "
             "sigma, followed by the steps of the default --steps schedule below it",
    )
    parser.add_argument(
        "--start_amp", type=float, default=1.0,
        help="Multiply the initial latent by this factor after the phase swap / fresh noise (phases unchanged). "
             "Also works with --no_phase",
    )
    args = parser.parse_args()
    if args.start_amp <= 0.0:
        parser.error("--start_amp must be > 0")
    if not 0.0 < args.phase_frac <= 1.0:
        parser.error("--phase_frac must be in (0, 1]")
    if args.lambda_phase < 0.0:
        parser.error("--lambda_phase must be >= 0")
    if args.lambda_phase > 1.0 and not args.lambda_phase.is_integer():
        parser.error("--lambda_phase > 1 is a number of sweep points and must be an integer")
    if (args.lambda_min != 0.0 or args.lambda_max != 1.0) and args.lambda_phase <= 1.0:
        parser.error("--lambda_min / --lambda_max set the range of a sweep; also pass --lambda_phase N (N > 1 sweep points)")
    if not 0.0 <= args.lambda_min < args.lambda_max:
        parser.error("need 0 <= --lambda_min < --lambda_max")
    if not 0.0 <= args.fresh_noise <= 1.0:
        parser.error("--fresh_noise must be in [0, 1]")
    if not 0.0 < args.start_sigma <= 1.0:
        parser.error("--start_sigma must be in (0, 1]")
    if args.no_phase and (args.phase_frac < 1.0 or args.phase_band is not None or args.lambda_phase != 1.0
                          or args.fresh_noise > 0.0 or args.ref_id is not None):
        parser.error("--phase_frac / --phase_band / --lambda_phase / --fresh_noise / --ref_id modify the phase "
                     "swap; drop --no_phase")
    if args.ref_id is not None and args.ref_id < 0:
        parser.error("--ref_id must be >= 0")

    set_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    pipe = FluxPipeline.from_pretrained(args.model, torch_dtype=dtype).to(device)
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
        if args.save_latents:
            (run_dir / "latents").mkdir(exist_ok=True)
        if args.save_x0:
            (run_dir / "x0_pred").mkdir(exist_ok=True)

    # Sampling schedule: the pipeline default, or one that starts at --start_sigma.
    sigmas, num_steps, schedule = None, args.steps, None
    if args.start_sigma < 1.0:
        image_seq_len = (args.height // (pipe.vae_scale_factor * 2)) * (args.width // (pipe.vae_scale_factor * 2))
        sigmas, schedule = start_schedule(pipe, args.steps, args.start_sigma, image_seq_len)
        num_steps = len(sigmas)
        print(f"start_sigma={args.start_sigma}: {num_steps} steps, noise levels {np.round(schedule, 4).tolist()}")

    metadata = []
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
                phase_frac=args.phase_frac, phase_band=args.phase_band, lambda_phase=lam,
                fresh_noise=args.fresh_noise,
                start_amp=args.start_amp,
            )

            b, c, h, w = latents.shape
            packed = pipe._pack_latents(latents, b, c, h, w)  # (B, h/2*w/2, 4c)
            with torch.inference_mode(), record_scheduler_steps(pipe.scheduler) as states, \
                    record_x0_predictions(pipe.scheduler) as x0_preds:
                out = pipe(
                    prompt=prompt,
                    height=args.height,
                    width=args.width,
                    num_inference_steps=num_steps,
                    sigmas=sigmas,
                    guidance_scale=args.guidance_scale,
                    max_sequence_length=args.max_sequence_length,
                    num_images_per_prompt=args.num_images_per_prompt,
                    latents=packed,
                )
            images = out.images
            if args.save_latents:
                if len(states) != num_steps:
                    raise RuntimeError(f"recorded {len(states)} scheduler steps, expected {num_steps}")
                steps = [pipe._unpack_latents(t, args.height, args.width, pipe.vae_scale_factor) for t in states]
                trajectory = torch.cat([latents.cpu()[None], torch.stack(steps).to(latents.dtype)])  # x_T first
                torch.save(trajectory, run_dir / "latents" / f"{out_idx:04d}.pt")

            if args.save_x0:
                preds = [pipe._unpack_latents(t, args.height, args.width, pipe.vae_scale_factor) for t in x0_preds]
                torch.save(torch.stack(preds), run_dir / "x0_pred" / f"{out_idx:04d}.pt")  # float32

            for img, name in zip(images, names):
                img.save(run_dir / name)
            lam_info = f" lambda={lam:.3f}" if len(lambdas) > 1 else ""
            print(f"[{out_idx + 1}/{len(jobs)}]{lam_info} prompt={idx} ref={ref_idx} seed={prompt_seed} {prompt[:70]}")

    for lam, run_dir in zip(lambdas, run_dirs):
        run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        if len(lambdas) > 1:
            run_info["lambda_sweep_points"] = int(args.lambda_phase)
            run_info["lambda_phase"] = lam  # the value used in this folder
        if schedule is not None:
            run_info["noise_levels"] = [round(float(s), 6) for s in schedule]  # the sigmas actually sampled at
        with open(run_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump({"args": run_info, "samples": metadata}, f, indent=2)


if __name__ == "__main__":
    main()
