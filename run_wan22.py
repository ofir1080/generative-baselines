"""Run Wan2.2-T2V-A14B on every prompt in austhetic-4k-eval.txt.

Latents are created here (not by the pipeline) from a seeded generator, so each
prompt's starting noise is reproducible: prompt i uses seed `base_seed + i`.

By default the noise's temporal Fourier phase is replaced by the phase of a
reference video's latent (--no_phase turns this off and uses plain noise):
prompt i uses <ref_dir>/{i:04d}_0.mp4 (e.g. outputs/wan22/0181_0.mp4 for prompt 181).
By default the FFT runs over the latent time axis only (T' = (num_frames - 1) / 4 + 1),
separately for every channel and spatial position; --phase_3d uses the 3D (t, h, w) FFT instead. The noise keeps its own amplitude spectrum.

Wan2.2-A14B has two 14B experts (high-noise and low-noise), ~29 GB each in bf16.
By default components are moved to the GPU only while in use (--offload model).

Usage:
    python run_wan22.py --seed 42 --no_phase --out_dir outputs/wan22   # plain noise
    python run_wan22.py --seed 42 --ref_dir outputs/wan22 --out_dir outputs/wan22_ref_phase
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanPipeline
from PIL import Image

from utils import encode_video_wan

DEFAULT_MODEL = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
DEFAULT_PROMPTS = Path(__file__).parent / "davis-2017-obj1-val.txt"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def save_video(frames: np.ndarray, path: Path, fps: int) -> None:
    """frames: (T, H, W, 3) float in [0, 1] -> .mp4."""
    t, h, w, _ = frames.shape
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame in (frames * 255).round().clip(0, 255).astype(np.uint8):
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def load_video(path: Path, num_frames: int, height: int, width: int) -> list:
    """First `num_frames` frames, center-cropped to width:height aspect -> list of PIL images."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < num_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < num_frames:
        raise ValueError(f"{path} has {len(frames)} frames, need {num_frames}")
    out = []
    for f in frames:
        h, w = f.shape[:2]
        cw, ch = min(w, round(h * width / height)), min(h, round(w * height / width))
        left, top = (w - cw) // 2, (h - ch) // 2
        out.append(Image.fromarray(f[top : top + ch, left : left + cw]))
    return out


def load_ref_latents(pipe, ref_dir: Path, idx: int, num_frames, height, width):
    """Encode <ref_dir>/<idx:04d>_0.mp4 -> (1, 16, T', H/8, W/8). Shared by every video of the prompt."""
    path = ref_dir / f"{idx:04d}_0.mp4"
    if not path.exists():
        raise FileNotFoundError(f"Reference video not found: {path}")
    return encode_video_wan(pipe, load_video(path, num_frames, height, width), height, width).float()


def replace_phase(noise: torch.Tensor, ref: torch.Tensor, dims=(2,)) -> torch.Tensor:
    """Keep the amplitude of `noise`, take the phase of `ref`; FFT over `dims` of (B, C, T, H, W).

    dims=(2,) is the temporal phase only; dims=(2, 3, 4) is the full 3D (t, h, w) phase.
    """
    noise_f = torch.fft.fftn(noise.float(), dim=dims)
    ref_f = torch.fft.fftn(ref.float(), dim=dims)
    mixed = torch.polar(noise_f.abs(), torch.angle(ref_f))
    # Both inputs are real, so the mixed spectrum is Hermitian and the inverse is real.
    return torch.fft.ifftn(mixed, dim=dims).real


def make_latents(pipe, seed, num_frames, height, width, batch_size, ref_latents=None, phase_dims=(2,)):
    """Initial N(0, 1) noise, shape (B, 16, T', H/8, W/8). Flow matching needs no sigma scaling.

    If `ref_latents` is given, the noise's phase over `phase_dims` is replaced with the reference's.
    """
    channels = pipe.transformer.config.in_channels
    t = (num_frames - 1) // pipe.vae_scale_factor_temporal + 1
    s = pipe.vae_scale_factor_spatial
    shape = (batch_size, channels, t, height // s, width // s)
    generator = torch.Generator(device="cpu").manual_seed(seed)  # CPU = same noise on any GPU
    latents = torch.randn(shape, generator=generator, dtype=torch.float32)
    if ref_latents is not None:
        latents = replace_phase(latents, ref_latents.cpu(), phase_dims)
    return latents  # the pipeline moves it to the device, in float32


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/wan22"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_videos_per_prompt", type=int, default=1)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=4.0, help="CFG for the high-noise expert")
    parser.add_argument("--guidance_scale_2", type=float, default=3.0, help="CFG for the low-noise expert")
    parser.add_argument("--negative_prompt", default=None)
    parser.add_argument("--height", type=int, default=480, help="480 or 720")
    parser.add_argument("--width", type=int, default=832, help="832 or 1280")
    parser.add_argument("--num_frames", type=int, default=81, help="Must be 4k + 1")
    parser.add_argument("--fps", type=int, default=16, help="Frame rate of the saved .mp4")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--offload",
        choices=["model", "sequential", "none"],
        default="model",
        help="model: move whole components to GPU when used (fits 48 GB at 480p); "
        "sequential: lowest memory, very slow; none: keep everything on GPU (needs ~80 GB+)",
    )
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save all latents, x_T to x_0, as <out_dir>/latents/<i:04d>.pt, shape (steps+1, B, 16, T', H/8, W/8)",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose videos already exist")
    parser.add_argument(
        "--ref_dir", type=Path, default=Path("outputs/wan22"),
        help="Prompt i takes its noise phase from <ref_dir>/<i:04d>_0.mp4",
    )
    parser.add_argument(
        "--phase_3d", action="store_true",
        help="Transfer the full 3D (t, h, w) phase instead of the temporal phase only",
    )
    parser.add_argument("--no_phase", action="store_true", help="Use plain noise, without the reference phase")
    args = parser.parse_args()

    if (args.num_frames - 1) % 4 != 0:
        parser.error("--num_frames must be 4k + 1 (e.g. 81)")
    if args.height % 16 or args.width % 16:
        parser.error("--height and --width must be multiples of 16")
    # Outputs share names with the references, so writing into ref_dir would overwrite them.
    if not args.no_phase and args.out_dir.resolve() == args.ref_dir.resolve():
        parser.error("--out_dir must differ from --ref_dir")

    set_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    # The VAE runs in fp32, as in the official Wan examples.
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(args.model, vae=vae, torch_dtype=dtype)
    if args.offload == "model":
        pipe.enable_model_cpu_offload(device=device)
    elif args.offload == "sequential":
        pipe.enable_sequential_cpu_offload(device=device)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=False)

    prompts = load_prompts(args.prompts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_latents:
        (args.out_dir / "latents").mkdir(exist_ok=True)

    metadata = []
    for idx, prompt in enumerate(prompts):
        prompt_seed = args.seed + idx
        names = [f"{idx:04d}_{k}.mp4" for k in range(args.num_videos_per_prompt)]
        metadata.append({"index": idx, "prompt": prompt, "seed": prompt_seed, "files": names})

        if args.skip_existing and all((args.out_dir / n).exists() for n in names):
            continue

        ref_latents = None
        if not args.no_phase:
            ref_latents = load_ref_latents(pipe, args.ref_dir, idx, args.num_frames, args.height, args.width)
        latents = make_latents(
            pipe, prompt_seed, args.num_frames, args.height, args.width, args.num_videos_per_prompt, ref_latents,
            phase_dims=(2, 3, 4) if args.phase_3d else (2,),
        )

        # Stock diffusers has no `intermediate_latents`, so collect x_T ... x_0 with a step callback.
        trajectory = [latents.clone()]

        def collect(_pipe, _step, _t, kwargs):
            trajectory.append(kwargs["latents"].detach().float().cpu())
            return kwargs

        with torch.inference_mode():
            out = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance_scale,
                guidance_scale_2=args.guidance_scale_2,
                num_videos_per_prompt=args.num_videos_per_prompt,
                latents=latents,
                callback_on_step_end=collect if args.save_latents else None,
                callback_on_step_end_tensor_inputs=["latents"],
                output_type="np",
            )
        if args.save_latents:
            torch.save(torch.stack(trajectory), args.out_dir / "latents" / f"{idx:04d}.pt")

        for video, name in zip(out.frames, names):  # video: (T, H, W, 3) in [0, 1]
            save_video(video, args.out_dir / name, args.fps)
        print(f"[{idx + 1}/{len(prompts)}] seed={prompt_seed} {prompt[:70]}", flush=True)

    run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"args": run_info, "samples": metadata}, f, indent=2)


if __name__ == "__main__":
    main()
