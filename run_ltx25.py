"""Run LTX-2.5 text-to-video (video only) on every prompt in davis-2017-obj1-val.txt.

LTX-2.5 is a joint audio-video model: its transformer always denoises an audio
stream alongside the video. This script keeps only the video and saves .mp4
files without sound.

Needs diffusers from GitHub main, so it runs in its own conda env, `ltx` (installing
that into `pl` would replace the patched diffusers 0.35.1 the other scripts use):
    conda activate ltx && python run_ltx25.py ...
The model repo is gated: accept the license at
https://huggingface.co/Lightricks/LTX-2.5-Diffusers and run `hf auth login` first.

Latents are created here (not by the pipeline) from a seeded generator, so each
prompt's starting video noise is reproducible: prompt i uses seed `base_seed + i`.
(The audio noise is drawn by the pipeline from the same seed.)

By default the noise's temporal Fourier phase is replaced by the phase of a
reference video's latent (--no_phase turns this off and uses plain noise):
prompt i uses <ref_dir>/{i:04d}_0.mp4 (e.g. outputs/ltx25/0003_0.mp4 for prompt 3).
The FFT runs over the latent time axis only (T' = (num_frames - 1) / 8 + 1), separately
for every channel and spatial position. With --spatial it instead runs as a 2D FFT over the
latent H/W axes, separately for every channel and latent frame, and with --phase_3d as a 3D FFT
over (T', H', W'). In every case the noise keeps its own amplitude spectrum.

Defaults to the distilled transformer (8 sigmas, no guidance), as recommended by
Lightricks; --full uses the full transformer with 30 steps and real guidance.

Usage:
    python run_ltx25.py --seed 42 --no_phase --out_dir outputs/ltx25   # plain noise
    python run_ltx25.py --seed 42 --ref_dir outputs/ltx25 --out_dir outputs/ltx25_ref_phase
    python run_ltx25.py --seed 42 --ref_dir outputs/ltx25 --out_dir outputs/ltx25_ref_spatial_phase --spatial
    python run_ltx25.py --seed 42 --ref_dir outputs/ltx25 --out_dir outputs/ltx25_ref_phase3d --phase_3d
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler, LTX2Pipeline, LTX2VideoTransformer3DModel
from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES

from run_wan22 import load_video, replace_phase, save_video

DEFAULT_MODEL = "Lightricks/LTX-2.5-Diffusers"
DEFAULT_PROMPTS = Path(__file__).parent / "davis-2017-obj1-val.txt"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def latent_shape(pipe, num_frames, height, width, batch_size):
    """Unpacked video latent shape (B, 128, T', H/32, W/32)."""
    t = (num_frames - 1) // pipe.vae_temporal_compression_ratio + 1
    s = pipe.vae_spatial_compression_ratio
    return (batch_size, pipe.transformer.config.in_channels, t, height // s, width // s)


def pack(pipe, latents: torch.Tensor) -> torch.Tensor:
    """(B, C, T', H', W') -> (B, T'*H'*W', C), the token layout the transformer uses."""
    return pipe._pack_latents(latents, pipe.transformer_spatial_patch_size, pipe.transformer_temporal_patch_size)


def unpack(pipe, latents: torch.Tensor, shape) -> torch.Tensor:
    """Inverse of pack: (B, S, C) -> (B, C, T', H', W')."""
    _, _, t, h, w = shape
    return pipe._unpack_latents(
        latents, t, h, w, pipe.transformer_spatial_patch_size, pipe.transformer_temporal_patch_size
    )


@torch.no_grad()
def encode_video(pipe, frames: list, height: int, width: int) -> torch.Tensor:
    """List of PIL frames -> normalized latent (1, 128, T', H/32, W/32), same space the pipeline denoises in.

    Uses the VAE's most likely latent (argmax), as LTX-2's conditioning pipelines do.
    """
    vae = pipe.vae
    pixels = pipe.video_processor.preprocess_video(frames, height=height, width=width)  # [-1, 1], (1, 3, T, H, W)
    latent = vae.encode(pixels.to(pipe._execution_device, vae.dtype)).latent_dist.mode()
    return pipe._normalize_latents(latent, vae.latents_mean, vae.latents_std, vae.config.scaling_factor)


def load_ref_latents(pipe, ref_dir: Path, idx: int, num_frames, height, width):
    """Encode <ref_dir>/<idx:04d>_0.mp4 -> (1, 128, T', H/32, W/32). Shared by every video of the prompt."""
    path = ref_dir / f"{idx:04d}_0.mp4"
    if not path.exists():
        raise FileNotFoundError(f"Reference video not found: {path}")
    return encode_video(pipe, load_video(path, num_frames, height, width), height, width).float()


def replace_spatial_phase(noise: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Keep the amplitude of `noise`, take the phase of `ref`; 2D FFT over the H/W axes (dims -2, -1)."""
    dims = (-2, -1)
    noise_f = torch.fft.fft2(noise.float(), dim=dims)
    ref_f = torch.fft.fft2(ref.float(), dim=dims)
    mixed = torch.polar(noise_f.abs(), torch.angle(ref_f))
    # Both inputs are real, so the mixed spectrum is Hermitian and the inverse is real.
    return torch.fft.ifft2(mixed, dim=dims).real


def make_latents(pipe, seed, shape, ref_latents=None, spatial=False, phase_3d=False):
    """Initial N(0, 1) video noise, unpacked (B, 128, T', H/32, W/32). Flow matching needs no sigma scaling.

    If `ref_latents` is given, the noise's phase is replaced with the reference's: temporal phase
    (FFT over T') by default, spatial phase (2D FFT over H', W') if `spatial`,
    full 3D phase (FFT over T', H', W') if `phase_3d`.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)  # CPU = same noise on any GPU
    latents = torch.randn(shape, generator=generator, dtype=torch.float32)
    if ref_latents is not None:
        if spatial:
            latents = replace_spatial_phase(latents, ref_latents.cpu())
        else:
            latents = replace_phase(latents, ref_latents.cpu(), (2, 3, 4) if phase_3d else (2,))
    return latents


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/ltx25"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_videos_per_prompt", type=int, default=1)
    parser.add_argument("--full", action="store_true", help="Full transformer, 30 steps, guidance (default: distilled)")
    parser.add_argument("--steps", type=int, default=30, help="Only with --full; distilled uses its fixed 8 sigmas")
    parser.add_argument("--height", type=int, default=544, help="Multiple of 32")
    parser.add_argument("--width", type=int, default=960, help="Multiple of 32")
    parser.add_argument("--num_frames", type=int, default=121, help="Must be 8k + 1")
    parser.add_argument("--fps", type=float, default=24.0, help="Generation and saved frame rate")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--offload",
        choices=["model", "group", "sequential", "none"],
        default="model",
        help="model: move whole components to GPU when used (~38 GB transformer, tight on 48 GB); "
        "group: stream transformer blocks to the GPU (lower memory, a bit slower); "
        "sequential: lowest memory, very slow; none: keep everything on GPU (needs ~80 GB+)",
    )
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save all video latents, x_T to x_0, as <out_dir>/latents/<i:04d>.pt, shape (steps+1, B, 128, T', H/32, W/32)",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose videos already exist")
    parser.add_argument(
        "--ref_dir", type=Path, default=Path("outputs/ltx25"),
        help="Prompt i takes its noise phase from <ref_dir>/<i:04d>_0.mp4",
    )
    parser.add_argument("--no_phase", action="store_true", help="Use plain noise, without the reference phase")
    parser.add_argument(
        "--spatial", action="store_true",
        help="Take the reference phase from a 2D FFT over the latent H/W axes (per channel and frame) "
        "instead of a 1D FFT over time",
    )
    parser.add_argument(
        "--phase_3d", action="store_true",
        help="Transfer the full 3D (t, h, w) phase instead of the temporal phase only",
    )
    args = parser.parse_args()

    if (args.num_frames - 1) % 8 != 0:
        parser.error("--num_frames must be 8k + 1 (e.g. 121)")
    if args.height % 32 or args.width % 32:
        parser.error("--height and --width must be multiples of 32")
    # Outputs share names with the references, so writing into ref_dir would overwrite them.
    if args.spatial and args.no_phase:
        parser.error("--spatial has no effect with --no_phase")
    if args.phase_3d and args.no_phase:
        parser.error("--phase_3d has no effect with --no_phase")
    if args.phase_3d and args.spatial:
        parser.error("--phase_3d and --spatial are mutually exclusive")
    if not args.no_phase:
        if args.out_dir.resolve() == args.ref_dir.resolve():
            parser.error("--out_dir must differ from --ref_dir")
        # args.out_dir = Path(f"{args.out_dir}_ref_phase")

    set_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    if args.full:
        transformer = LTX2VideoTransformer3DModel.from_pretrained(args.model, subfolder="transformer_full", dtype=dtype)
        pipe = LTX2Pipeline.from_pretrained(args.model, transformer=transformer, dtype=dtype)
        # The repo's scheduler is set up for the distilled transformer; the full one needs shifting back on.
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            pipe.scheduler.config, use_dynamic_shifting=True, shift_terminal=0.1
        )
        sampling = dict(num_inference_steps=args.steps)  # pipeline guidance defaults are the full-model values
    else:
        pipe = LTX2Pipeline.from_pretrained(args.model, dtype=dtype)
        # Distilled recipe: explicit sigma schedule, every guidance term off.
        sampling = dict(
            sigmas=DISTILLED_SIGMA_VALUES, guidance_scale=1.0, audio_guidance_scale=1.0,
            stg_scale=0.0, audio_stg_scale=0.0, modality_scale=1.0, audio_modality_scale=1.0,
        )
    if args.offload == "model":
        pipe.enable_model_cpu_offload(device=device)
    elif args.offload == "group":
        pipe.enable_group_offload(onload_device=device, offload_type="leaf_level", use_stream=True)
    elif args.offload == "sequential":
        pipe.enable_sequential_cpu_offload(device=device)
    else:
        pipe.to(device)
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)

    prompts = load_prompts(args.prompts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_latents:
        (args.out_dir / "latents").mkdir(exist_ok=True)
    shape = latent_shape(pipe, args.num_frames, args.height, args.width, args.num_videos_per_prompt)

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
        latents = make_latents(pipe, prompt_seed, shape, ref_latents, spatial=args.spatial, phase_3d=args.phase_3d)

        # Packed (3D) latents are used as given; 5D ones would be re-normalized by the pipeline as if they were
        # VAE latents. The callback records the (packed) latents after every step.
        trajectory = [pack(pipe, latents)]

        def record(_pipe, _i, _t, kwargs):
            trajectory.append(kwargs["latents"].detach().float().cpu())
            return {}

        with torch.inference_mode():
            out = pipe(
                prompt=prompt,
                negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                height=args.height,
                width=args.width,
                num_frames=args.num_frames,  # explicit, so the duration head doesn't pick a length
                frame_rate=args.fps,
                num_videos_per_prompt=args.num_videos_per_prompt,
                latents=pack(pipe, latents),
                generator=torch.Generator(device="cpu").manual_seed(prompt_seed),  # audio noise
                output_type="np",
                callback_on_step_end=record if args.save_latents else None,
                **sampling,
            )
        if args.save_latents:
            # (steps + 1, B, 128, T', H/32, W/32): index 0 is x_T, index -1 is x_0
            states = torch.stack([unpack(pipe, s, shape) for s in trajectory])
            torch.save(states, args.out_dir / "latents" / f"{idx:04d}.pt")

        for video, name in zip(out.frames, names):  # video: (T, H, W, 3) in [0, 1]; audio is discarded
            save_video(video, args.out_dir / name, round(args.fps))
        print(f"[{idx + 1}/{len(prompts)}] seed={prompt_seed} {prompt[:70]}", flush=True)

    run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"args": run_info, "samples": metadata}, f, indent=2)


if __name__ == "__main__":
    main()
