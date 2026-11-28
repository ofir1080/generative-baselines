"""Run TRELLIS text-to-3D on every prompt in a text file (one prompt per line).

TRELLIS samples in two flow-matching stages:
  1. sparse structure: a dense latent grid (B, 8, 16, 16, 16), decoded into occupied voxels on a 64^3 grid
  2. structured latent (SLat): an 8-dim feature per occupied voxel, decoded to Gaussians and a mesh

Both stages' starting noise is drawn here from seeded CPU generators, so prompt i is
reproducible with seed `base_seed + i` on any GPU. For each prompt and sample k it writes
<i:04d>_<k>.glb (textured mesh) and <i:04d>_<k>.ply (3D Gaussians), plus a turntable
<i:04d>_<k>.mp4 with --render.

With --phase_stage s1 or s2, that stage's noise takes its Fourier phase from a reference
latent while keeping its own amplitude spectrum. Prompt i uses <ref_dir>/<i:04d>.pt, a dense
tensor shared by every sample of the prompt (or a --save_latents file, whose final latent of
sample 0 is used):
  s1: (8, 16, 16, 16), the stage-1 latent grid. 3D FFT per channel.
  s2: (8, 64, 64, 64), SLat features on the full voxel grid. The sparse noise is scattered onto
      that grid (zeros at empty voxels), phase-swapped, read back at the occupied voxels, and
      rescaled to zero mean and unit std per channel, since the flow model expects N(0, 1) noise.

--phase_lambda sets how far the noise phase moves toward the reference phase (0 = noise, 1 = ref).
A float runs that one value; an integer N runs N evenly spaced values from 0 to 1. With
--phase_stage, the output names carry the value, e.g. <i:04d>_lam0p5_<k>.glb and
latents/<i:04d>_lam0p5.pt.

Needs the TRELLIS repo and its environment (github.com/microsoft/TRELLIS, setup.sh).
The checkout is looked up at --trellis_root (default ~/TRELLIS).

Usage:
    python run_trellis.py --prompts prompts_3d.txt --out_dir outputs/trellis
    python run_trellis.py --prompts prompts_3d.txt --save_latents --render --model microsoft/TRELLIS-text-large
    python run_trellis.py --prompts prompts_3d.txt --phase_stage s1 --ref_dir refs_s1 --out_dir outputs/trellis_ref_phase_s1
    python run_trellis.py --prompts prompts_3d.txt --phase_stage s1 --ref_dir refs_s1 --phase_lambda 5  # 0, 0.25, ..., 1
"""

import argparse
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

DEFAULT_MODEL = "microsoft/TRELLIS-text-large"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def load_ref(ref_dir: Path, idx: int, stage: str, grid: int = 64) -> torch.Tensor:
    """<ref_dir>/<idx:04d>.pt -> a dense (C, R, R, R) reference latent.

    The file is either that tensor, or a latents file saved by --save_latents. From the latter,
    the final latent of sample 0 is used: ss_latents[-1, 0] for s1, or for s2 slat_feats[-1]
    (normalized) scattered onto the grid^3 voxel grid, with zeros at empty voxels.
    """
    path = ref_dir / f"{idx:04d}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Reference latent not found: {path}")
    ref = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ref, dict):
        return ref.float()
    if stage == "s1":
        return ref["ss_latents"][-1, 0].float()
    feats, coords = ref["slat_feats"][-1].float(), ref["slat_coords"].long()
    keep = coords[:, 0] == 0  # sample 0
    _, x, y, z = coords[keep].unbind(1)
    dense = feats.new_zeros(feats.shape[1], grid, grid, grid)
    dense[:, x, y, z] = feats[keep].T
    return dense


def replace_phase(noise: torch.Tensor, ref: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    """Keep the amplitude of `noise` (B, C, R, R, R), move its phase toward the phase of `ref` (C, R, R, R).

    `lam` interpolates the phase: 0 keeps the noise phase, 1 takes the ref phase. The interpolation
    follows the shortest arc on the circle, so it never wraps the long way around +-pi.
    3D FFT per channel; `ref` broadcasts over the batch.
    """
    dims = (-3, -2, -1)
    noise_f = torch.fft.fftn(noise.float(), dim=dims)
    ref_f = torch.fft.fftn(ref.float(), dim=dims)
    # Signed phase difference ref - noise, in (-pi, pi].
    delta = torch.angle(ref_f * noise_f.conj())
    mixed = torch.polar(noise_f.abs(), torch.angle(noise_f) + lam * delta)
    # Both inputs are real, so the mixed spectrum is Hermitian and the inverse is real.
    return torch.fft.ifftn(mixed, dim=dims).real


def replace_phase_sparse(feats: torch.Tensor, coords: torch.Tensor, ref: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    """Phase swap for sparse noise. feats (M, C), coords (M, 4) as [batch, x, y, z], ref (C, R, R, R).

    Scatter onto a dense (B, C, R, R, R) grid, swap phase (interpolated by `lam`), gather back at the occupied voxels,
    then restore zero mean and unit std per channel.
    """
    b, x, y, z = coords.long().unbind(1)
    dense = feats.new_zeros(int(b.max()) + 1, feats.shape[1], *ref.shape[-3:])
    dense[b, :, x, y, z] = feats
    out = replace_phase(dense, ref.to(feats.device), lam)[b, :, x, y, z]
    return (out - out.mean(0)) / out.std(0)


def parse_phase_lambda(value: str) -> list[float]:
    """An integer N gives N evenly spaced values from 0 to 1; a float gives just that value."""
    try:
        n = int(value)
    except ValueError:
        return [float(value)]
    if n < 2:
        raise argparse.ArgumentTypeError(f"an integer --phase_lambda needs at least 2 values, got {n}; "
                                         f"for a single value pass a float such as {n}.0")
    return np.linspace(0.0, 1.0, n).tolist()


def lambda_tag(lam: float) -> str:
    """File-name form of a lambda value: 0.5 -> 'lam0p5', 1.0 -> 'lam1'."""
    return "lam" + f"{round(lam, 4):g}".replace(".", "p").replace("-", "m")


def sampler_params(defaults: dict, steps, cfg) -> dict:
    """The pipeline's default sampler params, with any CLI overrides applied."""
    params = dict(defaults)
    if steps is not None:
        params["steps"] = steps
    if cfg is not None:
        params["cfg_strength"] = cfg
    return params


@torch.no_grad()
def sample_sparse_structure(pipe, cond, num_samples, seed, params, ref=None, phase_lambda=1.0):
    """Stage 1. Returns occupied voxel coords (M, 4) as [batch, x, y, z], and the latent
    trajectory x_T..x_0 of shape (steps+1, B, C, R, R, R) on CPU.
    If `ref` (C, R, R, R) is given, the noise takes its phase (interpolated by `phase_lambda`)."""
    flow_model = pipe.models["sparse_structure_flow_model"]
    reso = flow_model.resolution
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(num_samples, flow_model.in_channels, reso, reso, reso, generator=generator)
    if ref is not None:
        noise = replace_phase(noise, ref, phase_lambda)
    noise = noise.to(pipe.device)

    out = pipe.sparse_structure_sampler.sample(flow_model, noise, **cond, **params, verbose=False)
    trajectory = torch.stack([noise] + list(out.pred_x_t)).cpu()

    decoder = pipe.models["sparse_structure_decoder"]
    coords = torch.argwhere(decoder(out.samples) > 0)[:, [0, 2, 3, 4]].int()
    return coords, trajectory


@torch.no_grad()
def sample_slat(pipe, cond, coords, seed, params, ref=None, phase_lambda=1.0):
    """Stage 2. Returns the denormalized SLat (a SparseTensor), and the normalized feature
    trajectory x_T..x_0 of shape (steps+1, M, C) on CPU (rows follow `coords`).
    If `ref` (C, R, R, R) is given, the noise takes its phase on the dense voxel grid
    (interpolated by `phase_lambda`)."""
    from trellis.modules import sparse as sp

    flow_model = pipe.models["slat_flow_model"]
    generator = torch.Generator(device="cpu").manual_seed(seed)
    feats = torch.randn(coords.shape[0], flow_model.in_channels, generator=generator).to(pipe.device)
    if ref is not None:
        feats = replace_phase_sparse(feats, coords, ref, phase_lambda)
    noise = sp.SparseTensor(feats=feats, coords=coords)

    out = pipe.slat_sampler.sample(flow_model, noise, **cond, **params, verbose=False)
    trajectory = torch.stack([noise.feats] + [x.feats for x in out.pred_x_t]).cpu()

    std = torch.tensor(pipe.slat_normalization["std"])[None].to(pipe.device)
    mean = torch.tensor(pipe.slat_normalization["mean"])[None].to(pipe.device)
    return out.samples * std + mean, trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, required=True, help="Text file, one object prompt per line")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/trellis"))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="TRELLIS-text-{base,large,xlarge}")
    parser.add_argument("--trellis_root", type=Path, default=Path("~/TRELLIS"), help="Path to a TRELLIS checkout")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_samples", type=int, default=1, help="3D assets per prompt")
    parser.add_argument("--ss_steps", type=int, default=None, help="Stage 1 steps (default: the model's)")
    parser.add_argument("--ss_cfg", type=float, default=None, help="Stage 1 CFG strength (default: the model's)")
    parser.add_argument("--slat_steps", type=int, default=None, help="Stage 2 steps (default: the model's)")
    parser.add_argument("--slat_cfg", type=float, default=None, help="Stage 2 CFG strength (default: the model's)")
    parser.add_argument("--simplify", type=float, default=0.95, help="Fraction of mesh triangles removed for the GLB")
    parser.add_argument("--texture_size", type=int, default=1024, help="GLB texture resolution")
    parser.add_argument("--render", action="store_true", help="Also save a turntable video of the Gaussians")
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save both stages' trajectories, x_T to x_0, as <out_dir>/latents/<i:04d>.pt",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose GLBs already exist")
    parser.add_argument(
        "--max_voxels", type=int, default=None,
        help="Skip a prompt whose stage-1 structure has more occupied voxels than this (default: no cap; "
        "prompts that overflow spconv's int32 limit are skipped either way)",
    )
    parser.add_argument(
        "--phase_stage", choices=["s1", "s2"], default=None,
        help="Swap in the reference phase for stage 1 or stage 2 noise (default: plain noise)",
    )
    parser.add_argument(
        "--phase_lambda", type=parse_phase_lambda, default="1.0",
        help="How much reference phase to use: 0 = noise phase, 1.0 = reference phase (default), "
        "in between = shortest-arc interpolation. An integer N sweeps N values from 0 to 1",
    )
    parser.add_argument(
        "--ref_dir", type=Path, default=None,
        help="Prompt i takes its noise phase from <ref_dir>/<i:04d>.pt: a (8,16,16,16) tensor for s1, "
        "(8,64,64,64) for s2, or a latents file from a --save_latents run (e.g. outputs/trellis/latents)",
    )
    args = parser.parse_args()

    if args.phase_stage is not None and args.ref_dir is None:
        parser.error("--phase_stage needs --ref_dir")
    # Saving latents into the reference folder would overwrite the references.
    if args.save_latents and args.ref_dir is not None and \
            (args.out_dir / "latents").resolve() == args.ref_dir.resolve():
        parser.error("--ref_dir must differ from <out_dir>/latents when using --save_latents")

    # Must be set before importing trellis. 'native' skips spconv's start-up benchmarking.
    os.environ.setdefault("SPCONV_ALGO", "native")
    # TRELLIS defaults to flash-attn; fall back to xformers when it isn't installed.
    if "ATTN_BACKEND" not in os.environ and importlib.util.find_spec("flash_attn") is None:
        os.environ["ATTN_BACKEND"] = "xformers"
    trellis_root = args.trellis_root.expanduser().resolve()
    if not (trellis_root / "trellis").is_dir():
        parser.error(f"no TRELLIS checkout at {trellis_root}; pass --trellis_root")
    sys.path.insert(0, str(trellis_root))
    from trellis.pipelines import TrellisTextTo3DPipeline
    from trellis.utils import postprocessing_utils, render_utils

    set_seed(args.seed)
    pipe = TrellisTextTo3DPipeline.from_pretrained(args.model)
    pipe.cuda()
    ss_params = sampler_params(pipe.sparse_structure_sampler_params, args.ss_steps, args.ss_cfg)
    slat_params = sampler_params(pipe.slat_sampler_params, args.slat_steps, args.slat_cfg)

    prompts = load_prompts(args.prompts)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_latents:
        (args.out_dir / "latents").mkdir(exist_ok=True)

    # Without --phase_stage, lambda has no effect: run once and keep the plain file names.
    lambdas = args.phase_lambda if args.phase_stage is not None else [None]

    metadata = []
    for idx, prompt in enumerate(prompts):
        prompt_seed = args.seed + idx
        ref = load_ref(args.ref_dir, idx, args.phase_stage) if args.phase_stage is not None else None
        ss_ref = ref if args.phase_stage == "s1" else None
        slat_ref = ref if args.phase_stage == "s2" else None
        cond = None

        # Every lambda uses the same seeds, so only the phase mix changes between them.
        for lam in lambdas:
            prefix = f"{idx:04d}" if lam is None else f"{idx:04d}_{lambda_tag(lam)}"
            lam_label = "" if lam is None else f" lambda={lam:g}"
            stems = [f"{prefix}_{k}" for k in range(args.num_samples)]
            sample = {"index": idx, "prompt": prompt, "seed": prompt_seed, "files": stems}
            if lam is not None:
                sample["phase_lambda"] = lam
            metadata.append(sample)

            if args.skip_existing and all((args.out_dir / f"{s}.glb").exists() for s in stems):
                continue

            if cond is None:
                cond = pipe.get_cond([prompt])
            lam_value = 1.0 if lam is None else lam
            coords, ss_traj = sample_sparse_structure(pipe, cond, args.num_samples, prompt_seed, ss_params,
                                                       ss_ref, lam_value)
            sample["voxels"] = int(coords.shape[0])
            skip = None
            if coords.shape[0] == 0:
                skip = "empty structure"
            elif args.max_voxels is not None and coords.shape[0] > args.max_voxels:
                skip = f"{coords.shape[0]} voxels > --max_voxels {args.max_voxels}"
            if skip is None:
                try:
                    # Stage 2 gets its own seed stream, so changing stage 1 settings doesn't shift its noise.
                    slat, slat_traj = sample_slat(pipe, cond, coords, prompt_seed + 1_000_000, slat_params,
                                                  slat_ref, lam_value)
                    with torch.no_grad():
                        outputs = pipe.decode_slat(slat, formats=["mesh", "gaussian"])
                except RuntimeError as e:
                    if "int32" not in str(e):
                        raise
                    # spconv indexes with int32, so very large structures can't go through stage 2 / decoding.
                    skip = f"{coords.shape[0]} voxels overflow spconv's int32 limit"
                    torch.cuda.empty_cache()
            if skip is not None:
                sample["skipped"] = skip
                print(f"[{idx + 1}/{len(prompts)}]{lam_label} skipped ({skip}): {prompt[:70]}")
                continue

            if args.save_latents:
                torch.save(
                    {
                        "ss_latents": ss_traj,  # (ss_steps+1, B, 8, 16, 16, 16), dense
                        "slat_feats": slat_traj,  # (slat_steps+1, M, 8), normalized, one row per voxel
                        "slat_coords": coords.cpu(),  # (M, 4): [batch, x, y, z] on the 64^3 grid
                    },
                    args.out_dir / "latents" / f"{prefix}.pt",
                )

            for k, stem in enumerate(stems):
                gaussian, mesh = outputs["gaussian"][k], outputs["mesh"][k]
                glb = postprocessing_utils.to_glb(
                    gaussian, mesh, simplify=args.simplify, texture_size=args.texture_size, verbose=False
                )
                glb.export(str(args.out_dir / f"{stem}.glb"))
                gaussian.save_ply(str(args.out_dir / f"{stem}.ply"))
                if args.render:
                    import imageio

                    video = render_utils.render_video(gaussian, verbose=False)["color"]
                    imageio.mimsave(args.out_dir / f"{stem}.mp4", video, fps=30)
            print(f"[{idx + 1}/{len(prompts)}]{lam_label} seed={prompt_seed} voxels={coords.shape[0]} "
                  f"{prompt[:70]}")

    run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_info.update(ss_params=ss_params, slat_params=slat_params)
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"args": run_info, "samples": metadata}, f, indent=2)


if __name__ == "__main__":
    main()
