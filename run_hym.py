"""Run HY-Motion-1.0 text-to-motion on every prompt in a text file (one prompt per line).

HY-Motion is a flow-matching DiT over a normalized motion latent of shape (360, 201): one row per
frame at 30 fps, holding root translation, root and 21 body-joint rotations (6D), and more. Sampling
integrates t = 0 (noise) to t = 1 (motion) with Euler steps and text CFG. The model always works on
the full 360-frame canvas, masked to the requested length, and the output is cropped to that length.

The starting noise is drawn here from a seeded CPU generator, so prompt i is reproducible with seed
`base_seed + i` on any GPU (this replaces HY-Motion's own per-seed noise). A prompt line may end in
`#<frames>` (HY-Motion's txt format) to set its length; otherwise --num_frames is used.

For each prompt and sample k it writes <i:04d>_<k>.npz with:
  poses (L, 156) SMPL-H axis-angle (52 joints; hands are the mean pose), trans (L, 3), Rh, betas,
  gender, mocap_framerate (30): the format HY-Motion saves, readable by amass_amp_phase_variation.py
  rot6d (L, 22, 6), keypoints3d (L, 22, 3): smoothed decoder output
  latent (L, 201): the final normalized latent, before smoothing
plus <i:04d>_<k>.fbx with --fbx (needs the FBX SDK).

--save_latents saves the trajectory x_T..x_0 as <out_dir>/latents/<i:04d>.pt, shape
(steps+1, B, L, 201), normalized. For latent_amp_phase_change.py use --fft_dims 2 --feature_dim 3.

With --ref_dir, the noise takes its temporal Fourier phase from a reference latent while keeping its
own amplitude spectrum. Prompt i uses <ref_dir>/<i:04d>_0.npz if it exists: a motion written by this
script (e.g. outputs/hym), whose poses and trans are encoded into the model's normalized latent
(see encode_motion). Otherwise it uses <ref_dir>/<i:04d>.pt: an (L, 201) normalized latent, or a
--save_latents file (its final latent of sample 0 is used). The FFT runs over the first L frames
(the ones the model sees), per channel; L must match the prompt's length. The DC and Nyquist bins
keep the noise's values (they must stay real), so every frequency keeps the noise amplitude exactly.
--phase_lambda sets how far the noise phase moves toward the reference phase (0 = noise, 1 = ref),
along the shortest arc. A float runs that one value; an integer N runs N evenly spaced values from
0 to 1, all from the same seed. With --ref_dir, the output names carry the value, e.g.
<i:04d>_lam0p5_<k>.npz. --edge_frames N resets the first and last N frames to the plain noise and
rescales the interior so the total energy is unchanged (per-bin amplitudes then change slightly).

Needs the HY-Motion repo and its environment (github.com/Tencent-Hunyuan/HY-Motion-1.0, with
`git lfs pull` for the mesh assets). The checkout is looked up at --hymotion_root (default
~/HY-Motion-1.0). The checkpoint is read from <root>/ckpts/tencent/<model>, and downloaded there
from Hugging Face if missing. The text encoders (Qwen3-8B, CLIP-L) are read from <root>/ckpts if
present, otherwise from Hugging Face.

Usage:
    python run_hym.py --prompts prompts_motion.txt --out_dir outputs/hym
    python run_hym.py --prompts prompts_motion.txt --save_latents --num_frames 150
    python run_hym.py --prompts prompts_motion.txt --ref_dir outputs/hym --out_dir outputs/hym_ref_phase
    python run_hym.py --prompts prompts_motion.txt --ref_dir outputs/hym --phase_lambda 5  # 0, 0.25, ..., 1
    python run_hym.py --prompts prompts_motion.txt --ref_dir outputs/hym --phase_lambda 5 --edge_frames 5
    python run_hym.py --prompts prompts_motion.txt --ref_dir outputs/hym/latents  # saved latents instead
"""

import argparse
import json
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from run_trellis import lambda_tag, parse_phase_lambda

DEFAULT_MODEL = "HY-Motion-1.0"
HF_REPO = "tencent/HY-Motion-1.0"
FPS = 30


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_prompts(path: Path, default_frames: int) -> list[tuple[str, int]]:
    """One prompt per line, optionally ending in `#<frames>`. Returns (prompt, frames) pairs."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            prompt, sep, frames = line.rpartition("#")
            if sep and frames.strip().isdigit():
                out.append((prompt.strip(), int(frames)))
            else:
                out.append((line, default_frames))
    return out


@torch.no_grad()
def encode_motion(pipe, poses: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """SMPL-H axis-angle `poses` (L, >= 66) and root translation `trans` (L, 3) -> the model's
    normalized latent (L, 201), on CPU.

    Per frame (HY-Motion report, Sec. 3.1; the frame of the positions was checked against the
    model's own outputs):
      0:3      root translation (Y-up, ground at y = 0)
      3:9      root orientation, 6D
      9:135    21 body-joint rotations relative to their parents, 6D
      135:201  22 joint positions minus the pelvis position, in world axes (not heading-aligned),
               from forward kinematics on HY-Motion's skeleton
    6D is the first two columns of the rotation matrix, as in hymotion's rotation_matrix_to_rot6d.
    Channels the model's stats mark as constant (the pelvis position, std ~ 0) are set to 0.
    """
    from hymotion.utils.geometry import angle_axis_to_rotation_matrix, rotation_matrix_to_rot6d

    device = pipe.mean.device
    frames = poses.shape[0]
    axis_angle = poses[:, :66].reshape(frames, 22, 3).float().to(device)
    rot6d = rotation_matrix_to_rot6d(angle_axis_to_rotation_matrix(axis_angle))  # (L, 22, 6)
    joints = pipe.body_model.forward({"rot6d": rot6d})["keypoints3d"][:, :22]  # (L, 22, 3), no translation
    rel_joints = joints - joints[:, :1]
    features = torch.cat([trans.float().to(device), rot6d.reshape(frames, -1), rel_joints.reshape(frames, -1)], -1)
    constant = pipe.std < 1e-3
    latent = (features - pipe.mean) / torch.where(constant, torch.ones_like(pipe.std), pipe.std)
    return torch.where(constant, torch.zeros_like(latent), latent).cpu()


def load_motion_ref(pipe, path: Path) -> torch.Tensor:
    """A motion .npz with `poses` (L, 156) and `trans` (L, 3) at 30 fps, as this script writes it,
    -> its (L, 201) normalized latent (see `encode_motion`)."""
    with np.load(path, allow_pickle=False) as d:
        missing = {"poses", "trans"} - set(d.files)
        if missing:
            raise KeyError(f"{path}: missing {sorted(missing)}")
        rate = float(d["mocap_framerate"]) if "mocap_framerate" in d.files else FPS
        poses, trans = torch.from_numpy(d["poses"]), torch.from_numpy(d["trans"])
    if rate != FPS:
        raise ValueError(f"{path}: motion is at {rate:g} fps, HY-Motion needs {FPS}")
    return encode_motion(pipe, poses, trans)


def load_ref(pipe, ref_dir: Path, idx: int) -> torch.Tensor:
    """The (L, 201) normalized reference latent for prompt `idx`, from either:
      <ref_dir>/<idx:04d>_0.npz: a motion written by this script (e.g. outputs/hym), encoded with
          `encode_motion`
      <ref_dir>/<idx:04d>.pt: an (L, 201) normalized latent, or a --save_latents trajectory
          (S, B, L, 201), whose final latent of sample 0 is used
    """
    motion = ref_dir / f"{idx:04d}_0.npz"
    if motion.exists():
        return load_motion_ref(pipe, motion)
    path = ref_dir / f"{idx:04d}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Reference not found: {motion} or {path}")
    ref = torch.load(path, map_location="cpu", weights_only=True).float()
    if ref.ndim == 4:
        ref = ref[-1, 0]
    if ref.ndim != 2:
        raise ValueError(f"{path}: expected an (L, C) latent or an (S, B, L, C) trajectory, got {tuple(ref.shape)}")
    return ref


def replace_temporal_phase(noise: torch.Tensor, ref: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    """Keep the amplitude of `noise` (B, T, C), move its phase toward the phase of `ref` (T, C).

    Real FFT over time (dim -2), per channel. `lam` interpolates the phase along the shortest arc:
    0 keeps the noise phase, 1 takes the ref phase. `ref` broadcasts over the batch.
    The DC bin (and the Nyquist bin for even T) must stay real, so they keep the noise's values.
    So every frequency keeps the noise's amplitude exactly, for every `lam`.
    """
    t = noise.shape[-2]
    noise_f = torch.fft.rfft(noise.float(), dim=-2)
    ref_f = torch.fft.rfft(ref.float(), dim=-2)
    delta = torch.angle(ref_f * noise_f.conj())  # signed phase difference ref - noise, in (-pi, pi]
    mixed = torch.polar(noise_f.abs(), torch.angle(noise_f) + lam * delta)
    mixed[..., 0, :] = noise_f[..., 0, :]
    if t % 2 == 0:
        mixed[..., -1, :] = noise_f[..., -1, :]
    return torch.fft.irfft(mixed, n=t, dim=-2)


def fix_edges_and_restore_norm(out: torch.Tensor, noise: torch.Tensor, edge_frames: int) -> torch.Tensor:
    """Put the first and last `edge_frames` frames of `noise` (B, T, C) back into `out`, then rescale
    the interior so each sample's total energy equals the noise's. Per-bin amplitudes change."""
    out = out.clone()
    out[:, :edge_frames] = noise[:, :edge_frames]
    out[:, -edge_frames:] = noise[:, -edge_frames:]
    dims = (1, 2)
    target = noise.square().sum(dims, keepdim=True)
    edges = out[:, :edge_frames].square().sum(dims, keepdim=True) + out[:, -edge_frames:].square().sum(dims, keepdim=True)
    interior = out[:, edge_frames:-edge_frames]
    available = (target - edges).clamp_min(0)
    energy = interior.square().sum(dims, keepdim=True)
    if torch.any((energy == 0) & (available > 0)):
        raise ValueError("cannot restore energy: the interior frames are all zero")
    out[:, edge_frames:-edge_frames] *= (available / energy.clamp_min(torch.finfo(out.dtype).tiny)).sqrt()
    return out


def make_noise(pipe, num_samples: int, length: int, seed: int, ref=None, phase_lambda=1.0,
               edge_frames: int = 0) -> torch.Tensor:
    """N(0, 1) noise on the full canvas, (B, train_frames, 201). With `ref` (length, 201), the first
    `length` frames take its temporal phase (interpolated by `phase_lambda`); with `edge_frames`,
    the first and last `edge_frames` of them are then reset to the plain noise (energy kept)."""
    shape = (num_samples, pipe.train_frames, pipe._network_module_args["input_dim"])
    generator = torch.Generator(device="cpu").manual_seed(seed)  # CPU = same noise on any GPU
    noise = torch.randn(shape, generator=generator)
    if ref is not None:
        if ref.shape != (length, shape[2]):
            raise ValueError(f"reference latent is {tuple(ref.shape)}, but this prompt needs ({length}, {shape[2]}); "
                             f"generate the reference with the same length")
        if not 0 <= 2 * edge_frames < length:
            raise ValueError(f"--edge_frames must satisfy 0 <= 2 * edge_frames < {length} (the motion length)")
        window = noise[:, :length]
        mixed = replace_temporal_phase(window, ref, phase_lambda)
        if edge_frames > 0:
            mixed = fix_edges_and_restore_norm(mixed, window, edge_frames)
        noise[:, :length] = mixed
    return noise


@contextmanager
def fixed_noise_and_trajectory(pipe, noise: torch.Tensor):
    """While active, `pipe.generate` starts from `noise` and the ODE trajectory is kept.

    Yields a dict whose "trajectory" entry is set after generation: (steps+1, B, train_frames, 201).
    """
    from hymotion.pipeline import motion_diffusion

    record = {}
    original_odeint = motion_diffusion.odeint

    def odeint(fn, y0, t, **kwargs):
        trajectory = original_odeint(fn, y0, t, **kwargs)
        record["trajectory"] = trajectory
        return trajectory

    def noise_from_seeds(latent, seeds, **kwargs):
        assert noise.shape[1:] == latent.shape[1:] and len(seeds) == noise.shape[0], "noise shape mismatch"
        return noise.to(latent.device, latent.dtype)

    pipe.noise_from_seeds = noise_from_seeds  # instance attribute shadows the staticmethod
    motion_diffusion.odeint = odeint
    try:
        yield record
    finally:
        motion_diffusion.odeint = original_odeint
        del pipe.noise_from_seeds


def resolve_model_dir(root: Path, model: str, model_path) -> Path:
    """<model_path>, or <root>/ckpts/tencent/<model>, downloaded from Hugging Face if missing."""
    model_dir = Path(model_path).expanduser().resolve() if model_path else root / "ckpts" / "tencent" / model
    if not (model_dir / "latest.ckpt").exists() and model_path is None:
        from huggingface_hub import snapshot_download

        print(f"Downloading {HF_REPO}/{model} to {model_dir.parent}")
        snapshot_download(HF_REPO, allow_patterns=[f"{model}/*"], local_dir=str(model_dir.parent))
    for name in ("config.yml", "latest.ckpt"):
        if not (model_dir / name).exists():
            raise FileNotFoundError(f"{model_dir / name} not found")
    return model_dir


def load_pipeline(model_dir: Path, device):
    """Build MotionFlowMatching from the model's config.yml and load its weights and text encoders."""
    import yaml
    from hymotion.utils.loaders import load_object

    with open(model_dir / "config.yml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    pipe = load_object(
        config["train_pipeline"],
        config["train_pipeline_args"],
        network_module=config["network_module"],
        network_module_args=config["network_module_args"],
    )
    pipe.load_in_demo(str(model_dir / "latest.ckpt"), build_text_encoder=True)
    return pipe.to(device).eval()


def save_sample(path: Path, rot6d, transl, keypoints3d, latent) -> dict:
    """Write one sample's .npz (see the module docstring). Returns the SMPL-H dict, for FBX export."""
    from hymotion.pipeline.body_model import construct_smpl_data_dict

    smpl = construct_smpl_data_dict(rot6d.clone(), transl.clone())
    np.savez_compressed(
        path,
        poses=smpl["poses"].astype(np.float32),
        trans=smpl["trans"].astype(np.float32),
        Rh=smpl["Rh"].astype(np.float32),
        betas=np.asarray(smpl["betas"], dtype=np.float32),
        gender=np.array(smpl["gender"]),
        mocap_framerate=np.float64(smpl["mocap_framerate"]),
        rot6d=rot6d.numpy().astype(np.float32),
        keypoints3d=keypoints3d.numpy().astype(np.float32),
        latent=latent.numpy().astype(np.float32),
    )
    return smpl


def main(default_model: str = DEFAULT_MODEL, default_out_dir: str = "outputs/hym", description: str = __doc__):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default='bones_seed-100.txt', help="Text file, one motion prompt per line")
    parser.add_argument("--out_dir", type=Path, default=Path(default_out_dir))
    parser.add_argument("--model", default=default_model, help="HY-Motion-1.0 or HY-Motion-1.0-Lite")
    parser.add_argument("--model_path", default=None,
                        help="Folder with config.yml and latest.ckpt (default: <root>/ckpts/tencent/<model>)")
    parser.add_argument("--hymotion_root", type=Path, default=Path("~/HY-Motion-1.0"),
                        help="Path to a HY-Motion-1.0 checkout")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_samples", type=int, default=1, help="Motions per prompt")
    parser.add_argument("--num_frames", type=int, default=150,
                        help=f"Motion length at {FPS} fps, 20 to 360 (a `#<frames>` prompt suffix overrides it)")
    parser.add_argument("--steps", type=int, default=None, help="Euler steps (default: the model's, 50)")
    parser.add_argument("--cfg", type=float, default=None, help="Text CFG scale (default: the model's, 5.0)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fbx", action="store_true", help="Also export an .fbx per sample (needs the FBX SDK)")
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save the trajectory, x_T to x_0, as <out_dir>/latents/<i:04d>.pt, shape (steps+1, B, L, 201)",
    )
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose .npz files already exist")
    parser.add_argument(
        "--ref_dir", type=Path, default='outputs/hym',
        help="Prompt i takes its noise phase from <ref_dir>/<i:04d>_0.npz, a motion from this script "
        "(e.g. outputs/hym), encoded to the model's latent; or else from <ref_dir>/<i:04d>.pt, an (L, 201) "
        "latent or a --save_latents file (e.g. outputs/hym/latents). Default: plain noise",
    )
    parser.add_argument(
        "--phase_lambda", type=parse_phase_lambda, default="1.0",
        help="How much reference phase to use: 0 = noise phase, 1.0 = reference phase (default), "
        "in between = shortest-arc interpolation. An integer N sweeps N values from 0 to 1",
    )
    parser.add_argument(
        "--edge_frames", type=int, default=0,
        help="With --ref_dir: reset the first and last N frames to the plain noise and rescale the rest to "
        "keep the total energy (default 0: no reset, so every frequency keeps the noise amplitude exactly)",
    )
    args = parser.parse_args()
    if args.edge_frames < 0:
        parser.error("--edge_frames must be >= 0")

    # Resolve user paths before moving into the HY-Motion checkout.
    for name in ("prompts", "out_dir", "ref_dir"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.save_latents and args.ref_dir is not None and args.out_dir / "latents" == args.ref_dir:
        parser.error("--ref_dir must differ from <out_dir>/latents when using --save_latents")
    # Mixing outputs into the reference folder would make later runs pick up the wrong references.
    if args.ref_dir is not None and args.out_dir == args.ref_dir:
        parser.error("--out_dir must differ from --ref_dir")
    prompts = load_prompts(args.prompts, args.num_frames)
    for prompt, frames in prompts:
        if not 20 <= frames <= 360:
            parser.error(f"motion length must be 20 to 360 frames, got {frames} for: {prompt[:70]}")

    root = args.hymotion_root.expanduser().resolve()
    if not (root / "hymotion").is_dir():
        parser.error(f"no HY-Motion checkout at {root}; pass --hymotion_root")
    model_dir = resolve_model_dir(root, args.model, args.model_path)
    # HY-Motion reads its stats, mesh assets and local text encoders by paths relative to the repo root.
    os.chdir(root)
    sys.path.insert(0, str(root))
    # Must be set before importing hymotion: use local text encoders if present, else Hugging Face.
    os.environ.setdefault("USE_HF_MODELS", "0" if (root / "ckpts" / "Qwen3-8B").is_dir() else "1")

    set_seed(args.seed)
    pipe = load_pipeline(model_dir, torch.device(args.device))
    if args.steps is not None:
        pipe.validation_steps = args.steps
    cfg = args.cfg if args.cfg is not None else pipe.text_guidance_scale

    fbx_converter = None
    if args.fbx:
        from hymotion.utils.smplh2woodfbx import SMPLH2WoodFBX

        fbx_converter = SMPLH2WoodFBX()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_latents:
        (args.out_dir / "latents").mkdir(exist_ok=True)

    # Without --ref_dir, lambda has no effect: run once and keep the plain file names.
    lambdas = args.phase_lambda if args.ref_dir is not None else [None]

    metadata = []
    for idx, (prompt, length) in enumerate(prompts):
        prompt_seed = args.seed + idx
        ref = load_ref(pipe, args.ref_dir, idx) if args.ref_dir is not None else None
        text_feats = None

        # Every lambda uses the same seed, so only the phase mix changes between them.
        for lam in lambdas:
            prefix = f"{idx:04d}" if lam is None else f"{idx:04d}_{lambda_tag(lam)}"
            lam_label = "" if lam is None else f" lambda={lam:g}"
            stems = [f"{prefix}_{k}" for k in range(args.num_samples)]
            sample = {"index": idx, "prompt": prompt, "seed": prompt_seed, "frames": length, "files": stems}
            if lam is not None:
                sample["phase_lambda"] = lam
            metadata.append(sample)

            if args.skip_existing and all((args.out_dir / f"{s}.npz").exists() for s in stems):
                continue

            if text_feats is None:  # encode once per prompt, reused across lambdas
                text_feats = pipe.encode_text({"text": [prompt] * args.num_samples})
            noise = make_noise(pipe, args.num_samples, length, prompt_seed, ref, 1.0 if lam is None else lam,
                               args.edge_frames)
            with fixed_noise_and_trajectory(pipe, noise) as record:
                out = pipe.generate(
                    prompt,
                    list(range(args.num_samples)),  # only its length matters: the noise is fixed above
                    length / FPS,
                    cfg_scale=cfg,
                    hidden_state_dict=text_feats,
                    length=length,
                )
            trajectory = record["trajectory"][:, :, :length].float().cpu()  # (steps+1, B, L, 201)

            if args.save_latents:
                torch.save(trajectory, args.out_dir / "latents" / f"{prefix}.pt")
            for k, stem in enumerate(stems):
                smpl = save_sample(args.out_dir / f"{stem}.npz", out["rot6d"][k], out["transl"][k],
                                   out["keypoints3d"][k], trajectory[-1, k])
                if fbx_converter is not None:
                    fbx_converter.convert_npz_to_fbx(smpl, str(args.out_dir / f"{stem}.fbx"))
            print(f"[{idx + 1}/{len(prompts)}]{lam_label} seed={prompt_seed} frames={length} {prompt[:70]}",
                  flush=True)

    run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_info.update(model_dir=str(model_dir), steps_used=pipe.validation_steps, cfg_used=cfg)
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"args": run_info, "samples": metadata}, f, indent=2)


if __name__ == "__main__":
    main()
