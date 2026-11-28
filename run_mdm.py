"""Run MDM (Motion Diffusion Model) text-to-motion on every prompt in a text file, sampling with DDIM.

MDM (github.com/GuyTevet/motion-diffusion-model) is a Gaussian diffusion model (x0 prediction) over the
normalized HumanML3D motion vector, shape (263, 1, L) per sample: one column per frame at 20 fps, holding
root angular / linear velocity and height, 21 joint positions relative to the root, 21 joint rotations
(6D), 22 joint velocities and 4 foot contacts. Sampling here uses DDIM (eta = 0 by default: deterministic)
over `--steps` evenly spaced timesteps of the model's training schedule, with classifier-free guidance
(MDM's ClassifierFreeSampleModel).

The starting noise is drawn here from a seeded CPU generator, so prompt i is reproducible with seed
`base_seed + i` on any GPU. A prompt line may end in `#<frames>` to set its length; otherwise
--num_frames is used (MDM's maximum is 196 frames, 9.8 s).

For each prompt and sample k it writes <i:04d>_<k>.npz with:
  latent (L, 263): the final normalized sample (what the model generates)
  hml_vec (L, 263): the same, unnormalized with HumanML3D's Mean / Std
  joints (L, 22, 3): joint positions recovered from hml_vec (recover_from_ric)
  text, fps (20)
plus <i:04d>_<k>.mp4 with --mp4: a stick-figure video drawn with MDM's plot_3d_motion, titled by the prompt.

--save_latents saves the trajectory x_T..x_0 as <out_dir>/latents/<i:04d>.pt, shape
(steps+1, B, L, 263), normalized. For latent_amp_phase_change.py use --fft_dims 2 --feature_dim 3.

With --ref_dir, the noise takes its temporal Fourier phase from a reference latent while keeping its
own amplitude spectrum. Prompt i uses the `latent` of <ref_dir>/<i:04d>_0.npz if it exists (a motion
written by this script, e.g. outputs/mdm), otherwise <ref_dir>/<i:04d>.pt: an (L, 263) normalized latent
or a --save_latents file (its final latent of sample 0 is used). The FFT runs over time, per channel;
L must match the prompt's length. --phase_lambda and --edge_frames work as in run_hym.py: the DC and
Nyquist bins keep the noise's values, so every frequency keeps the noise amplitude exactly (unless
--edge_frames is set). Ref runs carry the lambda in their names, e.g. <i:04d>_lam1_0.npz.

Needs the MDM repo and its environment (e.g. the mdm2 conda env), looked up at --mdm_root (default
~/motion-diffusion-model), a checkpoint with its args.json next to it, and HumanML3D's Mean.npy and
Std.npy (--hml_dir). The BERT text encoder (distilbert-base-uncased) is fetched from Hugging Face.

Usage:
    python run_mdm.py --prompts bones_seed-100.txt --out_dir outputs/mdm --save_latents
    python run_mdm.py --prompts bones_seed-100.txt --ref_dir outputs/mdm --out_dir outputs/mdm_ref_phase --save_latents
    python run_mdm.py --ref_dir outputs/mdm --phase_lambda 5   # 0, 0.25, ..., 1
    python run_mdm.py --ref_dir outputs/mdm/latents            # saved latents instead
"""

import argparse
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch

from run_hym import fix_edges_and_restore_norm, load_prompts, replace_temporal_phase, set_seed
from run_trellis import lambda_tag, parse_phase_lambda

DEFAULT_CKPT = "save/models_to_upload/humanml_trans_dec_512_bert/model000600000.pt"
FPS = 20
MAX_FRAMES = 196
N_JOINTS = 22


def load_mdm(model_path: Path, guidance: float, steps: int, device: torch.device):
    """MDM model (with CFG unless guidance == 1), a DDIM-respaced diffusion with `steps` steps, and the
    MDM args (read from the args.json next to the checkpoint). Must run from the MDM repo root."""
    from diffusion import gaussian_diffusion as gd
    from diffusion.respace import SpacedDiffusion, space_timesteps
    from model.mdm import MDM
    from utils.model_util import get_model_args, load_saved_model
    from utils.parser_util import generate_args
    from utils.sampler_util import ClassifierFreeSampleModel

    # MDM reads its options from the command line and the checkpoint's args.json.
    argv = sys.argv
    sys.argv = [argv[0], "--model_path", str(model_path), "--text_prompt", "placeholder",
                "--guidance_param", str(guidance)]
    try:
        args = generate_args()
    finally:
        sys.argv = argv
    if args.dataset != "humanml":
        raise ValueError(f"only HumanML3D models are supported, this checkpoint is for {args.dataset}")
    if not 1 <= steps <= args.diffusion_steps:
        raise ValueError(f"--steps must be 1 to {args.diffusion_steps} (the model's training steps)")

    data = types.SimpleNamespace(dataset=types.SimpleNamespace())  # only used for num_actions (a2m models)
    model = MDM(**get_model_args(args, data))
    load_saved_model(model, str(model_path), use_avg=args.use_ema)
    if args.guidance_param != 1:
        model = ClassifierFreeSampleModel(model)
    model.to(device).eval()

    # As utils.model_util.create_gaussian_diffusion, but respaced to `steps` evenly spaced timesteps.
    betas = gd.get_named_beta_schedule(args.noise_schedule, args.diffusion_steps, 1.0)
    diffusion = SpacedDiffusion(
        use_timesteps=space_timesteps(args.diffusion_steps, [steps]),
        betas=betas,
        model_mean_type=gd.ModelMeanType.START_X,
        model_var_type=gd.ModelVarType.FIXED_SMALL if args.sigma_small else gd.ModelVarType.FIXED_LARGE,
        loss_type=gd.LossType.MSE,
        rescale_timesteps=False,
        lambda_vel=args.lambda_vel,
        lambda_rcxyz=args.lambda_rcxyz,
        lambda_fc=args.lambda_fc,
        lambda_target_loc=getattr(args, "lambda_target_loc", 0.0),
    )
    return model, diffusion, args


def model_kwargs_for(model, prompt: str, num_samples: int, length: int, guidance: float, device):
    """MDM's conditioning dict for `num_samples` copies of `prompt`, with the text encoded once."""
    from data_loaders.tensors import collate

    _, kwargs = collate([{"inp": torch.zeros(length), "tokens": None, "lengths": length, "text": prompt}]
                        * num_samples)
    y = {k: v.to(device) if torch.is_tensor(v) else v for k, v in kwargs["y"].items()}
    if guidance != 1:
        y["scale"] = torch.full((num_samples,), float(guidance), device=device)
    y["text_embed"] = model.encode_text(y["text"])
    return {"y": y}


def load_ref(ref_dir: Path, idx: int) -> torch.Tensor:
    """The (L, 263) normalized reference latent for prompt `idx`, from either:
      <ref_dir>/<idx:04d>_0.npz: a motion written by this script (e.g. outputs/mdm), its `latent`
      <ref_dir>/<idx:04d>.pt: an (L, 263) normalized latent, or a --save_latents trajectory
          (S, B, L, 263), whose final latent of sample 0 is used
    """
    motion = ref_dir / f"{idx:04d}_0.npz"
    if motion.exists():
        with np.load(motion, allow_pickle=False) as d:
            if "latent" not in d.files:
                raise KeyError(f"{motion}: missing 'latent'")
            return torch.from_numpy(d["latent"]).float()
    path = ref_dir / f"{idx:04d}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Reference not found: {motion} or {path}")
    ref = torch.load(path, map_location="cpu", weights_only=True).float()
    if ref.ndim == 4:
        ref = ref[-1, 0]
    if ref.ndim != 2:
        raise ValueError(f"{path}: expected an (L, C) latent or an (S, B, L, C) trajectory, got {tuple(ref.shape)}")
    return ref


def make_noise(num_samples: int, length: int, channels: int, seed: int, ref=None, phase_lambda=1.0,
               edge_frames: int = 0) -> torch.Tensor:
    """N(0, 1) noise (B, length, channels). With `ref` (length, channels), it takes the ref's temporal
    phase (interpolated by `phase_lambda`); with `edge_frames`, the first and last `edge_frames` frames
    are then reset to the plain noise (energy kept)."""
    shape = (num_samples, length, channels)
    generator = torch.Generator(device="cpu").manual_seed(seed)  # CPU = same noise on any GPU
    noise = torch.randn(shape, generator=generator)
    if ref is None:
        return noise
    if tuple(ref.shape) != shape[1:]:
        raise ValueError(f"reference latent is {tuple(ref.shape)}, but this prompt needs {shape[1:]}; "
                         f"generate the reference with the same length")
    if not 0 <= 2 * edge_frames < length:
        raise ValueError(f"--edge_frames must satisfy 0 <= 2 * edge_frames < {length} (the motion length)")
    mixed = replace_temporal_phase(noise, ref, phase_lambda)
    if edge_frames > 0:
        mixed = fix_edges_and_restore_norm(mixed, noise, edge_frames)
    return mixed


@torch.no_grad()
def sample_ddim(model, diffusion, noise: torch.Tensor, model_kwargs: dict, eta: float, device) -> torch.Tensor:
    """DDIM from `noise` (B, L, C). Returns the trajectory (steps+1, B, L, C) on CPU, x_T first."""
    x_t = noise.permute(0, 2, 1)[:, :, None].contiguous().to(device)  # MDM layout (B, C, 1, L)
    trajectory = [x_t]
    for out in diffusion.ddim_sample_loop_progressive(model, tuple(x_t.shape), noise=x_t, clip_denoised=False,
                                                      model_kwargs=model_kwargs, device=device, eta=eta):
        trajectory.append(out["sample"])
    return torch.stack([x[:, :, 0].permute(0, 2, 1).float().cpu() for x in trajectory])


def save_mp4(path: Path, joints: np.ndarray, title: str) -> None:
    """Stick-figure video of `joints` (L, 22, 3), drawn with MDM's own plot_3d_motion."""
    from data_loaders.humanml.utils import paramUtil, plot_script

    # plot_3d_motion builds its axes with Axes3D(fig), which matplotlib >= 3.4 no longer adds to the
    # figure (the video comes out blank); have it use fig.add_subplot instead, which works on any version.
    plot_script.p3 = types.SimpleNamespace(Axes3D=lambda fig: fig.add_subplot(projection="3d"))
    clip = plot_script.plot_3d_motion(str(path), paramUtil.t2m_kinematic_chain, joints, title=title,
                                      dataset="humanml", fps=FPS)
    clip.duration = len(joints) / FPS
    clip.write_videofile(str(path), fps=FPS, logger=None)
    clip.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=Path("bones_seed-100.txt"),
                        help="Text file, one motion prompt per line")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/mdm"))
    parser.add_argument("--mdm_root", type=Path, default=Path("~/motion-diffusion-model"),
                        help="Path to a motion-diffusion-model checkout")
    parser.add_argument("--model_path", type=Path, default=None,
                        help=f"MDM checkpoint, with args.json next to it (default: <mdm_root>/{DEFAULT_CKPT})")
    parser.add_argument("--hml_dir", type=Path, default=Path("~/datasets/HumanML3D"),
                        help="HumanML3D folder with Mean.npy and Std.npy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_samples", type=int, default=1, help="Motions per prompt")
    parser.add_argument("--num_frames", type=int, default=120,
                        help=f"Motion length at {FPS} fps, up to {MAX_FRAMES} (a `#<frames>` prompt suffix overrides it)")
    parser.add_argument("--steps", type=int, default=None,
                        help="DDIM steps, evenly spaced over the training schedule (default: all of them, "
                        "50 for humanml_trans_dec_512_bert)")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM eta (0 = deterministic, default)")
    parser.add_argument("--guidance", type=float, default=2.5, help="Classifier-free guidance scale (1 = off)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save the trajectory, x_T to x_0, as <out_dir>/latents/<i:04d>.pt, shape (steps+1, B, L, 263)",
    )
    parser.add_argument("--mp4", action="store_true",
                        help="Also write <stem>.mp4 per sample: a stick-figure video (MDM's plot_3d_motion)")
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose .npz files already exist")
    parser.add_argument(
        "--ref_dir", type=Path, default=None,
        help="Prompt i takes its noise phase from the latent in <ref_dir>/<i:04d>_0.npz (e.g. outputs/mdm), or "
        "else from <ref_dir>/<i:04d>.pt, an (L, 263) latent or a --save_latents file (e.g. outputs/mdm/latents). "
        "Default: plain noise",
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
    parser.add_argument(
        "--start_amp", type=float, default=1.0,
        help="Multiply the starting noise by this factor after the phase swap (phases unchanged; default 1). "
        "Also works without --ref_dir",
    )
    args = parser.parse_args()
    if args.edge_frames < 0:
        parser.error("--edge_frames must be >= 0")
    if args.start_amp <= 0.0:
        parser.error("--start_amp must be > 0")

    # Resolve user paths before moving into the MDM checkout.
    for name in ("prompts", "out_dir", "ref_dir", "mdm_root", "model_path", "hml_dir"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.save_latents and args.ref_dir is not None and args.out_dir / "latents" == args.ref_dir:
        parser.error("--ref_dir must differ from <out_dir>/latents when using --save_latents")
    # Mixing outputs into the reference folder would make later runs pick up the wrong references.
    if args.ref_dir is not None and args.out_dir == args.ref_dir:
        parser.error("--out_dir must differ from --ref_dir")
    prompts = load_prompts(args.prompts, args.num_frames)
    for prompt, frames in prompts:
        if not 1 <= frames <= MAX_FRAMES:
            parser.error(f"motion length must be 1 to {MAX_FRAMES} frames, got {frames} for: {prompt[:70]}")

    root = args.mdm_root
    if not (root / "model" / "mdm.py").is_file():
        parser.error(f"no MDM checkout at {root}; pass --mdm_root")
    model_path = args.model_path or root / DEFAULT_CKPT
    if not model_path.is_file() or not (model_path.parent / "args.json").is_file():
        parser.error(f"{model_path} or the args.json next to it not found; pass --model_path")
    mean, std = (torch.from_numpy(np.load(args.hml_dir / f"{n}.npy")).float() for n in ("Mean", "Std"))
    # MDM imports and reads its assets by paths relative to the repo root. Its `utils` is a namespace
    # package (no __init__.py), so this repo's utils.py would shadow it: take this folder off the path.
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != here]
    os.chdir(root)
    sys.path.insert(0, str(root))
    from data_loaders.humanml.scripts.motion_process import recover_from_ric
    from utils import dist_util

    device = torch.device(args.device)
    dist_util.setup_dist((device.index or 0) if device.type == "cuda" else -1)
    if args.steps is None:  # default: all of the model's training steps
        with open(model_path.parent / "args.json", encoding="utf-8") as f:
            args.steps = json.load(f)["diffusion_steps"]
    set_seed(args.seed)
    model, diffusion, mdm_args = load_mdm(model_path, args.guidance, args.steps, device)
    channels = model.njoints  # 263

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_latents:
        (args.out_dir / "latents").mkdir(exist_ok=True)

    # Without --ref_dir, lambda has no effect: run once and keep the plain file names.
    lambdas = args.phase_lambda if args.ref_dir is not None else [None]

    metadata = []
    for idx, (prompt, length) in enumerate(prompts):
        prompt_seed = args.seed + idx
        ref = load_ref(args.ref_dir, idx) if args.ref_dir is not None else None
        model_kwargs = None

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

            if model_kwargs is None:  # encode once per prompt, reused across lambdas
                model_kwargs = model_kwargs_for(model, prompt, args.num_samples, length, args.guidance, device)
            noise = make_noise(args.num_samples, length, channels, prompt_seed, ref, 1.0 if lam is None else lam,
                               args.edge_frames)
            if args.start_amp != 1.0:
                noise = noise * args.start_amp
            trajectory = sample_ddim(model, diffusion, noise, model_kwargs, args.eta, device)  # (S+1, B, L, 263)

            if args.save_latents:
                torch.save(trajectory, args.out_dir / "latents" / f"{prefix}.pt")
            final = trajectory[-1]
            hml_vec = final * std + mean
            joints = recover_from_ric(hml_vec, N_JOINTS)  # (B, L, 22, 3)
            for k, stem in enumerate(stems):
                np.savez_compressed(
                    args.out_dir / f"{stem}.npz",
                    latent=final[k].numpy().astype(np.float32),
                    hml_vec=hml_vec[k].numpy().astype(np.float32),
                    joints=joints[k].numpy().astype(np.float32),
                    text=np.array(prompt),
                    fps=np.float64(FPS),
                )
                if args.mp4:
                    save_mp4(args.out_dir / f"{stem}.mp4", joints[k].numpy(), prompt)
            print(f"[{idx + 1}/{len(prompts)}]{lam_label} seed={prompt_seed} frames={length} {prompt[:70]}",
                  flush=True)

    run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_info.update(model_path=str(model_path), mdm_diffusion_steps=mdm_args.diffusion_steps,
                    noise_schedule=mdm_args.noise_schedule)
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"args": run_info, "samples": metadata}, f, indent=2)


if __name__ == "__main__":
    main()
