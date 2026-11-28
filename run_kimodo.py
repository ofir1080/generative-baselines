"""Run Kimodo text-to-motion on every prompt in a text file (one prompt per line).

Kimodo (github.com/nv-tlabs/kimodo) is a DDIM diffusion model (cosine schedule, x0 prediction) over a
normalized motion feature of shape (L, D): one row per frame at 30 fps, holding the smooth root
position, root heading, local joint positions, global joint rotations (6D), velocities and foot
contacts. For Kimodo-SMPLX-RP-v1 (22 SMPL-X joints) D = 273. Sampling runs `--steps` deterministic
DDIM steps (eta = 0) with classifier-free guidance; each prompt is generated as one segment
(no splitting on periods, unlike kimodo_gen).

The starting noise is drawn here from a seeded CPU generator, so prompt i is reproducible with seed
`base_seed + i` on any GPU (this replaces Kimodo's own torch.randn). A prompt line may end in
`#<frames>` to set its length; otherwise --num_frames is used.

For each prompt and sample k it writes <i:04d>_<k>.npz, a native Kimodo motion (posed_joints,
global_rot_mats, local_rot_mats, foot_contacts, smooth_root_pos, root_positions, global_root_heading),
after post-processing unless --no_postprocess, plus:
  latent (L, D): the final normalized latent, before post-processing
With --mp4 it also writes <i:04d>_<k>.mp4: a stick-figure video of posed_joints (y-up) with a root-following
camera at a fixed scale, a world-fixed ground grid (so travel is visible) and the prompt as the title.
For SMPL-X models it also writes <i:04d>_<k>_amass.npz in AMASS format (trans, root_orient, pose_body,
...), readable by motion_mean_norm.py and amass_amp_phase_variation.py.

--save_latents saves the trajectory x_T..x_0 as <out_dir>/latents/<i:04d>.pt, shape
(steps+1, B, L, D), normalized. For latent_amp_phase_change.py use --fft_dims 2 --feature_dim 3.

With --ref_dir, the noise takes its temporal Fourier phase from a reference latent while keeping its
own amplitude spectrum. Prompt i uses <ref_dir>/<i:04d>_0.npz if it exists: a motion written by this
script (e.g. outputs/kimodo), whose local_rot_mats and root_positions are encoded into the model's
normalized latent (see encode_motion). Otherwise it uses <ref_dir>/<i:04d>.pt: an (L, D) normalized
latent, or a --save_latents file (its final latent of sample 0 is used). The FFT runs over time, per
channel; L must match the prompt's length. --phase_lambda and --edge_frames work as in run_hym.py:
the DC and Nyquist bins keep the noise's values, so every frequency keeps the noise amplitude exactly
(unless --edge_frames is set).

Needs the Kimodo package (pip install -e <kimodo checkout>, in its own environment) or a checkout at
--kimodo_root. The model is downloaded from Hugging Face (nvidia/<model>) on first use, and so is the
LLM2Vec Llama-3-8B text encoder unless TEXT_ENCODER_URL points to a running kimodo_textencoder. Set
TEXT_ENCODER_DEVICE=cpu on GPUs with less than ~17 GB.

Usage:
    python run_kimodo.py --prompts bones_seed-100.txt --out_dir outputs/kimodo --save_latents
    python run_kimodo.py --prompts bones_seed-100.txt --ref_dir outputs/kimodo --out_dir outputs/kimodo_ref_phase \
        --save_latents
    python run_kimodo.py --no_phase --out_dir outputs/kimodo   # plain noise, ignores the --ref_dir default
    python run_kimodo.py --ref_dir outputs/kimodo --phase_lambda 5   # 0, 0.25, ..., 1
    python run_kimodo.py --ref_dir outputs/kimodo/latents            # saved latents instead
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch

from run_hym import fix_edges_and_restore_norm, load_prompts, replace_temporal_phase, set_seed
from run_trellis import lambda_tag, parse_phase_lambda

DEFAULT_MODEL = "Kimodo-SMPLX-RP-v1"


@torch.no_grad()
def encode_motion(model, local_rot_mats: torch.Tensor, root_positions: torch.Tensor) -> torch.Tensor:
    """Local joint rotations (L, J, 3, 3) and root positions (L, 3), in the model's skeleton
    -> the model's normalized latent (L, D), on CPU."""
    device = model.device
    features = model.motion_rep(local_rot_mats[None].float().to(device), root_positions[None].float().to(device),
                                to_normalize=True)
    return features[0].float().cpu()


def load_ref(model, ref_dir: Path, idx: int) -> torch.Tensor:
    """The (L, D) normalized reference latent for prompt `idx`, from either:
      <ref_dir>/<idx:04d>_0.npz: a motion written by this script (e.g. outputs/kimodo), encoded with
          `encode_motion`
      <ref_dir>/<idx:04d>.pt: an (L, D) normalized latent, or a --save_latents trajectory
          (S, B, L, D), whose final latent of sample 0 is used
    """
    motion = ref_dir / f"{idx:04d}_0.npz"
    if motion.exists():
        with np.load(motion, allow_pickle=False) as d:
            missing = {"local_rot_mats", "root_positions"} - set(d.files)
            if missing:
                raise KeyError(f"{motion}: missing {sorted(missing)}")
            rots, root = torch.from_numpy(d["local_rot_mats"]), torch.from_numpy(d["root_positions"])
        return encode_motion(model, rots, root)
    path = ref_dir / f"{idx:04d}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Reference not found: {motion} or {path}")
    ref = torch.load(path, map_location="cpu", weights_only=True).float()
    if ref.ndim == 4:
        ref = ref[-1, 0]
    if ref.ndim != 2:
        raise ValueError(f"{path}: expected an (L, D) latent or an (S, B, L, D) trajectory, got {tuple(ref.shape)}")
    return ref


def make_noise(model, num_samples: int, length: int, seed: int, ref=None, phase_lambda=1.0,
               edge_frames: int = 0) -> torch.Tensor:
    """N(0, 1) noise (B, length, D). With `ref` (length, D), it takes the ref's temporal phase
    (interpolated by `phase_lambda`); with `edge_frames`, the first and last `edge_frames` frames are
    then reset to the plain noise (energy kept)."""
    shape = (num_samples, length, model.motion_rep.motion_rep_dim)
    generator = torch.Generator(device="cpu").manual_seed(seed)  # CPU = same noise on any GPU
    noise = torch.randn(shape, generator=generator)
    if ref is None:
        return noise
    if ref.shape != shape[1:]:
        raise ValueError(f"reference latent is {tuple(ref.shape)}, but this prompt needs {shape[1:]}; "
                         f"generate the reference with the same length")
    if not 0 <= 2 * edge_frames < length:
        raise ValueError(f"--edge_frames must satisfy 0 <= 2 * edge_frames < {length} (the motion length)")
    mixed = replace_temporal_phase(noise, ref, phase_lambda)
    if edge_frames > 0:
        mixed = fix_edges_and_restore_norm(mixed, noise, edge_frames)
    return mixed


def encode_text(model, texts):
    """Kimodo's text encoding (as in Kimodo._generate): features (B, N, C) and pad mask (B, N)."""
    device = model.device
    text_feat, text_length = model.text_encoder(texts)
    text_feat = text_feat.to(device)
    empty = [len(t.strip()) == 0 for t in texts]
    text_feat[empty] = 0
    batch_size, maxlen = text_feat.shape[:2]
    lengths = torch.tensor(text_length, device=device)
    lengths[empty] = 0
    pad_mask = torch.arange(maxlen, device=device).expand(batch_size, maxlen) < lengths[:, None]
    return text_feat, pad_mask


def generate(model, prompt: str, length: int, noise: torch.Tensor, steps: int, text_cache: dict,
             post_processing: bool, cfg_kwargs: dict):
    """One prompt, from fixed `noise` (B, length, D). Returns (output dict of numpy arrays,
    trajectory (steps+1, B, length, D) on CPU, normalized, x_T first)."""
    record = {}

    def fixed_generate(texts, max_frames, num_denoising_steps, pad_mask, first_heading_angle, motion_mask,
                       observed_motion, cfg_weight=2.0, text_feat=None, text_pad_mask=None, guide_masks=None,
                       cfg_type=None, progress_bar=None):
        # Same loop as Kimodo._generate, but starting from `noise` and keeping every step.
        assert noise.shape[:2] == (len(texts), max_frames), "noise shape mismatch"
        if text_feat is None:
            if "feat" not in text_cache:
                text_cache["feat"] = encode_text(model, texts)
            text_feat, text_pad_mask = text_cache["feat"]
        if motion_mask is not None and motion_mask.dtype == torch.bool:
            motion_mask = 1 * motion_mask
        device = model.device
        cur = noise.to(device)
        trajectory = [cur.float().cpu()]
        n_steps = torch.tensor([num_denoising_steps], device=device)
        model.diffusion.calc_diffusion_vars(model.diffusion.space_timesteps(n_steps[0])[0])
        for i in reversed(range(num_denoising_steps)):
            t = torch.full((cur.shape[0],), i, device=device, dtype=torch.long)
            with torch.inference_mode():
                cur = model.denoising_step(cur, pad_mask, text_feat, text_pad_mask, t, first_heading_angle,
                                           motion_mask, observed_motion, n_steps, cfg_weight,
                                           guide_masks=guide_masks, cfg_type=cfg_type)
            trajectory.append(cur.float().cpu())
        record["trajectory"] = torch.stack(trajectory)
        return cur

    model._generate = fixed_generate  # instance attribute shadows the method
    try:
        out = model([prompt] * noise.shape[0], length, num_denoising_steps=steps, multi_prompt=False,
                    post_processing=post_processing, return_numpy=True, **cfg_kwargs)
    finally:
        del model._generate
    return out, record["trajectory"]


def save_mp4(path: Path, joints: np.ndarray, parents, title: str, fps: float, half_width: float = 1.5) -> None:
    """Stick-figure video of `joints` (L, J, 3), y-up, as in Kimodo's posed_joints. The camera follows the
    root (joint 0) in the ground plane at a fixed scale, and a world-fixed ground grid shows travel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    # world (x, y up, z) -> plot (x, z, y up)
    pts = joints[..., [0, 2, 1]]
    root = pts[:, 0, :2]
    fig = plt.figure(figsize=(6, 6), dpi=100)
    ax = fig.add_subplot(projection="3d")
    writer = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    fig.suptitle("\n".join(textwrap.wrap(title, 60)[:3]), fontsize=9)
    bones = [(j, int(p)) for j, p in enumerate(parents) if p >= 0]
    with writer.saving(fig, str(path), dpi=100):
        for t in range(len(pts)):
            ax.cla()
            cx, cy = root[t]
            ax.set_xlim(cx - half_width, cx + half_width)
            ax.set_ylim(cy - half_width, cy + half_width)
            ax.set_zlim(0, 2 * half_width)
            ax.set_position((-0.15, -0.15, 1.3, 1.3))
            ax.set_box_aspect((1, 1, 1))
            ax.view_init(elev=15, azim=-70)
            ax.set_axis_off()
            # ground grid at integer metres, fixed in the world, clipped to the camera window
            x0, x1, y0, y1 = cx - half_width, cx + half_width, cy - half_width, cy + half_width
            for g in range(int(np.ceil(x0)), int(np.floor(x1)) + 1):
                ax.plot([g, g], [y0, y1], [0, 0], color="0.75", lw=0.8)
            for g in range(int(np.ceil(y0)), int(np.floor(y1)) + 1):
                ax.plot([x0, x1], [g, g], [0, 0], color="0.75", lw=0.8)
            ax.plot(root[: t + 1, 0], root[: t + 1, 1], np.zeros(t + 1), color="tab:red", lw=1)
            for j, p in bones:
                ax.plot(*zip(pts[t, j], pts[t, p]), color="tab:blue", lw=2)
            ax.scatter(*pts[t].T, color="k", s=6)
            writer.grab_frame()
    plt.close(fig)


def cfg_from_args(args, parser) -> dict:
    """--cfg_type / --cfg_weight -> kwargs for Kimodo.__call__ ({} keeps the model's defaults)."""
    if args.cfg_type is None and args.cfg_weight is None:
        return {}
    w = args.cfg_weight
    cfg_type = args.cfg_type or ("regular" if len(w) == 1 else "separated")
    if cfg_type == "nocfg":
        if w is not None:
            parser.error("--cfg_weight is not used with --cfg_type nocfg")
        return {"cfg_type": "nocfg"}
    if w is None or len(w) != (1 if cfg_type == "regular" else 2):
        parser.error(f"--cfg_type {cfg_type} needs {1 if cfg_type == 'regular' else 2} --cfg_weight value(s)")
    return {"cfg_type": cfg_type, "cfg_weight": float(w[0]) if cfg_type == "regular" else [float(x) for x in w]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=Path("bones_seed-100.txt"),
                        help="Text file, one motion prompt per line")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/kimodo_ref_phase"))
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Kimodo model name, e.g. Kimodo-SMPLX-RP-v1")
    parser.add_argument("--kimodo_root", type=Path, default=None,
                        help="Path to a Kimodo checkout, if the package is not installed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_samples", type=int, default=1, help="Motions per prompt")
    parser.add_argument("--num_frames", type=int, default=150,
                        help="Motion length at 30 fps (a `#<frames>` prompt suffix overrides it)")
    parser.add_argument("--steps", type=int, default=100, help="DDIM steps (default: 100, as kimodo_gen)")
    parser.add_argument("--cfg_type", choices=["nocfg", "regular", "separated"], default=None,
                        help="Classifier-free guidance mode (default: the model's)")
    parser.add_argument("--cfg_weight", type=float, nargs="+", default=None,
                        help="One weight for regular, two (text, constraint) for separated (default: the model's)")
    parser.add_argument("--no_postprocess", action="store_true",
                        help="Skip Kimodo's foot-skate post-processing (always skipped for G1 models)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--save_latents", action="store_true",
        help="Save the trajectory, x_T to x_0, as <out_dir>/latents/<i:04d>.pt, shape (steps+1, B, L, D)",
    )
    parser.add_argument("--mp4", action="store_true",
                        help="Also write <i:04d>_<k>.mp4 per sample: a stick-figure video of the motion")
    parser.add_argument("--skip_existing", action="store_true", help="Skip prompts whose .npz files already exist")
    parser.add_argument(
        "--ref_dir", type=Path, default='outputs/kimodo',
        help="Prompt i takes its noise phase from <ref_dir>/<i:04d>_0.npz, a motion from this script "
        "(e.g. outputs/kimodo), encoded to the model's latent; or else from <ref_dir>/<i:04d>.pt, an (L, D) "
        "latent or a --save_latents file (e.g. outputs/kimodo/latents). Default: plain noise",
    )
    parser.add_argument(
        "--no_phase", action="store_true",
        help="Ignore --ref_dir and start from plain seeded noise (same as the reference-free run)",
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
    cfg_kwargs = cfg_from_args(args, parser)
    if args.no_phase:
        args.ref_dir = None

    for name in ("prompts", "out_dir", "ref_dir"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.save_latents and args.ref_dir is not None and args.out_dir / "latents" == args.ref_dir:
        parser.error("--ref_dir must differ from <out_dir>/latents when using --save_latents")
    # Mixing outputs into the reference folder would make later runs pick up the wrong references.
    if args.ref_dir is not None and args.out_dir == args.ref_dir:
        parser.error("--out_dir must differ from --ref_dir")
    prompts = load_prompts(args.prompts, args.num_frames)

    if args.kimodo_root is not None:
        root = args.kimodo_root.expanduser().resolve()
        if not (root / "kimodo").is_dir():
            parser.error(f"no Kimodo checkout at {root}; pass --kimodo_root")
        sys.path.insert(0, str(root))
    from kimodo import load_model
    from kimodo.exports.motion_io import save_kimodo_npz

    set_seed(args.seed)
    model, resolved = load_model(args.model, device=args.device, default_family="Kimodo", return_resolved_name=True)
    post_processing = not args.no_postprocess and "g1" not in resolved
    amass = None
    if "smplx" in resolved:
        from kimodo.exports.smplx import AMASSConverter

        amass = AMASSConverter(skeleton=model.skeleton, fps=model.fps)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_latents:
        (args.out_dir / "latents").mkdir(exist_ok=True)

    # Without --ref_dir, lambda has no effect: run once and keep the plain file names.
    lambdas = args.phase_lambda if args.ref_dir is not None else [None]

    metadata = []
    for idx, (prompt, length) in enumerate(prompts):
        prompt_seed = args.seed + idx
        ref = load_ref(model, args.ref_dir, idx) if args.ref_dir is not None else None
        text_cache = {}  # encode once per prompt, reused across lambdas

        # Every lambda uses the same seed, so only the phase mix changes between them.
        for lam in lambdas:
            prefix = f"{idx:04d}" if lam is None else f"{idx:04d}" # _{lambda_tag(lam)}"
            lam_label = "" if lam is None else f" lambda={lam:g}"
            stems = [f"{prefix}_{k}" for k in range(args.num_samples)]
            sample = {"index": idx, "prompt": prompt, "seed": prompt_seed, "frames": length, "files": stems}
            if lam is not None:
                sample["phase_lambda"] = lam
            metadata.append(sample)

            if args.skip_existing and all((args.out_dir / f"{s}.npz").exists() for s in stems):
                continue

            noise = make_noise(model, args.num_samples, length, prompt_seed, ref, 1.0 if lam is None else lam,
                               args.edge_frames)
            out, trajectory = generate(model, prompt, length, noise, args.steps, text_cache, post_processing,
                                       cfg_kwargs)

            if args.save_latents:
                torch.save(trajectory, args.out_dir / "latents" / f"{prefix}.pt")
            for k, stem in enumerate(stems):
                single = {key: v[k] for key, v in out.items() if isinstance(v, np.ndarray) and v.ndim > 0}
                single["latent"] = trajectory[-1, k].numpy()
                save_kimodo_npz(str(args.out_dir / f"{stem}.npz"), single)
                if args.mp4:
                    save_mp4(args.out_dir / f"{stem}.mp4", single["posed_joints"],
                             model.skeleton.joint_parents.tolist(), prompt, model.fps)
                if amass is not None:
                    amass.convert_save_npz({key: v[k:k + 1] for key, v in out.items()},
                                           str(args.out_dir / f"{stem}_amass.npz"))
            print(f"[{idx + 1}/{len(prompts)}]{lam_label} seed={prompt_seed} frames={length} {prompt[:70]}",
                  flush=True)

    run_info = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_info.update(resolved_model=resolved, post_processing=post_processing, cfg=cfg_kwargs)
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"args": run_info, "samples": metadata}, f, indent=2)


if __name__ == "__main__":
    main()
