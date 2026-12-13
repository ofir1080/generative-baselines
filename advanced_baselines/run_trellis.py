"""TRELLIS text-to-3D with reference-phase control: the same interface as the image models (see common.py).

TRELLIS samples in two flow-matching stages, x_t = (1 - t) x0 + (sigma_min + (1 - sigma_min) t) eps:
  s1  sparse structure: a dense latent (8, 16, 16, 16), decoded to occupied voxels on a 64^3 grid (the geometry)
  s2  structured latent: an 8-dim feature per occupied voxel, decoded to Gaussians and a mesh (the appearance)
Phase operations are per-channel 3D FFTs: on the 16^3 grid in s1, and in s2 on the 64^3 voxel grid with the sparse
features scattered onto it (zeros at empty voxels).

The reference R is a final latent of an earlier TRELLIS run, <ref_dir>/<R:04d>.pt (a --save_latents file of the
root run_trellis.py: ss_latents[-1, 0] for s1, slat_feats[-1] at slat_coords for s2).

swap (no --sigma): each selected stage's noise keeps its amplitude and moves its phase toward the reference's by
    --lambda (s2: on the dense grid, read back at the voxels and renormalized to N(0, 1) per channel).
inject (--sigma S): plain noise; at the first step of a selected stage with t <= S, the model's x0 estimate is moved
    toward x_phi by --lambda and the model's noise estimate is kept. Only the phase moves (shortest arc per frequency,
    0 = unchanged, 1 = x_phi's phase); x0 keeps its own amplitude spectrum and (--keep_dc, default) its zero frequency. --inject_amp (the earlier behaviour) also
    moves the amplitude toward x_phi's, so lambda 1 replaces x0 by x_phi. x_phi: s1, the reference's phase on its shell-RMS amplitude; s2, the same on the
    reference's mean-removed features, read at this sample's voxels and matched to the reference's per-channel
    feature mean and std (as root run_trellis.py's phase_signal_feats).
--chroma_direct: TRELLIS has no image VAE to take a gray copy through, but its stages split the same way: s1 is the
    geometry (structure), s2 the appearance (colour and material). --chroma_direct moves only s1, so the object has
    the reference's structure and the prompt's appearance; without it both stages are moved (--stages overrides).

Earlier findings (root run_trellis.py, phase in the signal): s1 fixes coarse shape at high t (rescale_t = 3), so
TRELLIS needs lower levels than FLUX: 0.8 takes another object's layout, <= 0.75 its shape.

Needs the `trellis` conda env and a TRELLIS checkout (--trellis_root, default ~/TRELLIS).

Usage:
    python advanced_baselines/run_trellis.py --prompt 3 --ref_id 19 --sigma 0.8 --lambda 1 --chroma_direct
    python advanced_baselines/run_trellis.py --prompt 3 --ref_id 19 --sigma 0.8 --lambda 1          # both stages
    python advanced_baselines/run_trellis.py --prompt 3 --ref_id 19 --lambda 0.5 --stages s1        # phase swap
    python advanced_baselines/run_trellis.py --pairs 3:19 5:21 --sigma 0.9 0.8 0.7 --chroma_direct  # sweep
"""

import argparse
import importlib.util
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DIMS = (-3, -2, -1)


# ---------------------------------------------------------------------------------------------------------- phase

def wrap(x):
    return torch.remainder(x + math.pi, 2 * math.pi) - math.pi


def shell_rms_amp(x: torch.Tensor) -> torch.Tensor:
    """|FFT3(x)| replaced by its RMS over spherical shells of integer radius, per channel (radial spectrum only)."""
    r = x.shape[-1]
    f = torch.fft.fftfreq(r, device=x.device) * r
    shell = (f[:, None, None] ** 2 + f[None, :, None] ** 2 + f[None, None, :] ** 2).sqrt().round().long().flatten()
    power = torch.fft.fftn(x.float(), dim=DIMS).abs().flatten(-3) ** 2
    sums = torch.zeros(*power.shape[:-1], int(shell.max()) + 1, device=x.device)
    sums.scatter_add_(-1, shell.expand_as(power), power)
    return (sums / torch.bincount(shell).float()).sqrt()[..., shell].reshape(x.shape)


def phase_image(ref: torch.Tensor) -> torch.Tensor:
    """x_phi: the reference's phase on its shell-RMS amplitude."""
    return torch.fft.ifftn(torch.polar(shell_rms_amp(ref), torch.angle(torch.fft.fftn(ref.float(), dim=DIMS))),
                           dim=DIMS).real


def swap_phase(noise: torch.Tensor, ref: torch.Tensor, lam: float) -> torch.Tensor:
    nf, rf = torch.fft.fftn(noise.float(), dim=DIMS), torch.fft.fftn(ref.float(), dim=DIMS)
    ph = torch.angle(nf)
    return torch.fft.ifftn(torch.polar(nf.abs(), ph + lam * wrap(torch.angle(rf) - ph)), dim=DIMS).real


def move_toward(x: torch.Tensor, target: torch.Tensor, lam: float, phase_only: bool = False,
                keep_dc: bool = False) -> torch.Tensor:
    """Per frequency: amplitude (1 - lam)|X| + lam|T| (|X| with phase_only), phase angle X + lam * wrap(angle T - angle X).
    With keep_dc the zero frequency (per-channel mean) stays x's: its phase is only a sign, so taking the target's
    would flip the channel mean at x's own magnitude."""
    xf, tf = torch.fft.fftn(x.float(), dim=DIMS), torch.fft.fftn(target.float(), dim=DIMS)
    amp = xf.abs() if phase_only else ((1 - lam) * xf.abs() + lam * tf.abs()).clamp_min(0)
    ph = torch.angle(xf)
    out = torch.polar(amp, ph + lam * wrap(torch.angle(tf) - ph))
    if keep_dc:
        out[..., 0, 0, 0] = xf[..., 0, 0, 0]
    return torch.fft.ifftn(out, dim=DIMS).real


def scatter(feats, coords, grid):
    """(M, C) features at coords (M, 4) [b, x, y, z] -> dense (B, C, R, R, R), zeros elsewhere."""
    b, x, y, z = coords.long().unbind(1)
    dense = feats.new_zeros(int(b.max()) + 1, feats.shape[1], grid, grid, grid)
    dense[b, :, x, y, z] = feats
    return dense


def gather(dense, coords):
    b, x, y, z = coords.long().unbind(1)
    return dense[b, :, x, y, z]


def slat_phase_feats(coords: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """s2 x_phi at `coords`: the phase image of the reference's mean-removed features (dense (C, R, R, R), zeros at
    empty voxels), read at coords and matched per sample and channel to the reference's feature mean and std."""
    ref = ref.float()
    occ = ref.abs().sum(0) > 0
    mu, sd = ref[:, occ].mean(1), ref[:, occ].std(1)
    x_phi = phase_image((ref - mu[:, None, None, None]) * occ)
    b = coords[:, 0].long()
    v = gather(x_phi[None].expand(int(b.max()) + 1, -1, -1, -1, -1), coords.to(ref.device))
    out = torch.empty_like(v)
    for bi in b.unique():
        m = b == bi
        out[m] = (v[m] - v[m].mean(0)) / v[m].std(0) * sd + mu
    return out


# -------------------------------------------------------------------------------------------------------- sampling

def time_schedule(steps: int, rescale_t: float) -> np.ndarray:
    """FlowEulerSampler.sample's noise levels, 1 -> 0."""
    t = np.linspace(1, 0, steps + 1)
    return rescale_t * t / (1 + (rescale_t - 1) * t)


@torch.no_grad()
def run_sampler(sampler, model, x, cond, params, inject=None, sigma=None):
    """The TRELLIS flow sampler (Euler, CFG with its guidance interval), step by step. inject(x0) -> x0' is applied
    once, at the first step with t <= sigma: the step goes to (1 - t') x0' + sigma(t') eps with the model's eps.
    Returns the final state and the level injected at (or None)."""
    kwargs = {k: v for k, v in params.items() if k not in ("steps", "rescale_t")}
    t_seq = time_schedule(params["steps"], params.get("rescale_t", 1.0))
    smin, level = sampler.sigma_min, None
    for t, t_prev in zip(t_seq[:-1], t_seq[1:]):
        t, t_prev = float(t), float(t_prev)
        out = sampler.sample_once(model, x, t, t_prev, **cond, **kwargs)
        x_next = out.pred_x_prev
        if inject is not None and level is None and t <= sigma + 1e-6:
            level = t
            eps = sampler._xstart_to_eps(x, t, out.pred_x_0)
            x_next = (1 - t_prev) * inject(out.pred_x_0) + (smin + (1 - smin) * t_prev) * eps
        x = x_next
    return x, level


def load_ref(ref_dir: Path, idx: int, grid: int = 64):
    """<ref_dir>/<idx:04d>.pt -> (s1 (8, 16, 16, 16), s2 dense (8, grid^3)) from a --save_latents file (sample 0)."""
    path = ref_dir / f"{idx:04d}.pt"
    if not path.exists():
        raise FileNotFoundError(f"reference latent not found: {path}")
    d = torch.load(path, map_location="cpu", weights_only=True)
    s1 = d["ss_latents"][-1, 0].float()
    keep = d["slat_coords"][:, 0] == 0
    s2 = scatter(d["slat_feats"][-1].float()[keep], d["slat_coords"][keep], grid)[0]
    return s1, s2


def mode_tag(sigma, lam, chroma_direct, stages, inject_amp=False, keep_dc=False):
    tag = f"swap_l{lam:g}" if sigma is None else (f"inject_s{sigma:g}_l{lam:g}" + ("_cd" if chroma_direct else "")
                                                  + ("" if inject_amp else "_ph") + ("_dc" if keep_dc else ""))
    return tag + f"_{stages}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompt", type=int, default=None, metavar="P_ID", help="Prompt index. Default: every prompt")
    p.add_argument("--ref_id", type=int, default=None, help="Reference index. Default: the prompt's own")
    p.add_argument("--pairs", nargs="+", default=None, metavar="P:R", help="Prompt:reference pairs, one model load")
    p.add_argument("--sigma", type=float, nargs="+", default=None, metavar="S",
                   help="Inject mode at the first step with t <= S (several values sweep). Without it: swap mode")
    p.add_argument("--lambda", dest="lam", type=float, nargs="+", default=[1.0],
                   help="How far toward the reference: 0 = none, 1 = fully (default). Several values sweep")
    p.add_argument("--chroma_direct", action="store_true",
                   help="Reference structure (stage 1) only; the prompt keeps its appearance (stage 2)")
    p.add_argument("--inject_amp", action="store_true",
                   help="Inject mode: also move x0's amplitude toward x_phi's (the earlier behaviour). Default: phase "
                        "only, x0 keeps its own amplitude spectrum")
    p.add_argument("--keep_dc", action=argparse.BooleanOptionalAction, default=True,
                   help="Inject mode: keep x0's zero frequency (per-channel mean); only the other frequencies take "
                        "the reference's phase (default on; --no-keep_dc takes the DC's sign from x_phi too)")
    p.add_argument("--stages", choices=["s1", "s2", "both"], default=None,
                   help="Stages to apply to (default: s1 with --chroma_direct, else both)")
    p.add_argument("--seed", type=int, default=42,
                   help="Sample k of prompt P: stage 1 seed + P + k, stage 2 that + 1e6 (so with --seed 42, "
                        "--lambda 0 reproduces outputs/trellis)")
    p.add_argument("--num_seeds", type=int, default=1)
    p.add_argument("--prompts", type=Path, default=ROOT / "prompts_3d.txt")
    p.add_argument("--ref_dir", type=Path, default=ROOT / "outputs/trellis/latents")
    p.add_argument("--out_dir", type=Path, default=ROOT / "outputs/advanced_baselines/trellis",
                   help="Each setting goes to <out_dir>/<mode>")
    p.add_argument("--model", default="microsoft/TRELLIS-text-xlarge")
    p.add_argument("--trellis_root", type=Path, default=Path("~/TRELLIS"))
    p.add_argument("--ss_steps", type=int, default=None)
    p.add_argument("--slat_steps", type=int, default=None)
    p.add_argument("--render", action="store_true", help="Also save a turntable mp4")
    p.add_argument("--save_coords", action="store_true",
                   help="Also save the occupied voxels (M, 3) on the 64^3 grid as <name>_coords.pt")
    p.add_argument("--simplify", type=float, default=0.95)
    p.add_argument("--texture_size", type=int, default=1024)
    p.add_argument("--skip_existing", action="store_true")
    args = p.parse_args()
    if args.sigma is not None and not all(0 < s <= 1 for s in args.sigma):
        p.error("--sigma must be in (0, 1] (1 = inject at the first step)")
    if args.chroma_direct and args.sigma is None:
        p.error("--chroma_direct only applies in inject mode; pass --sigma")
    if args.chroma_direct and args.stages not in (None, "s1"):
        p.error("--chroma_direct keeps the prompt's stage 2; it means --stages s1")
    if args.pairs and (args.prompt is not None or args.ref_id is not None):
        p.error("--pairs sets the prompt and reference; drop --prompt / --ref_id")
    stages = args.stages or ("s1" if args.chroma_direct else "both")
    do_s1, do_s2 = stages in ("s1", "both"), stages in ("s2", "both")

    os.environ.setdefault("SPCONV_ALGO", "native")
    if "ATTN_BACKEND" not in os.environ and importlib.util.find_spec("flash_attn") is None:
        os.environ["ATTN_BACKEND"] = "xformers"
    sys.path.insert(0, str(args.trellis_root.expanduser().resolve()))
    from trellis.modules import sparse as sp
    from trellis.pipelines import TrellisTextTo3DPipeline
    from trellis.utils import postprocessing_utils, render_utils

    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    pipe = TrellisTextTo3DPipeline.from_pretrained(args.model)
    pipe.cuda()
    dev = pipe.device
    ss_params, slat_params = dict(pipe.sparse_structure_sampler_params), dict(pipe.slat_sampler_params)
    if args.ss_steps:
        ss_params["steps"] = args.ss_steps
    if args.slat_steps:
        slat_params["steps"] = args.slat_steps
    ss_model, slat_model = pipe.models["sparse_structure_flow_model"], pipe.models["slat_flow_model"]
    decoder = pipe.models["sparse_structure_decoder"]
    slat_std = torch.tensor(pipe.slat_normalization["std"])[None].to(dev)
    slat_mean = torch.tensor(pipe.slat_normalization["mean"])[None].to(dev)

    with open(args.prompts, encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    if args.pairs:
        jobs = [tuple(int(v) for v in pr.split(":")) for pr in args.pairs]
    else:
        jobs = [(q, q if args.ref_id is None else args.ref_id)
                for q in (range(len(prompts)) if args.prompt is None else [args.prompt])]
    settings = [(s, lam) for s in (args.sigma or [None]) for lam in args.lam]

    for q, r in jobs:
        ref_s1, ref_s2 = load_ref(args.ref_dir, r)
        cond = pipe.get_cond([prompts[q]])
        for k in range(args.num_seeds):
            seed = args.seed + q + k
            name = f"p{q:04d}_r{r:04d}_seed{seed}"
            for sigma, lam in settings:
                out_dir = args.out_dir / mode_tag(sigma, lam, args.chroma_direct, stages, args.inject_amp,
                                                     args.sigma is not None and args.keep_dc)
                if args.skip_existing and (out_dir / f"{name}.glb").exists():
                    continue
                out_dir.mkdir(parents=True, exist_ok=True)
                levels = {}

                # stage 1: structure
                noise = torch.randn(1, ss_model.in_channels, *ref_s1.shape[-3:],
                                    generator=torch.Generator().manual_seed(seed))
                inject = None
                if do_s1 and sigma is None:
                    noise = swap_phase(noise, ref_s1, lam)
                elif do_s1:
                    x_phi = phase_image(ref_s1).to(dev)
                    inject = lambda x0: move_toward(x0, x_phi, lam, not args.inject_amp, args.keep_dc)  # noqa: E731
                ss, levels["s1"] = run_sampler(pipe.sparse_structure_sampler, ss_model, noise.to(dev), cond,
                                               ss_params, inject, sigma)
                coords = torch.argwhere(decoder(ss) > 0)[:, [0, 2, 3, 4]].int()
                if coords.shape[0] == 0:
                    print(f"prompt={q} ref={r} seed={seed}: empty structure, skipped", flush=True)
                    continue

                # stage 2: appearance
                feats = torch.randn(coords.shape[0], slat_model.in_channels,
                                    generator=torch.Generator().manual_seed(seed + 1_000_000)).to(dev)
                inject = None
                if do_s2 and sigma is None:
                    out = gather(swap_phase(scatter(feats, coords, ref_s2.shape[-1]), ref_s2.to(dev), lam), coords)
                    feats = (out - out.mean(0)) / out.std(0)
                elif do_s2:
                    phi_feats = slat_phase_feats(coords, ref_s2.to(dev))

                    def inject(x0, phi_feats=phi_feats):
                        g = ref_s2.shape[-1]
                        moved = move_toward(scatter(x0.feats.float(), coords, g), scatter(phi_feats, coords, g), lam,
                                            not args.inject_amp, args.keep_dc)
                        return x0.replace(gather(moved, coords).to(x0.feats.dtype))
                try:
                    slat, levels["s2"] = run_sampler(pipe.slat_sampler, slat_model,
                                                     sp.SparseTensor(feats=feats, coords=coords), cond,
                                                     slat_params, inject, sigma)
                    with torch.no_grad():
                        outputs = pipe.decode_slat(slat * slat_std + slat_mean, formats=["mesh", "gaussian"])
                except RuntimeError as e:
                    if "int32" not in str(e):
                        raise
                    print(f"prompt={q} ref={r} seed={seed}: {coords.shape[0]} voxels overflow spconv, skipped")
                    torch.cuda.empty_cache()
                    continue

                gaussian, mesh = outputs["gaussian"][0], outputs["mesh"][0]
                glb = postprocessing_utils.to_glb(gaussian, mesh, simplify=args.simplify,
                                                  texture_size=args.texture_size, verbose=False)
                glb.export(str(out_dir / f"{name}.glb"))
                gaussian.save_ply(str(out_dir / f"{name}.ply"))
                if args.save_coords:
                    torch.save(coords[:, 1:].to(torch.int16).cpu(), out_dir / f"{name}_coords.pt")
                import imageio
                views = render_utils.render_video(gaussian, resolution=256, num_frames=4, verbose=False)["color"]
                imageio.imwrite(out_dir / f"{name}.png", np.concatenate(views, 1))  # 4-view preview strip
                if args.render:
                    imageio.mimsave(out_dir / f"{name}.mp4",
                                    render_utils.render_video(gaussian, verbose=False)["color"], fps=30)
                rec = {"file": name, "prompt_index": q, "ref_index": r, "seed": seed, "prompt": prompts[q],
                       "mode": "swap" if sigma is None else "inject", "sigma": sigma, "lambda": lam,
                       "chroma_direct": args.chroma_direct, "inject_amp": args.inject_amp, "keep_dc": args.keep_dc, "stages": stages, "inject_level": levels,
                       "voxels": int(coords.shape[0]), "model": args.model}
                with open(out_dir / "metadata.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                lv = {s: round(v, 4) for s, v in levels.items() if v is not None}
                print(f"trellis prompt={q} ref={r} seed={seed} voxels={coords.shape[0]}"
                      f"{f' injected at {lv}' if lv else ''} -> {out_dir / name}.glb", flush=True)


if __name__ == "__main__":
    main()
