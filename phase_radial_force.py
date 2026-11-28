"""The centripetal term, the radial force (polar route) and theta_dot^2 of the FFT of a denoising trajectory.

Each latent file holds one trajectory, e.g. [S, B, C, H, W]. For every FFT coefficient a[s]
(a point in the complex plane moving over steps, dt = 1, unit mass), each curve has S-2 values:
    radial_force[s] = r_ddot + centripetal = r_ddot - r * theta_dot^2
        r_ddot      = r[s+1] - 2 r[s] + r[s-1]
        theta_dot   = mean of the two adjacent wrapped phase steps
        r           = |a[s]|
    centripetal[s]  = - r * theta_dot^2                                  (always <= 0, pulls toward the origin)
    theta_dot_sq[s] = theta_dot^2
    r_ddot[s]       = r[s+1] - 2 r[s] + r[s-1]                           (amplitude acceleration, signed)
    work[s]         = Re(conj(z_ddot[s]) * dz[s]),  z_ddot = a[s+1] - 2 a[s] + a[s-1],  dz = (a[s+1] - a[s-1]) / 2
                      (energy: total force dotted with the displacement; > 0 when the force speeds up the motion)
    displacement[s] = |dz[s]|                                            (step size in the complex plane, >= 0)
    radial_disp[s]  = (r[s+1] - r[s-1]) / 2                              (signed, > 0 moves away from the origin)
    angular_disp[s] = |r[s] * theta_dot[s]|                              (arc length per step, >= 0)
radial_force is signed: > 0 pushes away from the origin, < 0 toward it.

Both are summed over the feature dim, then averaged over every other dim (frequencies, batch, ...),
giving one curve per file. Loading helpers come from latent_amp_phase_change.py.

Usage:
    python phase_radial_force.py --latent_dir outputs/flux/latents --fft_dims 3 4
    python phase_radial_force.py --model flux          # flux vs flux_ref_phase, paired by file name
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from latent_amp_phase_change import is_trellis_file, list_latents, load_latent

NAMES = ("centripetal", "radial_force", "theta_dot_sq", "r_ddot", "work", "displacement",
         "radial_disp", "angular_disp")


@torch.no_grad()
def phase_radial_force(x: torch.Tensor, fft_dims, feature_dim: int, step_dim: int = 0):
    """x: real tensor holding one trajectory. Returns (centripetal, radial_force, theta_dot_sq, r_ddot,
    work, displacement, radial_disp, angular_disp), each [S-2]."""
    nd = x.ndim
    fft_dims = sorted({d % nd for d in fft_dims})
    feature_dim, step_dim = feature_dim % nd, step_dim % nd
    if step_dim in fft_dims or feature_dim in fft_dims or step_dim == feature_dim:
        raise ValueError("step_dim, feature_dim and fft_dims must not overlap")

    a = torch.fft.rfftn(x.float(), dim=fft_dims).movedim(step_dim, 0)
    if feature_dim < step_dim:  # movedim shifted it right by one
        feature_dim += 1

    dth = torch.angle(a[1:] * a[:-1].conj())  # signed, wrapped phase step, [S-1, ...]
    thd = (dth[1:] + dth[:-1]) / 2  # central theta_dot, [S-2, ...]
    r = a.abs()
    r_ddot = r[2:] - 2 * r[1:-1] + r[:-2]
    centripetal = -r[1:-1] * thd**2  # always <= 0
    radial = r_ddot + centripetal
    
    # ALT
    z_ddot = a[2:] - 2 * a[1:-1] + a[:-2]
    radial_alt = (a[1:-1].conj() * z_ddot).real / a[1:-1].abs().clamp_min(1e-12)
    # print(f'>>>>>>', radial.mean().item() - radial_alt.mean().item())
    assert torch.allclose(radial.mean(), radial_alt.mean(), rtol=1, atol=1), "radial_force mismatch"
    
    def reduce(d):
        return d.sum(feature_dim).flatten(1).mean(1)

    dz = (a[2:] - a[:-2]) / 2  # central displacement in the complex plane per step
    work = (z_ddot.conj() * dz).real  # energy: total force (z_ddot) dotted with displacement, F . dz
    radial_disp = (r[2:] - r[:-2]) / 2  # signed, > 0 moves away from the origin
    angular_disp = (r[1:-1] * thd).abs()  # arc length per step, |r * theta_dot|
    return (reduce(centripetal), reduce(radial), reduce(thd**2), reduce(r_ddot), reduce(work),
            reduce(dz.abs()), reduce(radial_disp), reduce(angular_disp))

def file_curves(x, args):
    return {n: v.cpu().numpy() for n, v in zip(NAMES, phase_radial_force(x, args.fft_dims, args.feature_dim, args.step_dim))}


def run_single(args):
    paths = list_latents(args.latent_dir)
    trellis = is_trellis_file(paths[0])
    if args.fft_dims is None:
        args.fft_dims = (3, 4, 5) if trellis else (-2, -1)
    curves = {n: [] for n in NAMES}
    for p in paths:
        x = load_latent(p, args.stage).to(args.device)
        for n, v in file_curves(x, args).items():
            curves[n].append(v)
    curves = {n: np.stack(v) for n, v in curves.items()}  # [files, S-1] / [files, S-2]

    print(f"{len(paths)} files, shape {tuple(x.shape)}, fft_dims={args.fft_dims}, "
          f"feature_dim={args.feature_dim}, step_dim={args.step_dim}\n")
    print(f"{'':16s} {'mean':>12s} {'std':>12s}   (per-file mean over steps; std across files)")
    for n, c in curves.items():
        print(f"{n:16s} {c.mean(1).mean():12.4f} {c.mean(1).std():12.4f}")
    suffix = f"_{args.stage}" if trellis else ""
    out = args.out or args.latent_dir.parent / f"phase_radial_force{suffix}.npz"
    np.savez(out, files=np.array([p.name for p in paths]), fft_dims=np.array(args.fft_dims), **curves)
    print(f"\nper-step curves saved to {out}")


def run_model(args):
    base_paths = list_latents(args.root / args.model / "latents")
    trellis = is_trellis_file(base_paths[0])
    ref_name = f"{args.model}_ref_phase_{args.stage}" if trellis else f"{args.model}_ref_phase"
    ref_paths = {p.name: p for p in list_latents(args.root / ref_name / "latents")}
    base_by_name = {p.name: p for p in base_paths}
    names = sorted(base_by_name.keys() & ref_paths.keys())
    if not names:
        raise SystemExit("no file names in common between the two runs")
    if args.max_files is not None:
        names = names[:args.max_files]
    if args.fft_dims is None:
        args.fft_dims = (3, 4, 5) if trellis else (-2, -1)

    curves = {run: {n: [] for n in NAMES} for run in ("base", "ref_phase")}
    for name in names:
        xb = load_latent(base_by_name[name], args.stage).to(args.device)
        xr = load_latent(ref_paths[name], args.stage).to(args.device)
        if xb.shape != xr.shape:
            raise SystemExit(f"{name}: shape {tuple(xb.shape)} vs {tuple(xr.shape)}")
        for run, x in (("base", xb), ("ref_phase", xr)):
            for n, v in file_curves(x, args).items():
                curves[run][n].append(v)
    curves = {run: {n: np.stack(v) for n, v in c.items()} for run, c in curves.items()}

    print(f"{args.model} vs {ref_name}: {len(names)} pairs, fft_dims={args.fft_dims}\n")
    print("(per-pair mean over steps; ref - base is the paired difference, std across pairs)")
    print(f"{'':16s} {'base':>12s} {'ref_phase':>12s} {'ref - base':>12s} {'std':>10s} {'ref>base':>9s}")
    for n in NAMES:
        b, r = curves["base"][n].mean(1), curves["ref_phase"][n].mean(1)
        d = r - b
        print(f"{n:16s} {b.mean():12.4f} {r.mean():12.4f} {d.mean():12.4f} {d.std():10.4f} {(d > 0).mean():9.0%}")
    suffix = f"_{args.stage}" if trellis else ""
    out = args.out or args.root / f"phase_radial_force_{args.model}_vs_ref_phase{suffix}.npz"
    np.savez(out, files=np.array(names), fft_dims=np.array(args.fft_dims),
             **{f"{run}_{n}": v for run, c in curves.items() for n, v in c.items()})
    print(f"\nper-step curves ({{base,ref_phase}}_<metric>, [pairs, steps]) saved to {out}")


def main():
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--latent_dir", type=Path, default=None, help="analyze one folder of latents")
    src.add_argument("--model", default="kimodo", help="compare <root>/<model>/latents with <root>/<model>_ref_phase[_<stage>]/latents")
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--max_files", type=int, default=None, help="--model only")
    parser.add_argument("--fft_dims", type=int, nargs="+", default=None,
                        help="dims to FFT over (default -2 -1, or 3 4 5 for TRELLIS files)")
    parser.add_argument("--stage", choices=["s1", "s2"], default="s1", help="TRELLIS files only")
    parser.add_argument("--feature_dim", type=int, default=2, help="dim summed over (channels)")
    parser.add_argument("--step_dim", type=int, default=0, help="dim of consecutive denoising steps")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.latent_dir is not None:
        run_single(args)
    else:
        run_model(args)


if __name__ == "__main__":
    main()
