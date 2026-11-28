"""How much does the FFT of the latent change between consecutive denoising steps?

Each latent file holds one trajectory, e.g. [S, B, C, H, W] (image) or
[S, B, C, T, H, W] (video), where S is the step dim. For each file:
    a = rfftn(x, dim=fft_dims)            # FFT over the chosen dims
    prev, nxt = a[s], a[s + 1]            # consecutive steps
    delta_amp    = | |nxt| - |prev| |
    delta_phase  = | angle(nxt * conj(prev)) |   (wrapped to [0, pi])
    delta_norm   = | nxt - prev |
    delta_logamp = log(|nxt| / |prev|)           (signed radial change)
    step_angle   = atan2(delta_phase, delta_logamp), in degrees

Each coefficient is also a point in the complex plane moving over steps. The
force is its second difference (acceleration, unit mass), split relative to the
origin using the unit direction u of the middle point:
    acc              = a[s+1] - 2 a[s] + a[s-1]
    force            = | acc |
    force_radial     = | Re(acc * conj(u)) |   (pushes amplitude up/down)
    force_tangential = | Im(acc * conj(u)) |   (rotates the phase)
    force_radial_signed = Re(acc * conj(u))    (> 0 away from the origin, < 0 toward it)
    a_r = r_ddot - r*theta_dot^2, split into two signed curves (polar route, wrapped phase increments):
    radial_r_ddot       = r[s+1] - 2 r[s] + r[s-1]        (amplitude acceleration)
    radial_centripetal  = -r[s] * theta_dot^2, theta_dot = mean of the two adjacent wrapped phase steps (always <= 0)
These give curves of length S-2 and are reduced like the first four. The two polar terms add up to
force_radial_signed only for small phase steps (the Cartesian second difference differs by ~phi^4/24).

delta_phase and delta_logamp are the imaginary and real parts of log(nxt / prev).
delta_logamp is signed, so summed over steps it gives log(|a_0| / |a_T|), the
amplification of each coefficient. step_angle is the direction of the step:
0 = pure amplitude growth, 90 = pure phase rotation, 180 = pure shrinking.

The first four are summed over the feature dim, then averaged over every other
dim (frequencies, batch, ...). step_angle is averaged over all dims, features
included, so it stays in degrees. Each gives one curve of length S-1 per file.
Coefficients that are zero at either step add 0 to delta_logamp and are left out
of step_angle, as are coefficients that did not change.

Dims are indices into the tensor as stored on disk (negative allowed).

TRELLIS latent files (dicts saved by run_trellis.py --save_latents) are turned into a dense
tensor first, picked with --stage:
    s1: ss_latents as stored, [S, B, 8, 16, 16, 16]
    s2: slat_feats [S, M, 8] scattered onto the voxel grid by slat_coords,
        [S, B, 8, 64, 64, 64], with zeros at empty voxels
For these, --fft_dims defaults to 3 4 5 (the three spatial axes).

Usage:
    python latent_amp_phase_change.py --latent_dir outputs/flux/latents --fft_dims 3 4
    python latent_amp_phase_change.py --latent_dir outputs/ltx25/latents --fft_dims 3   # temporal FFT
    python latent_amp_phase_change.py --latent_dir outputs/trellis/latents --stage s1
    python latent_amp_phase_change.py --latent_dir outputs/trellis/latents --stage s2
    python latent_amp_phase_change.py --model flux                  # flux vs flux_ref_phase
    python latent_amp_phase_change.py --model trellis --stage s1    # trellis vs trellis_ref_phase_s1

--model X compares the two runs outputs/X/latents and outputs/X_ref_phase/latents
(TRELLIS: outputs/X_ref_phase_<stage>/latents). Files are paired by name (the same
prompt/seed); only names present in both runs are used, so both sides have the same
number of samples, and each pair must have the same shape. Every metric is computed for
both files of a pair, and the paired difference ref_phase - base is reported
(mean and std across pairs).

--gap_breakdown (with --model) also groups every FFT coefficient (all non-step dims,
features included) by its start-to-end phase gap |angle(a_last * conj(a_first))| and
reports, per gap bin and run:
    share       fraction of coefficients in the bin
    travelled   total phase travelled, sum over steps of |delta_phase|, in degrees
    dip         min over steps of |a| divided by the smaller of |a_first|, |a_last|
                (1 = never below either end; small = the amplitude collapsed on the way)
    net_logamp  log(|a_last| / |a_first|)
Coefficients that are zero at the first or last step are left out.

--energy_map (with --model) compares the kinetic energy of every FFT coefficient (time = step index):
    energy = 1/2 sum_s |a[s+1]-a[s]|^2,  chord = |a[T]-a[0]|^2 / (2T)  (energy of the straight path
    between the same endpoints), excess = energy - chord (detour / uneven speed). Sums over pairs are saved per coefficient (feature dim and fft dims kept); the
    printed table gives the median over coefficients per radial-frequency band of log(E_ref / E_base).
    Since ref_phase changes the start, chord differs between runs; excess isolates the path shape.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

EXTS = {".pt", ".npy", ".npz"}


def trellis_to_dense(d: dict, stage: str, grid: int = 64) -> torch.Tensor:
    """A run_trellis.py latents dict -> one stage's trajectory as a dense tensor.
    s1: [S, B, 8, 16, 16, 16]. s2: [S, B, 8, grid, grid, grid], zeros at empty voxels."""
    if stage == "s1":
        return d["ss_latents"]
    feats, coords = d["slat_feats"], d["slat_coords"].long()  # [S, M, C], [M, 4]
    b, x, y, z = coords.unbind(1)
    dense = feats.new_zeros(feats.shape[0], int(b.max()) + 1, feats.shape[2], grid, grid, grid)
    dense[:, b, :, x, y, z] = feats.transpose(0, 1)  # index result is [M, S, C]
    return dense


def load_latent(path: Path, stage: str = "s1") -> torch.Tensor:
    """Load one trajectory as a tensor. TRELLIS dicts are converted with `trellis_to_dense`."""
    if path.suffix == ".pt":
        x = torch.load(path, map_location="cpu")
    elif path.suffix == ".npy":
        x = torch.from_numpy(np.load(path))
    else:
        with np.load(path) as d:
            x = torch.from_numpy(d[d.files[0]])
    if isinstance(x, dict) and "ss_latents" in x:
        x = trellis_to_dense(x, stage)
    if not torch.is_tensor(x):
        raise TypeError(f"{path}: expected a tensor, got {type(x)}")
    return x


def is_trellis_file(path: Path) -> bool:
    if path.suffix != ".pt":
        return False
    x = torch.load(path, map_location="cpu")
    return isinstance(x, dict) and "ss_latents" in x


@torch.no_grad()
def amp_phase_change(x: torch.Tensor, fft_dims, feature_dim: int, step_dim: int = 0, eps: float = 1e-6):
    """x: real tensor holding one trajectory.
    Returns delta_amp, delta_phase, delta_norm, delta_logamp, step_angle: each [S-1]
    (one value per step pair), then force, force_radial, force_tangential, force_radial_signed,
    radial_r_ddot, radial_centripetal: each [S-2]
    (one value per step triple)."""
    nd = x.ndim
    fft_dims = sorted({d % nd for d in fft_dims})
    feature_dim, step_dim = feature_dim % nd, step_dim % nd
    if step_dim in fft_dims or feature_dim in fft_dims or step_dim == feature_dim:
        raise ValueError("step_dim, feature_dim and fft_dims must not overlap")

    a = torch.fft.rfftn(x.float(), dim=fft_dims)  # rfft on the last of fft_dims
    a = a.movedim(step_dim, 0)
    if feature_dim < step_dim:  # movedim shifted it right by one
        feature_dim += 1

    prev, nxt = a[:-1], a[1:]
    r0, r1 = prev.abs(), nxt.abs()
    dphi = torch.angle(nxt * prev.conj()).abs()

    # log(nxt / prev) = log(r1 / r0) + i * angle. log is undefined where a coefficient is 0.
    nonzero = (r0 > 0) & (r1 > 0)
    dlogamp = torch.where(nonzero, torch.log(r1) - torch.log(r0), torch.zeros_like(r0))
    # The step direction is undefined where the coefficient is 0 or did not move.
    moved = nonzero & (nxt != prev)
    angle = torch.where(moved, torch.rad2deg(torch.atan2(dphi, dlogamp)), torch.zeros_like(r0))
    step_angle = angle.flatten(1).sum(1) / moved.flatten(1).sum(1)
    step_angle = torch.deg2rad(step_angle)

    # Sum over features, then mean over everything except the step dim.
    def reduce(d):
        return d.sum(feature_dim).flatten(1).mean(1)

    # Force: second difference over steps, projected on the unit direction of the middle point.
    mid = a[1:-1]
    acc = a[2:] - 2 * mid + a[:-2]
    u = mid / (mid.abs() + eps)
    proj = acc * u.conj()  # rotate into the (radial, tangential) frame

    # Split of the radial force (polar route): a_r = r_ddot - r*theta_dot^2.
    r = a.abs()
    dth = torch.angle(nxt * prev.conj())  # signed, wrapped per-step phase increment
    thd = (dth[1:] + dth[:-1]) / 2  # central theta_dot
    r_ddot = r[2:] - 2 * r[1:-1] + r[:-2]
    centripetal = -r[1:-1] * thd**2  # always <= 0

    reduced = (
        reduce((r1 - r0)),
        reduce(dphi),
        reduce((nxt - prev).abs()),
        reduce(dlogamp),
        step_angle,
        reduce(acc.abs()),
        reduce(proj.real.abs()),
        reduce(proj.imag.abs()),
        reduce(proj.real),  # signed: > 0 points away from the origin, < 0 toward it
        reduce(r_ddot),
        reduce(centripetal),
    )
    # print('NORM:', x[0].norm().item(), '-> NORM:', x[-1].norm().item())
    # print('delta_amp:', reduced[0].mean().item())
    # print('delta_phase:', reduced[1].mean().item())
    # print('delta_norm:', reduced[2].mean().item())
    # print('delta_logamp:', reduced[3].mean().item())
    # print('step_angle:', reduced[4].mean().item())
    # print()
    return reduced


@torch.no_grad()
def delta_norm_full(x: torch.Tensor, fft_dims, step_dim: int = 0) -> torch.Tensor:
    """Unreduced delta_norm: |a[s+1] - a[s]| for every FFT coefficient, [S-1, ...] (step dim first)."""
    nd = x.ndim
    a = torch.fft.rfftn(x.float(), dim=sorted({d % nd for d in fft_dims})).movedim(step_dim % nd, 0)
    return (a[1:] - a[:-1]).abs()


@torch.no_grad()
def delta_phase_full(x: torch.Tensor, fft_dims, step_dim: int = 0) -> torch.Tensor:
    """Unreduced delta_phase: |angle(a[s+1] * conj(a[s]))| in [0, pi] for every FFT coefficient,
    [S-1, ...] (step dim first)."""
    nd = x.ndim
    a = torch.fft.rfftn(x.float(), dim=sorted({d % nd for d in fft_dims})).movedim(step_dim % nd, 0)
    return torch.angle(a[1:] * a[:-1].conj()).abs()


ENERGY_NAMES = ("chord", "energy", "excess")
N_RADIAL_BINS = 8


@torch.no_grad()
def energy_maps(x: torch.Tensor, fft_dims, feature_dim: int, step_dim: int = 0):
    """Per-coefficient kinetic energy of one trajectory, time in step-index units (dt = 1).
    Returns (maps, radius, a0): maps = {name: tensor over the kept dims}, summed over every dim except
    feature_dim and fft_dims (kept dims in ascending order of the stored tensor); radius has the same
    (broadcastable) layout, in cycles/sample; a0 = |a[0]| in the same layout.
        energy     = 1/2 sum_s |a[s+1] - a[s]|^2
        chord      = |a[T] - a[0]|^2 / (2 T)        (minimum energy for the same endpoints)
        excess     = energy - chord                  (>= 0: detour / non-uniform speed)
"""
    nd = x.ndim
    dims = sorted({d % nd for d in fft_dims})
    fd, sd = feature_dim % nd, step_dim % nd
    a = torch.fft.rfftn(x.float(), dim=dims)
    pos = lambda d: (d + 1 if d < sd else d) - 1  # position once the step dim is moved to 0 and then reduced
    a = a.movedim(sd, 0)
    prev, nxt = a[:-1], a[1:]
    T = a.shape[0] - 1
    r0, r1 = prev.abs(), nxt.abs()
    energy = 0.5 * (nxt - prev).abs().pow(2).sum(0)
    chord = 0.5 * (a[-1] - a[0]).abs().pow(2) / T
    maps = {"energy": energy, "chord": chord, "excess": (energy - chord).clamp(min=0)}
    kept = sorted({fd, *dims})
    other = tuple(p for p in range(nd - 1) if p not in {pos(d) for d in kept})
    maps = {k: (v.sum(other) if other else v) for k, v in maps.items()}
    a0 = a[0].abs()
    a0 = a0.sum(other) if other else a0

    # frequency radius (cycles/sample) of every kept coefficient; the feature dim has size 1
    r2 = 0.0
    for i, d in enumerate(kept):
        shape = [1] * len(kept)
        if d in dims:
            n = a.shape[pos(d) + 1]
            f = (torch.fft.rfftfreq(2 * (n - 1)) if d == dims[-1] else torch.fft.fftfreq(n)).to(x.device)
            shape[i] = n
            r2 = r2 + f.reshape(shape) ** 2
    return maps, torch.as_tensor(r2).sqrt(), a0


def radial_bins(radius: torch.Tensor, shape) -> torch.Tensor:
    """Bin index [0, N_RADIAL_BINS) per kept coefficient, -1 for DC. Edges are linear in radius."""
    r = radius.expand(shape)
    top = r.max().clamp(min=1e-9)
    idx = (r / top * N_RADIAL_BINS).long().clamp(max=N_RADIAL_BINS - 1)
    return torch.where(r > 0, idx, torch.full_like(idx, -1))


def print_energy_table(acc, n_pairs):
    """acc: accumulated sums over pairs. Median over coefficients (per radial bin) of
    log(sum_pairs E_ref / sum_pairs E_base), per quantity; last column: share of coefficients with ratio > 1."""
    bins = acc["bins"].cpu().numpy().ravel()
    print(f"\nenergy per coefficient, ref_phase vs base ({n_pairs} pairs, step-index time): "
          "median over coefficients of log(E_ref / E_base) per radial band (DC excluded)")
    print(f"{'band (r/rmax)':>14s} " + " ".join(f"{n:>11s}" for n in ENERGY_NAMES) + f" {'chord ref>base':>11s}")
    for b in range(N_RADIAL_BINS):
        m = bins == b
        if not m.any():
            continue
        row = f"{b / N_RADIAL_BINS:5.2f}-{(b + 1) / N_RADIAL_BINS:4.2f}   "
        for n in ENERGY_NAMES:
            eb, er = acc["base"][n].cpu().numpy().ravel()[m], acc["ref"][n].cpu().numpy().ravel()[m]
            ok = (eb > 0) & (er > 0)
            row += f" {np.median(np.log(er[ok] / eb[ok])) if ok.any() else float('nan'):11.3f}"
        eb, er = acc["base"]["chord"].cpu().numpy().ravel()[m], acc["ref"]["chord"].cpu().numpy().ravel()[m]
        ok = (eb > 0) & (er > 0)
        row += f" {(er[ok] > eb[ok]).mean() if ok.any() else float('nan'):11.0%}"
        print(row)
    print("\nis the energy of coefficient k preserved? (all coefficients, DC excluded)\n"
          "  bias = median log(E_ref/E_base); spread = 1.4826*MAD of it; corr = Pearson of log E_base vs log E_ref;\n"
          "  within10% = share with |E_ref/E_base - 1| < 0.1")
    print(f"{'':12s} {'bias':>8s} {'spread':>8s} {'corr':>8s} {'within10%':>10s}")
    for n in ENERGY_NAMES:
        eb, er = acc["base"][n].cpu().numpy().ravel()[bins >= 0], acc["ref"][n].cpu().numpy().ravel()[bins >= 0]
        ok = (eb > 0) & (er > 0)
        lr = np.log(er[ok] / eb[ok])
        med = np.median(lr)
        print(f"{n:12s} {med:8.3f} {1.4826 * np.median(np.abs(lr - med)):8.3f} "
              f"{np.corrcoef(np.log(eb[ok]), np.log(er[ok]))[0, 1]:8.3f} {(np.abs(np.exp(lr) - 1) < 0.1).mean():10.0%}")
    tot = {n: (acc["ref"][n].sum() / acc["base"][n].sum()).item() for n in ENERGY_NAMES}
    print("total energy ratio ref/base: " + "  ".join(f"{n}={tot[n]:.3f}" for n in ENERGY_NAMES))
    print(f"initial |a_0| relative difference ref vs base (0 = same amplitudes): {acc['a0_reldiff']:.4f}")


GAP_EDGES_DEG = np.array([0, 15, 45, 90, 135, 165, 180.0001])
GAP_STATS = ("count", "travelled", "dip", "net_logamp")


@torch.no_grad()
def gap_breakdown(x: torch.Tensor, fft_dims, step_dim: int = 0):
    """Per phase-gap bin sums over all coefficients of one trajectory: [n_bins, 4] with
    columns count, sum travelled (deg), sum dip, sum net_logamp (see the module docstring)."""
    nd = x.ndim
    dims = sorted({d % nd for d in fft_dims})
    a = torch.fft.rfftn(x.float(), dim=dims).movedim(step_dim % nd, 0).flatten(1)  # [S, coeffs]
    r = a.abs()
    keep = (r[0] > 0) & (r[-1] > 0)
    a, r = a[:, keep], r[:, keep]
    gap = torch.rad2deg(torch.angle(a[-1] * a[0].conj()).abs())
    travelled = torch.rad2deg(torch.angle(a[1:] * a[:-1].conj()).abs().sum(0))
    dip = (r.min(0).values / torch.minimum(r[0], r[-1])).clamp(max=1)
    net = torch.log(r[-1]) - torch.log(r[0])
    edges = torch.tensor(GAP_EDGES_DEG, device=a.device, dtype=gap.dtype)
    idx = (torch.bucketize(gap, edges, right=True) - 1).clamp(0, len(edges) - 2)
    out = torch.zeros(len(edges) - 1, 4, dtype=torch.float64, device=a.device)
    for j, v in enumerate((torch.ones_like(gap), travelled, dip, net)):
        out[:, j].index_add_(0, idx, v.double())
    return out.cpu().numpy()


def print_gap_table(gaps):
    """gaps: {run: [n_bins, 4] sums}. One row per bin, base and ref_phase side by side."""
    runs = list(gaps)
    hdr = "".join(f" | {'share':>6s} {'travel':>7s} {'dip':>5s} {'net_logr':>8s}" for _ in runs)
    print(f"\n{'gap (deg)':>10s}{hdr}")
    print(f"{'':10s}" + "".join(f" | {run:^29s}" for run in runs))
    for i, (lo, hi) in enumerate(zip(GAP_EDGES_DEG[:-1], GAP_EDGES_DEG[1:])):
        row = f"{lo:4.0f}-{min(hi, 180):3.0f}  "
        for run in runs:
            g = gaps[run]
            n, total = g[i, 0], g[:, 0].sum()
            if n == 0:
                row += f" | {'0.0%':>6s} {'-':>7s} {'-':>5s} {'-':>8s}"
            else:
                row += (f" | {n / total:6.1%} {g[i, 1] / n:6.0f}\u00b0 {g[i, 2] / n:5.2f} "
                        f"{g[i, 3] / n:8.2f}")
        print(row)
    for run in runs:
        g = gaps[run]
        print(f"{run}: all coefficients: travelled {g[:, 1].sum() / g[:, 0].sum():.0f}\u00b0, "
              f"dip {g[:, 2].sum() / g[:, 0].sum():.2f}, net_logamp {g[:, 3].sum() / g[:, 0].sum():.2f}")


NAMES = ("delta_amp", "delta_phase", "delta_norm", "delta_logamp", "step_angle",
         "force", "force_radial", "force_tangential", "force_radial_signed",
         "radial_r_ddot", "radial_centripetal")


def list_latents(d: Path):
    if not d.is_dir():
        raise SystemExit(f"missing folder {d}")
    paths = sorted(p for p in d.iterdir() if p.suffix in EXTS)
    if not paths:
        raise SystemExit(f"no latent files in {d}")
    return paths


def file_curves(x: torch.Tensor, args):
    vals = amp_phase_change(x, args.fft_dims, args.feature_dim, args.step_dim)
    return {n: v.cpu().numpy() for n, v in zip(NAMES, vals)}


def print_table(curves, header="mean"):
    print(f"{'':16s} {header:>12s} {'std':>12s}")
    for n, c in curves.items():
        per_file = c.mean(1)
        print(f"{n:16s} {per_file.mean():12.4f} {per_file.std():12.4f}")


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
    curves = {n: np.stack(v) for n, v in curves.items()}  # [files, S-1], force*: [files, S-2]

    stage = f"TRELLIS {args.stage}, " if trellis else ""
    print(f"{len(paths)} files, {stage}shape {tuple(x.shape)}, fft_dims={args.fft_dims}, "
          f"feature_dim={args.feature_dim}, step_dim={args.step_dim}\n")
    print("(per-file mean over steps; std across files)")
    print_table(curves)

    suffix = f"_{args.stage}" if trellis else ""
    out = args.out or args.latent_dir.parent / f"amp_phase_change{suffix}.npz"
    np.savez(out, files=np.array([p.name for p in paths]), fft_dims=np.array(args.fft_dims), **curves)
    print(f"\nper-step curves saved to {out}")


def run_model(args):
    base_dir = args.root / args.model / "latents"
    base_paths = list_latents(base_dir)
    trellis = is_trellis_file(base_paths[0])
    ref_name = f"{args.model}_ref_phase_{args.stage}" if trellis else f"{args.model}_ref_phase"
    ref_dir = args.root / ref_name / "latents"
    ref_paths = {p.name: p for p in list_latents(ref_dir)}
    if args.fft_dims is None:
        args.fft_dims = (3, 4, 5) if trellis else (-2, -1)

    # Pair by file name so both runs have the same samples, in the same order.
    base_by_name = {p.name: p for p in base_paths}
    names = sorted(base_by_name.keys() & ref_paths.keys())
    if not names:
        raise SystemExit(f"no file names in common between {base_dir} and {ref_dir}")
    only_base, only_ref = len(base_by_name) - len(names), len(ref_paths) - len(names)
    if only_base or only_ref:
        print(f"pairing by name: {len(names)} pairs; skipped {only_base} files only in {args.model}, "
              f"{only_ref} only in {ref_name}")
    if args.max_files is not None:
        names = names[:args.max_files]

    curves = {run: {n: [] for n in NAMES} for run in ("base", "ref_phase")}
    pair_dnorm = []  # per pair: mean over coefficients of delta_norm(ref) - delta_norm(base), [S-1]
    pair_dphase = {"base": [], "ref_phase": []}  # per pair and run: delta_phase mean over coefficients, [S-1]
    gaps = {"base": 0, "ref_phase": 0}
    energy_acc = None
    for name in names:
        xb = load_latent(base_by_name[name], args.stage).to(args.device)
        xr = load_latent(ref_paths[name], args.stage).to(args.device)
        if xb.shape != xr.shape:
            raise SystemExit(f"{name}: shape {tuple(xb.shape)} in {args.model} vs {tuple(xr.shape)} in {ref_name}")
        cb, cr = file_curves(xb, args), file_curves(xr, args)
        # Pair subtraction per coefficient first, then the mean over every non-step dim: [S-1]
        res = delta_norm_full(xr, args.fft_dims, args.step_dim) - delta_norm_full(xb, args.fft_dims, args.step_dim)
        pair_dnorm.append(res.flatten(1).mean(1).cpu().numpy())
        for run, x in (("base", xb), ("ref_phase", xr)):
            # feature dim in delta_phase_full's step-first layout (movedim shifts it right when it was before the step dim)
            fdim, sdim = args.feature_dim % x.ndim, args.step_dim % x.ndim
            fdim += fdim < sdim
            pair_dphase[run].append(delta_phase_full(x, args.fft_dims, args.step_dim).sum(fdim).flatten(1).std(1).cpu().numpy())
        if args.energy_map:
            mb, radius, a0b = energy_maps(xb, args.fft_dims, args.feature_dim, args.step_dim)
            mr, _, a0r = energy_maps(xr, args.fft_dims, args.feature_dim, args.step_dim)
            if energy_acc is None:
                energy_acc = {"base": {n: 0 for n in ENERGY_NAMES}, "ref": {n: 0 for n in ENERGY_NAMES},
                              "bins": radial_bins(radius, mb["energy"].shape), "a0_reldiff": 0.0}
            for n in ENERGY_NAMES:
                energy_acc["base"][n] = energy_acc["base"][n] + mb[n].double()
                energy_acc["ref"][n] = energy_acc["ref"][n] + mr[n].double()
            energy_acc["a0_reldiff"] += ((a0r - a0b).abs().sum() / a0b.sum()).item() / len(names)
        if args.gap_breakdown:
            gaps["base"] = gaps["base"] + gap_breakdown(xb, args.fft_dims, args.step_dim)
            gaps["ref_phase"] = gaps["ref_phase"] + gap_breakdown(xr, args.fft_dims, args.step_dim)
        del xb, xr
        for n in NAMES:
            curves["base"][n].append(cb[n])
            curves["ref_phase"][n].append(cr[n])
        if args.per_pair:
            row = "  ".join(f"{n}={cb[n].mean():.4g}->{cr[n].mean():.4g}" for n in NAMES)
            print(f"{name}: {row}")
    curves = {run: {n: np.stack(v) for n, v in c.items()} for run, c in curves.items()}
    diff = {n: curves["ref_phase"][n] - curves["base"][n] for n in NAMES}

    stage = f"TRELLIS {args.stage}, " if trellis else ""
    shape = load_latent(base_by_name[names[0]], args.stage).shape
    print(f"\n{args.model} vs {ref_name}: {len(names)} pairs, {stage}shape {tuple(shape)}, "
          f"fft_dims={args.fft_dims}, feature_dim={args.feature_dim}, step_dim={args.step_dim}")
    print("\n(per-pair mean over steps; ref - base is the paired difference, std across pairs)")
    print(f"{'':16s} {'base':>12s} {'ref_phase':>12s} {'ref - base':>12s} {'std':>10s} {'ref>base':>9s}")
    for n in NAMES:
        b_n, r_n = curves["base"][n].mean(1), curves["ref_phase"][n].mean(1)
        d_n = diff[n].mean(1)
        print(f"{n:16s} {b_n.mean():12.4f} {r_n.mean():12.4f} {d_n.mean():12.4f} {d_n.std():10.4f} {(d_n > 0).mean():9.0%}")
    pair_dnorm = np.stack(pair_dnorm)  # [pairs, S-1]
    p = pair_dnorm.mean(1)
    print(f"\n{'pair_dnorm':16s} {p.mean():12.4f} {p.std():10.4f} {(p > 0).mean():9.0%}"
          "   (delta_norm ref - base per coefficient, then mean over all non-step dims and steps)")
    pair_dphase = {run: np.stack(v) for run, v in pair_dphase.items()}  # [pairs, S-1] each
    b, r = pair_dphase["base"], pair_dphase["ref_phase"]
    print(f"\n{'':16s} {'base':>12s} {'ref_phase':>12s} {'ref - base':>12s} {'std':>10s} {'ref>base':>9s}")
    print(f"{'pair_dphase':16s} {b.mean():12.4f} {r.mean():12.4f} {(r - b).mean():12.4f} {(r - b).std():10.4f} "
          f"{(r > b).mean():9.0%}   (delta_phase per coefficient, mean over all non-step dims and steps)")
    if args.gap_breakdown:
        print_gap_table(gaps)
    if args.energy_map:
        print_energy_table(energy_acc, len(names))

    suffix = f"_{args.stage}" if trellis else ""
    out = args.out or args.root / f"amp_phase_change_{args.model}_vs_ref_phase{suffix}.npz"
    np.savez(out, files=np.array(names), fft_dims=np.array(args.fft_dims),
             **{f"base_{n}": v for n, v in curves["base"].items()},
             **{f"ref_phase_{n}": v for n, v in curves["ref_phase"].items()},
             pair_dnorm=pair_dnorm,
             base_pair_dphase=pair_dphase["base"], ref_phase_pair_dphase=pair_dphase["ref_phase"],
             **({"gap_edges_deg": GAP_EDGES_DEG, "gap_stats": np.array(GAP_STATS),
                 "base_gap_sums": gaps["base"], "ref_phase_gap_sums": gaps["ref_phase"]}
                if args.gap_breakdown else {}),
             **({**{f"energy_{run}_{n}": energy_acc[run][n].cpu().numpy() for run in ("base", "ref") for n in ENERGY_NAMES},
                 "energy_bins": energy_acc["bins"].cpu().numpy(), "energy_n_pairs": len(names)}
                if args.energy_map else {}))
    print(f"\nper-step curves (base_<metric>, ref_phase_<metric>, [pairs, steps]) saved to {out}")


def main():
    parser = argparse.ArgumentParser()
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--latent_dir", type=Path, default=None,
                     help="analyze one folder of latents (default: outputs/qwen_image/latents)")
    src.add_argument("--model", default='flux',
                     help="compare <root>/<model>/latents with <root>/<model>_ref_phase[_<stage>]/latents, "
                          "pair by pair")
    parser.add_argument("--root", type=Path, default=Path("outputs"), help="--model only: outputs folder")
    parser.add_argument("--max_files", type=int, default=None, help="--model only: use only the first N pairs")
    parser.add_argument("--gap_breakdown", action="store_true",
                        help="--model only: group coefficients by start-to-end phase gap (see docstring)")
    parser.add_argument("--energy_map", action="store_true",
                        help="--model only: per-coefficient kinetic energy (chord, total, "
                             "excess), ref_phase vs base, summed over pairs and saved to the npz")
    parser.add_argument("--per_pair",action="store_true", help="--model only: print each pair's step means")
    parser.add_argument("--fft_dims", type=int, nargs="+", default=None,
                        help="dims of the stored tensor to FFT over (e.g. 3 4 for H W of [S,B,C,H,W]); "
                             "default -2 -1, or 3 4 5 for TRELLIS files")
    parser.add_argument("--stage", choices=["s1", "s2"], default="s1",
                        help="TRELLIS files only: which stage's latents to analyze")
    parser.add_argument("--feature_dim", type=int, default=2, help="dim summed over (channels)")
    parser.add_argument("--step_dim", type=int, default=0, help="dim of consecutive denoising steps")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None,
                        help="npz with per-file curves (default: <latent_dir>/../amp_phase_change.npz, "
                             "or <root>/amp_phase_change_<model>_vs_ref_phase.npz with --model)")
    args = parser.parse_args()

    if args.model is not None:
        run_model(args)
    else:
        args.latent_dir = args.latent_dir or Path("outputs/qwen_image/latents")
        run_single(args)


if __name__ == "__main__":
    main()
