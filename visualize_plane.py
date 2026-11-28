"""Animate one FFT coefficient of a model's latents in the complex plane, base vs ref_phase.

Given a model name (a folder under outputs/, e.g. flux), the two runs are
    outputs/<model>/latents  and  outputs/<model>_ref_phase/latents
(for TRELLIS: outputs/<model>_ref_phase_<stage>/latents).

Every latent file holds one denoising trajectory, e.g. [S, B, C, H, W]. For each file:
    a = rfftn(x, dim=fft_dims)
and the coefficient at frequency bin k is taken: index k on every FFT dim, e.g.
(k, k) for [H, W]. Both runs use the same bin. --bin all saves one gif per bin
(k = 0 .. the largest index that exists on every FFT dim) in a folder, and
--bin mean draws the plain complex mean of those bins' trajectories, and --bin sum
their sum. Both leave out bin 0 (DC) by default: it is the real-valued sum of the whole
latent, much larger than the other bins, and would pin the result to the real axis.
--include_dc keeps it.
It is averaged over the feature (channel) dim (or, with --feature_id X, only channel X is used) and over every other non-FFT dim, then
over samples, with a plain complex mean (or, with --sample_id X, only sample X is used). Each run then gives one point per step,
and the GIF draws both trajectories step by step in the same plane.

Each run also gets one thick arrow at the origin for force_radial, computed exactly
as in latent_amp_phase_change.py but at the chosen bin(s): for each sample,
    |Re((a[s+1] - 2 a[s] + a[s-1]) * conj(u_s))|,  u_s = a[s] / (|a[s]| + 1e-6)
on every channel's coefficient, summed over channels (--feature_dim), averaged over
the other non-FFT dims and over steps (and over the bins for --bin mean; summed for
--bin sum). The arrow length is its mean over samples (std over samples is printed).
The absolute value has no direction, so the arrow's direction comes from the same
quantity without it, signed toward the origin: pointing into the origin when that
net radial force is inward, out of it when outward. It lies along the trajectory's mean
radial direction over all timesteps: the mean of the unit vectors m[s] / |m[s]| for
s = 1..S-2 (the steps the force uses).

With --step s, the force on each trajectory is also drawn at step s, split into
its radial and tangential parts as in latent_amp_phase_change.py:
    force      = m[s+1] - 2 m[s] + m[s-1]
    radial     = Re(force * conj(u)),  u = m[s] / |m[s]|
    tangential = Im(force * conj(u))

Usage:
    python visualize_plane.py --model flux --bin 1
    python visualize_plane.py --model flux --bin 4 --step 10
    python visualize_plane.py --model trellis --stage s2 --bin 2
    python visualize_plane.py --model flux --bin all --step 10   # one gif per bin, in a folder
    python visualize_plane.py --model flux --bin mean            # mean trajectory over all bins
    python visualize_plane.py --model flux --bin mean --step 10  # still of the state at step 10
    python visualize_plane.py --model flux --bin mean --step all # one still per step, in a folder
    python visualize_plane.py --model flux --bin sum --step all  # same, summing the bins instead
    python visualize_plane.py --model flux --bin mean --gif      # those states as one gif
    python visualize_plane.py --model flux --bin 5 --gif         # same for one bin (also --step all)
    python visualize_plane.py --model flux --bin mean --gif --sample_id 7   # one sample only
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba

from latent_amp_phase_change import EXTS, is_trellis_file, load_latent

SURFACE = "#ffffff"
INK = "#222222"
MUTED = "#555555"
FRAME = "#d0d0d0"
_MAGMA = plt.get_cmap("magma")
COLORS = {"base": _MAGMA(0.15), "ref_phase": _MAGMA(0.65)}


def run_dirs(root: Path, model: str, stage: str, trellis: bool):
    ref = f"{model}_ref_phase_{stage}" if trellis else f"{model}_ref_phase"
    return {"base": root / model / "latents", "ref_phase": root / ref / "latents"}


def list_files(d: Path, max_files):
    if not d.is_dir():
        raise SystemExit(f"missing folder {d}")
    paths = sorted(p for p in d.iterdir() if p.suffix in EXTS)[:max_files]
    if not paths:
        raise SystemExit(f"no latent files in {d}")
    return paths


@torch.no_grad()
def mean_bin_trajectories(paths, fft_dims, step_dim, feature_dim, stage, freq_bins, device, eps=1e-6,
                          feature_id=None):
    """FFT coefficients at several bins, for every sample (one per file).

    Returns
      traj:     plain complex mean over channels (and other non-FFT dims) and samples, [S, n_bins]
      force:    force_radial as in latent_amp_phase_change.py, per sample and step:
                |Re(acc * conj(u))| with u = mid / (|mid| + eps), summed over the feature dim
                and averaged over the other non-FFT dims, [n_samples, S-2, n_bins]
      inward:   the same without the absolute value and signed toward the origin,
                -Re(acc * conj(u)), for the direction (inward > 0), [n_samples, S-2, n_bins]
      feats:    the same mean, but one trajectory per feature (channel), [S, n_features, n_bins]
      shape:    the latent shape"""
    trajs, feats, forces, inwards, shape = [], [], [], [], None
    idx = torch.tensor(freq_bins, device=device).T  # [n_fft_dims, n_bins]
    for p in paths:
        x = load_latent(p, stage).to(device).float()
        nd = x.ndim
        dims = sorted({d % nd for d in fft_dims})
        sd, fd = step_dim % nd, feature_dim % nd
        if sd in dims or fd in dims or sd == fd:
            raise ValueError("step_dim, feature_dim and fft_dims must not overlap")
        if feature_id is not None:  # keep one channel only (the feature dim then has size 1)
            if not -x.shape[fd] <= feature_id < x.shape[fd]:
                raise ValueError(f"--feature_id {feature_id} out of range for {x.shape[fd]} features")
            x = x.narrow(fd, feature_id % x.shape[fd], 1)
        if shape is not None and x.shape[sd] != shape[sd]:
            raise ValueError(f"{p.name}: {x.shape[sd]} steps, expected {shape[sd]}")
        shape = tuple(x.shape)

        a = torch.fft.rfftn(x, dim=dims, norm="ortho")
        rest = [d for d in range(nd) if d != sd and d not in dims]
        a = a.permute(sd, *rest, *dims)
        coef = a[(slice(None),) * (1 + len(rest)) + tuple(idx)]  # [S, *rest, n_bins]
        rest_axes = tuple(range(1, 1 + len(rest)))
        trajs.append(coef.abs().mean(rest_axes).cpu().numpy())
        f_ax = 1 + rest.index(fd)
        non_feat = tuple(ax for ax in rest_axes if ax != f_ax)
        feats.append((coef.mean(non_feat) if non_feat else coef).cpu().numpy())  # [S, F, n_bins]

        mid = coef[1:-1]
        acc = coef[2:] - 2 * mid + coef[:-2]
        u = mid / (mid.abs() + eps)
        radial = (acc * u.conj()).real  # [S-2, *rest, n_bins]
        other = tuple(ax for ax in rest_axes if ax != f_ax)

        def reduce(d):  # sum over the feature dim, mean over the other non-FFT dims
            d = d.sum(f_ax, keepdim=True)
            return (d.mean(other, keepdim=True) if other else d).reshape(d.shape[0], -1)

        forces.append(reduce(radial.abs()).cpu().numpy())
        inwards.append(reduce(-radial).cpu().numpy())
    return np.stack(trajs).mean(0), np.stack(feats).mean(0), np.stack(forces), np.stack(inwards), shape


def bin_range(sizes):
    """Largest k for which (k, ..., k) exists in the rfftn output of these FFT dim sizes.
    The last FFT dim holds 0..n//2, the others hold -(n//2)..(n-1)//2."""
    return min([(n - 1) // 2 for n in sizes[:-1]] + [sizes[-1] // 2])


def decompose(m_prev, m_mid, m_next):
    """Force at the middle point and its radial / tangential parts (complex numbers)."""
    acc = m_next - 2 * m_mid + m_prev
    u = m_mid / (abs(m_mid) + 1e-12)
    proj = acc * np.conj(u)
    return acc, proj.real * u, proj.imag * (1j * u), proj.real, proj.imag


def mean_direction(traj):
    """Mean radial direction of a trajectory over the steps the force uses (s = 1..S-2):
    the mean of the unit vectors m[s] / |m[s]|, normalised to length 1."""
    mid = traj[1:-1]
    d = np.mean(mid / (np.abs(mid) + 1e-12))
    return d / (abs(d) + 1e-12)


def to_xy(z):
    return np.array([z.real, z.imag])


def feature_segments(f, t):
    """Line segments of every feature's path up to step t. f: [S, F] complex -> [F * t, 2, 2]."""
    z = f[: t + 1]
    pts = np.stack([z.real, z.imag], -1).transpose(1, 0, 2)  # [F, t+1, 2]
    return np.stack([pts[:, :-1], pts[:, 1:]], 2).reshape(-1, 2, 2)


def faded(z, color):
    """Segments of the path so far, fading from faint (start) to solid (latest step)."""
    seg = np.stack([np.stack([z[:-1].real, z[:-1].imag], 1), np.stack([z[1:].real, z[1:].imag], 1)], 1)
    rgba = np.tile(to_rgba(color), (len(seg), 1))
    rgba[:, 3] = np.linspace(0.15, 1.0, len(seg)) if len(seg) > 1 else 1.0
    return seg, rgba


def new_plane(lim):
    """Square complex-plane panel centred on the origin, in the shared style."""
    fig, ax = plt.subplots(figsize=(8, 8), facecolor=SURFACE)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_facecolor(SURFACE)
    ax.axhline(0, color=FRAME, lw=1, zorder=0)
    ax.axvline(0, color=FRAME, lw=1, zorder=0)
    for sp in ax.spines.values():
        sp.set_color(FRAME)
    ax.tick_params(colors=INK, labelsize=10, length=4, color=MUTED)
    ax.set_xlabel("Re", color=INK, fontsize=12)
    ax.set_ylabel("Im", color=INK, fontsize=12)
    return fig, ax


def radial_summary(force, inward):
    """force, inward: [n_samples, S-2] for one bin. force_radial per sample = mean over
    steps; returns its mean and std over samples, the sample count, and the net direction
    from the signed version (inward > 0)."""
    f, i = force.mean(1), inward.mean(1)
    return {"mean": float(f.mean()), "std": float(f.std()), "n": len(f), "inward": float(i.mean())}


def total_phase_change(traj):
    """Overall phase change of a plotted trajectory (complex, [S]): the sum over steps of the signed
    wrapped phase steps angle(m[s+1] * conj(m[s])), i.e. its net rotation start to end, in radians."""
    return float(np.angle(traj[1:] * np.conj(traj[:-1])).sum())


def radial_text(r, short=False):
    d = "inward" if r["inward"] > 0 else "outward"
    std = f" ± {r['std']:.3g}" if r["n"] > 1 else ""
    if short:
        return f"force_radial = {r['mean']:.3g}{std}  (net {d})"
    text = f"force_radial = {r['mean']:.4g}{std} over {r['n']} sample(s), net {d} (signed {r['inward']:+.4g})"
    if "phase" in r:
        text += f", overall phase change = {r['phase']:+.4g} rad ({np.degrees(r['phase']):+.4g} deg)"
    return text


ARROW_MIN, ARROW_MAX = 0.15, 0.9  # arrow length limits, as fractions of the panel half-width


def origin_arrow(vec, inward, k, lim):
    """Tail and tip of a radial-force arrow drawn at the origin, on the side of the
    current point (vec points from the origin toward it): an inward force points into
    the origin, an outward one points out of it. Length k*|vec|, kept within
    [ARROW_MIN, ARROW_MAX] * lim so short arrows stay visible and long ones stay inside."""
    length = np.clip(k * abs(vec), ARROW_MIN * lim, ARROW_MAX * lim)
    v = length * to_xy(vec / abs(vec))
    return (v, np.zeros(2)) if inward > 0 else (np.zeros(2), v)


def plot_state(trajs, radial, label, s, out=None, exts=(".png", ".pdf"), verbose=True, lim=None, k=None,
               feats=None):
    """Still image of the state at step s: each trajectory up to s (the rest faint) and a
    fixed arrow per run for force_radial (radial_summary), drawn at the origin along the
    trajectory's mean radial direction (mean_direction): into the origin when the net (signed) radial
    force is inward, out of it when it is outward. Saved as .png and .pdf.
    lim / k fix the panel half-width and arrow scale (default: fit this step).
    With feats (dict name -> [S, F] complex), every feature's own path is also drawn, thin and faint.
    With out=None, returns the rendered frame as an RGB array instead of saving."""
    for name, traj in trajs.items():
        if not 1 <= s <= len(traj) - 2:
            raise SystemExit(f"--step must be in [1, {len(traj) - 2}] for {name} ({len(traj)} steps)")
        if verbose:
            print(f"{name:10s} {radial_text(radial[name])}")

    # arrow at the origin, along the mean radial direction over all timesteps
    vec = {n: radial[n]["mean"] * mean_direction(trajs[n]) for n in trajs}
    if lim is None or k is None:
        pts = np.concatenate([t[: s + 1].reshape(-1) for t in list(trajs.values()) + list((feats or {}).values())])  # zoom to the path so far
        fit = max(np.abs(pts.real).max(), np.abs(pts.imag).max(), 1e-12)
        lim = lim if lim is not None else 1.15 * fit
        # longest arrow reaches 60% of the way to the panel edge
        k = k if k is not None else 0.6 * lim / max([r["mean"] for r in radial.values()] + [1e-12])

    fig, ax = new_plane(lim)
    for name, traj in trajs.items():
        c = COLORS[name]
        if feats is not None:
            ax.add_collection(LineCollection(feature_segments(feats[name], s), colors=[to_rgba(c, 0.25)],
                                             linewidths=1, zorder=1))
        ax.plot(traj[s:].real, traj[s:].imag, color=c, lw=1, alpha=0.15, zorder=1)  # rest of the path, faint
        seg, rgba = faded(traj[: s + 1], c)
        ax.add_collection(LineCollection(seg, colors=rgba, linewidths=2, zorder=2, capstyle="round"))
        if feats is None:  # no head dot in the all-trajectories view
            ax.plot(traj[s].real, traj[s].imag, "o", color=c, ms=8, mec=SURFACE, mew=1.2, zorder=5)
        if abs(vec[name]) > 0 and feats is None:  # no arrows in the all-trajectories view
            tail, tip = origin_arrow(vec[name], radial[name]["inward"], k, lim)
            ax.annotate("", xy=tip, xytext=tail, zorder=6,
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=3.5,
                                        shrinkA=0, shrinkB=0, mutation_scale=20))
    ax.text(0.02, 0.98, f"step {s} / {max(len(t) for t in trajs.values()) - 1}",
            transform=ax.transAxes, color=MUTED, fontsize=10, va="top")

    handles = [plt.Line2D([], [], color=COLORS[n], lw=2, label=f"{n}:  {radial_text(radial[n], short=True)}")
               for n in trajs]
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False, fontsize=11,
               labelcolor=INK, bbox_to_anchor=(0.5, 0.01),
               title=(f"{label}   ·   all trajectories" if feats is not None else
                      f"{label}   ·   arrows: force_radial, mean over steps and samples\n"
                      f"arrows ×{k:.3g}, length kept within {ARROW_MIN:.0%}–{ARROW_MAX:.0%} of the panel"),
               title_fontsize=10)
    fig.subplots_adjust(left=0.13, right=0.91, top=0.93, bottom=0.24)

    if out is None:
        fig.set_dpi(100)
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return frame
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        fig.savefig(out.with_suffix(ext), dpi=150, facecolor=SURFACE)
    plt.close(fig)
    if verbose:
        print(f"saved {out.with_suffix(exts[0])}" + (f" and {', '.join(exts[1:])}" if len(exts) > 1 else ""))


def fixed_view(trajs, radial, feats=None):
    """One panel half-width and arrow scale that fit every step: the whole paths, and the
    longest force_radial arrow reaching 60% of the way to the edge."""
    pts = np.concatenate([t.reshape(-1) for t in list(trajs.values()) + list((feats or {}).values())])
    lim = 1.15 * max(np.abs(pts.real).max(), np.abs(pts.imag).max(), 1e-12)
    return lim, 0.6 * lim / max([r["mean"] for r in radial.values()] + [1e-12])


def states_gif(trajs, radial, label, steps, out, fps, feats=None):
    """GIF of plot_state over the given steps, with one zoom and arrow scale for all frames."""
    from PIL import Image

    lim, k = fixed_view(trajs, radial, feats)
    frames = [Image.fromarray(plot_state(trajs, radial, label, st, None, verbose=False, lim=lim, k=k, feats=feats))
              for st in steps]
    hold = int(fps * 2)  # pause on the last frame before looping
    frames += [frames[-1]] * hold
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    print(f"saved {out} ({len(steps)} steps, arrows ×{k:.3g})")


def plot_bin(trajs, radial, label, step, fps, out, stills=True, verbose=True, feats=None):
    """GIF of the trajectories (dict name -> [S] complex) in the complex plane.
    With stills, the last frame is also saved as .png and .pdf. With feats (dict name -> [S, F]
    complex), every feature's own path is drawn too, thin and faint, under the bold mean path."""
    s = step
    forces = {}
    if s is not None and feats is None:  # no force arrows in the all-trajectories view
        for name, traj in trajs.items():
            if not 1 <= s <= len(traj) - 2:
                raise SystemExit(f"--step must be in [1, {len(traj) - 2}] for {name} ({len(traj)} steps)")
            forces[name] = decompose(traj[s - 1], traj[s], traj[s + 1])
            acc, _, _, rad, tan = forces[name]
            if verbose:
                print(f"{name:10s} step {s}: force={abs(acc):.4g} radial={rad:+.4g} tangential={tan:+.4g}")

    # force_radial, drawn from the origin along each trajectory's mean radial direction:
    # into the origin when the net radial force is inward, out of it when outward
    inward = {name: radial[name]["inward"] for name in trajs}
    inward_vec = {}
    for name, traj in trajs.items():
        sign = -1 if inward[name] > 0 else 1
        inward_vec[name] = sign * radial[name]["mean"] * mean_direction(traj)
        if verbose:
            print(f"{name:10s} {radial_text(radial[name])}")

    # square panel centred on the origin; one arrow scale per arrow type, shared by both runs
    pts = np.concatenate([t.reshape(-1) for t in list(trajs.values()) + list((feats or {}).values())])
    lim = max(np.abs(pts.real).max(), np.abs(pts.imag).max(), 1e-12)
    k = 0.25 * lim / max([abs(f[0]) for f in forces.values()] + [1e-12])
    k_in = 0.3 * lim / max([r["mean"] for r in radial.values()] + [1e-12])
    tips = [trajs[n][s] + k * np.array(f[1:3]) for n, f in forces.items()]
    tips += [np.array([k_in * v, -k_in * v]) for v in inward_vec.values()]
    for t in tips:
        lim = max(lim, np.abs(t.real).max(), np.abs(t.imag).max())
    lim *= 1.15

    fig, ax = new_plane(lim)

    artists = {}
    for name in trajs:
        lc = LineCollection([], linewidths=2, zorder=2, capstyle="round")
        ax.add_collection(lc)
        head = ax.plot([], [], "o", color=COLORS[name], ms=8, mec=SURFACE, mew=1.2, zorder=5,
                       visible=feats is None)[0]  # no head dot in the all-trajectories view
        flc = None
        if feats is not None:
            flc = LineCollection([], colors=[to_rgba(COLORS[name], 0.25)], linewidths=0.6, zorder=1)
            ax.add_collection(flc)
        artists[name] = (lc, head, flc)
    step_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, color=MUTED, fontsize=10, va="top")

    handles = [plt.Line2D([], [], color=COLORS[n], lw=2, label=f"{n}:  {radial_text(radial[n], short=True)}")
               for n in trajs]
    title = (label + "   ·   all trajectories" if feats is not None
             else label + f"   ·   thick arrow: force_radial, ×{k_in:.3g}")
    if forces:
        handles += [plt.Line2D([], [], color=MUTED, lw=2, ls="-", label="radial"),
                    plt.Line2D([], [], color=MUTED, lw=2, ls="--", label="tangential")]
        title += f"\nthin arrows: force at step {s}, ×{k:.3g}"
    fig.legend(handles=handles, loc="lower center", ncol=2 if forces else 1, frameon=False,
               fontsize=11, labelcolor=INK, bbox_to_anchor=(0.5, 0.01),
               title=title, title_fontsize=10)
    fig.subplots_adjust(left=0.13, right=0.91, top=0.93, bottom=0.2)

    n_steps = max(len(t) for t in trajs.values())
    hold = int(fps * 2)  # pause on the last frame before looping
    arrows = []

    def draw(frame):
        t = min(frame, n_steps - 1)
        for a in arrows:
            a.remove()
        arrows.clear()
        for name, traj in trajs.items():
            z = traj[: min(t, len(traj) - 1) + 1]
            lc, head, flc = artists[name]
            if flc is not None:
                flc.set_segments(feature_segments(feats[name], min(t, len(traj) - 1)))
            seg, rgba = faded(z, COLORS[name])
            lc.set_segments(seg)
            lc.set_color(rgba)
            head.set_data([z[-1].real], [z[-1].imag])
            if feats is None and t >= len(traj) - 1 and abs(inward_vec[name]) > 0:  # trajectory finished
                # outward: from the origin pointing out; inward: pointing into the origin
                vec = k_in * to_xy(inward_vec[name])
                tail, tip = (-vec, np.zeros(2)) if inward[name] > 0 else (np.zeros(2), vec)
                arrows.append(ax.annotate(
                    "", xy=tip, xytext=tail, zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=COLORS[name], lw=3.5,
                                    shrinkA=0, shrinkB=0, mutation_scale=20)))
            if name in forces and t >= s + 1:  # force at s needs step s+1
                _, radial, tangential, _, _ = forces[name]
                start = to_xy(traj[s])
                for vec, ls in ((radial, "-"), (tangential, "--")):
                    if abs(vec) > 0:
                        arrows.append(ax.annotate(
                            "", xy=start + k * to_xy(vec), xytext=start, zorder=4,
                            arrowprops=dict(arrowstyle="-|>", color=COLORS[name], lw=2, ls=ls,
                                            shrinkA=0, shrinkB=0, mutation_scale=12)))
        step_text.set_text(f"step {t} / {n_steps - 1}")
        return arrows

    out.parent.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, draw, frames=n_steps + hold, interval=1000 / fps, blit=False)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=100, savefig_kwargs={"facecolor": SURFACE})
    if stills:
        draw(n_steps - 1)
        for ext in (".png", ".pdf"):
            fig.savefig(out.with_suffix(ext), dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="folder name under --root, e.g. flux, qwen_image, trellis")
    parser.add_argument("--bin", required=True,
                        help="frequency bin k, used as the index on every FFT dim (e.g. 3 -> ky=3, kx=3); "
                             "'all' makes one gif per bin in a folder; "
                             "'mean' / 'sum' draw the mean / sum of the trajectories over all bins")
    parser.add_argument("--step", default=None,
                        help="also draw the force at this step; with --bin mean or sum, save a still of the "
                             "state at this step instead of a gif. --step all (mean or sum) saves one "
                             "still per step in a folder")
    parser.add_argument("--gif", action="store_true",
                        help="single bin, mean or sum: gif of the state at every step, with the current "
                             "radial force (fixed zoom and arrow scale)")
    parser.add_argument("--sample_id", type=int, default=None,
                        help="use only this sample (the file numbered X, e.g. 7 -> 0007.pt) "
                             "instead of the mean over samples")
    parser.add_argument("--include_dc", action="store_true",
                        help="--bin mean / sum: also include bin 0 (DC), left out by default")
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--fft_dims", type=int, nargs="+", default=None,
                        help="dims to FFT over; default -2 -1, or 3 4 5 for TRELLIS files")
    parser.add_argument("--step_dim", type=int, default=0, help="dim of consecutive denoising steps")
    parser.add_argument("--feature_dim", type=int, default=2,
                        help="dim summed over (channels) in force_radial, as in latent_amp_phase_change.py")
    parser.add_argument("--feature_id", type=int, default=None,
                        help="use only this feature (channel) index along --feature_dim instead of "
                             "averaging / summing over all of them")
    parser.add_argument("--per_feature", action="store_true",
                        help="also draw every feature's own trajectory (thin, faint) in the same gif / "
                             "images, under the bold mean path; the force arrows and summaries stay on "
                             "the all-feature (or --feature_id) quantities")
    parser.add_argument("--per_bin", action="store_true",
                        help="with --bin mean or sum: draw every bin's own trajectory (thin, faint) in the same "
                             "gif / images, under the bold mean / sum path, no arrows. Combine with --feature_id "
                             "to follow one feature across all bins (DC left out unless --include_dc)")
    parser.add_argument("--stage", choices=["s1", "s2"], default="s1", help="TRELLIS files only")
    parser.add_argument("--max_files", type=int, default=None, help="use only the first N files per run")
    parser.add_argument("--fps", type=float, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None,
                        help="single bin: output gif (default <root>/figures/plane_<model>_bin<k>.gif), "
                             "with the last frame also saved as .png and .pdf. "
                             "--bin all: output folder (default <root>/figures/plane_<model>_bins/)")
    args = parser.parse_args()

    if args.step not in (None, "all"):
        try:
            args.step = int(args.step)
        except ValueError:
            raise SystemExit("--step must be an integer or 'all'")
    combine = args.bin in ("mean", "sum")  # one trajectory combining all bins
    if args.per_bin and not combine:
        raise SystemExit("--per_bin needs --bin mean or --bin sum")
    if args.per_bin and args.per_feature:
        raise SystemExit("use either --per_bin or --per_feature, not both")
    if args.gif and args.bin == "all":
        raise SystemExit("--gif needs a single bin, --bin mean or --bin sum (not --bin all)")
    if args.step == "all" and args.bin == "all":
        raise SystemExit("--step all needs a single bin, --bin mean or --bin sum (not --bin all)")
    if args.bin not in ("all", "mean", "sum"):
        try:
            int(args.bin)
        except ValueError:
            raise SystemExit("--bin must be an integer, 'all', 'mean' or 'sum'")

    base_paths = list_files(args.root / args.model / "latents", args.max_files)
    trellis = is_trellis_file(base_paths[0])
    if args.fft_dims is None:
        args.fft_dims = (3, 4, 5) if trellis else (-2, -1)

    runs = {name: list_files(d, args.max_files)
            for name, d in run_dirs(args.root, args.model, args.stage, trellis).items()}
    if args.sample_id is not None:  # keep only that sample's file in both runs
        for name, paths in runs.items():
            match = [p for p in paths if p.stem.isdigit() and int(p.stem) == args.sample_id]
            if not match:
                raise SystemExit(f"{name}: no file numbered {args.sample_id} in {paths[0].parent}")
            runs[name] = match
    # bins valid for both runs
    k_max = None
    for paths in runs.values():
        x0 = load_latent(paths[0], args.stage)
        dims = sorted({d % x0.ndim for d in args.fft_dims})
        km = bin_range([x0.shape[d] for d in dims])
        k_max = km if k_max is None else min(k_max, km)
    n_dims = len(dims)
    if args.bin == "all":
        ks = list(range(k_max + 1))
    elif combine:
        ks = list(range(0 if args.include_dc else 1, k_max + 1))
    else:
        ks = [int(args.bin)]
        if not 0 <= ks[0] <= k_max:
            raise SystemExit(f"--bin must be in [0, {k_max}] for these latents")
    freq_bins = [(k,) * n_dims for k in ks]

    trajs, feat_trajs, bin_trajs, force, inward = {}, {}, {}, {}, {}
    for name, paths in runs.items():
        traj, ft, f, i, shape = mean_bin_trajectories(paths, args.fft_dims, args.step_dim, args.feature_dim,
                                                  args.stage, freq_bins, args.device,
                                                  feature_id=args.feature_id)
        bin_trajs[name] = traj  # [S, n_bins], before combining the bins
        # mean / sum over the bins: the plotted trajectory and force_radial alike
        # (force_radial in latent_amp_phase_change.py averages over frequencies)
        if args.bin == "mean":
            traj, ft, f, i = (traj.mean(1, keepdims=True), ft.mean(2, keepdims=True),
                              f.mean(2, keepdims=True), i.mean(2, keepdims=True))
        if args.bin == "sum":
            traj, ft, f, i = (traj.sum(1, keepdims=True), ft.sum(2, keepdims=True),
                              f.sum(2, keepdims=True), i.sum(2, keepdims=True))
        elif args.bin == 'all':
            pass  # keep all bins, no mean / sum
        trajs[name] = traj      # [S, n_bins]
        feat_trajs[name] = ft   # [S, n_features, n_bins]
        force[name] = f         # [n_samples, S-2, n_bins]
        inward[name] = i
        print(f"{name:10s} {len(paths)} files, shape {shape}, {traj.shape[0]} steps")
    print()
    
    def feats_for(b):
        if args.per_bin:  # every bin's own trajectory, as the "features" of the plot
            return dict(bin_trajs)
        return {n: ft[:, :, b] for n, ft in feat_trajs.items()} if args.per_feature else None

    def radial_for(b):
        return {n: {**radial_summary(force[n][:, :, b], inward[n][:, :, b]),
                    "phase": total_phase_change(trajs[n][:, b])} for n in trajs}

    stage = f" {args.stage}" if trellis else ""
    suffix = f"_{args.stage}" if trellis else ""
    if args.sample_id is not None:
        stage += f", sample {args.sample_id}"
        suffix += f"_sample{args.sample_id}"
    if args.feature_id is not None:
        stage += f", feature {args.feature_id}"
        suffix += f"_feat{args.feature_id}"
    if args.per_feature:
        suffix += "_perfeat"
    if args.per_bin:
        suffix += "_perbin"
    if args.bin == "all":
        out_dir = args.out or args.root / "figures" / f"plane_{args.model}{suffix}_bins"
        for i, (k, fb) in enumerate(zip(ks, freq_bins)):
            out = out_dir / f"bin{k}.gif"
            radial = radial_for(i)
            plot_bin({n: t[:, i] for n, t in trajs.items()}, radial, f"{args.model}{stage}, bin {k} {fb}",
                     args.step, args.fps, out, stills=False, verbose=False, feats=feats_for(i))
            print(f"[{i + 1}/{len(ks)}] bin {k}: saved {out}", flush=True)
            for n, r in radial.items():
                print(f"    {n:10s} {radial_text(r)}")
    else:
        dc = "_dc" if combine and args.include_dc else ""
        label = (f"{args.model}{stage}, {args.bin} over bins {ks[0]}..{k_max}" if combine
                 else f"{args.model}{stage}, bin {ks[0]} {freq_bins[0]}")
        radial = radial_for(0)
        traj0 = {n: t[:, 0] for n, t in trajs.items()}
        feats0 = feats_for(0)
        if args.gif:
            steps = list(range(1, min(len(t) for t in traj0.values()) - 1))
            for n, r in radial.items():
                print(f"{n:10s} {radial_text(r)}")
            out = args.out or args.root / "figures" / f"plane_{args.model}{suffix}_bin{args.bin}{dc}_states.gif"
            states_gif(traj0, radial, label, steps, out, args.fps, feats=feats0)
            return
        # state view: always for --step all; for --step N only with mean / sum (a single bin
        # with --step N keeps the trajectory gif with force arrows at N)
        if args.step == "all" or (combine and args.step is not None):
            if args.step == "all":
                out_dir = args.out or args.root / "figures" / f"plane_{args.model}{suffix}_bin{args.bin}{dc}_steps"
                n_steps = min(len(t) for t in traj0.values())
                lim, k = fixed_view(traj0, radial, feats0)  # same zoom and arrows in every image
                for n, r in radial.items():
                    print(f"{n:10s} {radial_text(r)}")
                for st in range(1, n_steps - 1):
                    plot_state(traj0, radial, label, st, out_dir / f"step{st:03d}.png", exts=(".png",),
                               verbose=False, lim=lim, k=k, feats=feats0)
                print(f"saved {n_steps - 2} images (steps 1..{n_steps - 2}) in {out_dir}")
                return
            out = args.out or args.root / "figures" / f"plane_{args.model}{suffix}_bin{args.bin}{dc}_step{args.step}.png"
            plot_state(traj0, radial, label, args.step, out, feats=feats0)
            return
        tag = args.bin if combine else ks[0]
        out = args.out or args.root / "figures" / f"plane_{args.model}{suffix}_bin{tag}.gif"
        for n, t in traj0.items():
            print(f"{n:10s} |m| first={abs(t[0]):.4g} last={abs(t[-1]):.4g}")
        plot_bin(traj0, radial, label, args.step, args.fps, out, feats=feats0)
        print(f"saved {out} and last frame as .png / .pdf")


if __name__ == "__main__":
    main()
