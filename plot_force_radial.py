"""Illustrates how force_radial and its arrow are computed (visualize_plane.py,
latent_amp_phase_change.py), with small synthetic numbers.

Panels:
    (a) one coefficient (one sample, one channel, one bin): acceleration F at step s,
        unit direction u, and the radial part R = Re(F * conj(u))
    (b) one sample at step s: R for every channel; force_radial sums |R| over channels,
        the direction sign sums -R (toward the origin positive)
    (c) per-sample curve over steps -> mean over steps -> mean ± std over samples
    (d) the drawn arrow: along the trajectory's mean radial direction d, length = mean
        force_radial, pointing out of / into the origin by the sign of g

Usage:
    python plot_force_radial.py --out outputs/figures/force_radial_explained
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

SURFACE = "#ffffff"
INK = "#222222"
MUTED = "#555555"
FRAME = "#d0d0d0"
PATH = "#8a8984"
FORCE = "#6250d6"     # violet: acceleration F
OUTWARD = "#2a78d6"   # blue: radial part pointing away from the origin
INWARD = "#eb6834"    # orange: radial part pointing toward the origin
TRAJ = plt.get_cmap("magma")(0.15)


def arrow(ax, start, vec, color, lw=2.2, ls="-", z=3, ms=14):
    ax.annotate("", xy=start + vec, xytext=start, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=ms))


def plane(ax, lim_x, lim_y):
    ax.set_xlim(*lim_x)
    ax.set_ylim(*lim_y)
    ax.set_aspect("equal")
    ax.axhline(0, color=FRAME, lw=1, zorder=0)
    ax.axvline(0, color=FRAME, lw=1, zorder=0)
    for sp in ax.spines.values():
        sp.set_color(FRAME)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel("Re", color=MUTED)
    ax.set_ylabel("Im", color=MUTED)


def title(ax, text, sub):
    ax.set_title(text, loc="left", color=INK, fontsize=12, pad=24)
    ax.text(0, 1.02, sub, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="bottom")


def panel_a(ax):
    """One coefficient: F, u and R."""
    a_prev, a_mid, a_next = np.array([1.2, 0.5]), np.array([1.9, 1.3]), np.array([2.0, 2.4])
    F = a_next - 2 * a_mid + a_prev
    u = a_mid / np.linalg.norm(a_mid)
    R = F @ u
    plane(ax, (-0.3, 3.0), (-0.3, 3.0))
    ax.plot([0, u[0] * 3.6], [0, u[1] * 3.6], ls=":", color=MUTED, lw=1, zorder=1)
    ax.text(*(u * 2.75 + [0.05, -0.18]), "direction u", color=MUTED, fontsize=9, rotation=34)
    arrow(ax, a_prev, a_mid - a_prev, PATH, lw=1.6)
    arrow(ax, a_mid, a_next - a_mid, PATH, lw=1.6)
    for p, name, off in ((a_prev, "$a_{s-1}$", (0.08, -0.12)), (a_mid, "$a_s$", (0.1, -0.1)),
                         (a_next, "$a_{s+1}$", (0.1, 0.0))):
        ax.plot(*p, "o", color=INK, ms=7, mec=SURFACE, mew=1.5, zorder=5)
        ax.text(p[0] + off[0], p[1] + off[1], name, color=INK, fontsize=12)
    ax.plot(0, 0, "o", color=INK, ms=4)
    ax.text(-0.08, -0.08, "0", ha="right", va="top", color=MUTED)
    # projection of F onto the radial line
    foot = a_mid + R * u
    ax.plot(*np.stack([a_mid + F, foot]).T, ls="--", color=MUTED, lw=0.9, zorder=2)
    arrow(ax, a_mid, F, FORCE, lw=2.4, z=4)
    arrow(ax, a_mid, R * u, INWARD if R < 0 else OUTWARD, lw=3, z=5)
    ax.text(*(a_mid + F + [-0.15, 0.1]), "F", color=FORCE, fontsize=13, ha="right")
    ax.text(*(foot + [0.02, -0.28]), f"R = {R:+.2f}\n(toward 0)", color=INWARD, fontsize=10)
    ax.text(0.03, 0.97,
            r"$F = a_{s+1} - 2a_s + a_{s-1}$" "\n"
            r"$u = a_s\,/\,(|a_s| + \varepsilon)$" "\n"
            r"$R = \mathrm{Re}(F\,\bar{u})$",
            transform=ax.transAxes, va="top", fontsize=11, color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc=SURFACE, ec=FRAME))
    title(ax, "(a) Radial part of the acceleration",
          "one sample n, one channel c, one bin k, at step s")


def panel_b(ax):
    """One sample at step s: R per channel, then the two sums."""
    R = np.array([-0.33, 0.21, 0.45, -0.12, 0.08, -0.50, 0.30, 0.15])
    c = np.arange(1, len(R) + 1)
    ax.bar(c, R, color=[INWARD if r < 0 else OUTWARD for r in R], width=0.6, zorder=2)
    ax.axhline(0, color=INK, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(FRAME)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xticks(c)
    ax.set_xlabel("channel c", color=MUTED)
    ax.set_ylabel(r"$R_c$", color=MUTED)
    ax.set_ylim(-0.75, 0.75)
    f, g = np.abs(R).sum(), (-R).sum()
    ax.text(0.98, 0.97,
            r"$f_s = \sum_c |R_c|$" f" = {f:.2f}\n"
            r"$g_s = \sum_c (-R_c)$" f" = {g:+.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=11, color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc=SURFACE, ec=FRAME))
    ax.text(0.02, 0.04, "blue: away from 0      orange: toward 0", transform=ax.transAxes,
            fontsize=9, color=MUTED)
    title(ax, "(b) Sum over channels",
          "f (force_radial) adds sizes; g keeps the sign, for the arrow's in/out")


def panel_c(fig, spec, rng):
    """Per-sample curves over steps, then mean ± std over samples."""
    gs = GridSpecFromSubplotSpec(1, 2, subplot_spec=spec, width_ratios=[3.2, 1], wspace=0.08)
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    steps = np.arange(1, 50)
    n_curves, n_samples = 5, 40
    base = 2.2 + 1.8 * np.exp(-((steps - 32) / 10) ** 2)
    per_sample = []
    for i in range(n_samples):
        curve = base * rng.uniform(0.75, 1.25) + 0.25 * np.sin(steps / rng.uniform(3, 7) + i)
        per_sample.append(curve.mean())
        if i < n_curves:
            line, = ax.plot(steps, curve, color=TRAJ, alpha=0.35 + 0.13 * i, lw=1.4)
            ax.plot([steps[-1] + 1.5, steps[-1] + 4], [curve.mean()] * 2, color=line.get_color(), lw=2)
    ax.set_xlim(0, 54)
    ax.set_ylim(1.3, 5.6)  # room for the formula above the curves
    ax.set_xlabel("step s", color=MUTED)
    ax.set_ylabel(r"$f^{(n)}_s$", color=MUTED)
    ax.text(0.02, 0.97, r"$f^{(n)} = \frac{1}{S-2}\sum_s f^{(n)}_s$" "  (ticks on the right)",
            transform=ax.transAxes, va="top", fontsize=10.5, color=INK)
    per_sample = np.array(per_sample)
    jitter = rng.uniform(-0.25, 0.25, n_samples)
    ax2.scatter(jitter, per_sample, s=12, color=TRAJ, alpha=0.5, zorder=2)
    m, sd = per_sample.mean(), per_sample.std()
    ax2.errorbar(0, m, yerr=sd, fmt="o", color=INK, ms=7, capsize=6, lw=2, zorder=3)
    ax2.set_xlim(-0.6, 0.6)
    ax2.set_ylim(ax.get_ylim())
    ax2.set_xticks([])
    ax2.set_yticklabels([])
    ax2.set_xlabel("samples", color=MUTED)
    ax2.text(0.5, 0.97, r"$\bar f \pm \sigma_f$", transform=ax2.transAxes, ha="center", va="top",
             fontsize=11, color=INK)
    for a in (ax, ax2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(FRAME)
        a.tick_params(colors=MUTED, labelsize=8)
    title(ax, "(c) Mean over steps, then over samples",
          "each sample's curve is averaged over steps; the reported value is mean ± std over samples")


def panel_d(ax):
    """The arrow: mean radial direction of the plotted trajectory, length and in/out."""
    t = np.linspace(0, 1, 30)
    m = (0.4 + 2.2 * t) * np.exp(1j * np.radians(-40 + 80 * t ** 2))  # the plotted mean trajectory
    plane(ax, (-1.6, 3.0), (-2.3, 2.3))
    ax.plot(m.real, m.imag, color=TRAJ, lw=2, zorder=2)
    ax.plot(m[-1].real, m[-1].imag, "o", color=TRAJ, ms=7, mec=SURFACE, mew=1.2, zorder=3)
    ax.text(m[-1].real + 0.08, m[-1].imag, r"$m_s$", color=TRAJ, fontsize=12)
    # unit directions m_s / |m_s| of the steps, drawn as short gray rays
    for z in m[1:-1:3]:
        ax.plot([0, 0.9 * z.real / abs(z)], [0, 0.9 * z.imag / abs(z)], color=PATH, lw=0.8, alpha=0.6)
    d = np.mean(m[1:-1] / np.abs(m[1:-1]))
    d /= abs(d)
    ax.plot([-1.5 * d.real, 3 * d.real], [-1.5 * d.imag, 3 * d.imag], ls=":", color=MUTED, lw=1)
    length = 1.6
    arrow(ax, np.zeros(2), length * np.array([d.real, d.imag]), OUTWARD, lw=3.5, z=6, ms=20)
    ax.text(*(length * np.array([d.real, d.imag]) + [-0.2, 0.25]), r"$\bar f$ along $\hat d$",
            color=OUTWARD, fontsize=11)
    ax.text(0.03, 0.97,
            r"$\hat d = \frac{\sum_s m_s/|m_s|}{|\sum_s m_s/|m_s||}$" "\n"
            r"$g < 0$: out of the origin" "\n"
            r"$g > 0$: into the origin",
            transform=ax.transAxes, va="top", fontsize=11, color=INK,
            bbox=dict(boxstyle="round,pad=0.4", fc=SURFACE, ec=FRAME))
    ax.text(0.97, 0.03, "gray rays: $m_s/|m_s|$ at each step", transform=ax.transAxes, ha="right",
            fontsize=9, color=MUTED)
    title(ax, "(d) The drawn arrow",
          "length = mean force_radial, line = mean radial direction, in/out = sign of g")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/figures/force_radial_explained"),
                        help="output path without extension; writes .png and .pdf")
    args = parser.parse_args()
    rng = np.random.default_rng(0)

    fig = plt.figure(figsize=(14, 12.5), facecolor=SURFACE)
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.06)
    panel_a(fig.add_subplot(gs[0, 0]))
    panel_b(fig.add_subplot(gs[0, 1]))
    panel_c(fig, gs[1, 0], rng)
    panel_d(fig.add_subplot(gs[1, 1]))
    fig.suptitle("How force_radial and its arrow are computed", x=0.06, y=0.975, ha="left", fontsize=15, color=INK)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=170, facecolor=SURFACE)
    print(f"saved {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
