"""Illustrates the force metrics of latent_amp_phase_change.py for one FFT coefficient.

The coefficient a[s] is a point in the complex plane that moves over denoising steps.
    acc  = a[s+1] - 2 a[s] + a[s-1]          (force, unit mass)
    u    = a[s] / |a[s]|                      (unit radial direction)
    acc * conj(u) = radial + i * tangential   (acc rotated into the frame of a[s])

Panels:
    (a) a general step: the force splits into a radial and a tangential part
    (b) amplitude speeds up along a fixed direction: radial force only
    (c) rotation at constant radius and speed: still a radial (centripetal) force,
        even though |a| does not change

Usage:
    python plot_radial_force.py --out outputs/figures/radial_force
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#d9d8d3"
PATH = "#8a8984"
RADIAL = "#2a78d6"      # blue
TANGENTIAL = "#eb6834"  # orange
FORCE = "#6250d6"       # violet


def arrow(ax, start, vec, color, lw=2.0, ls="-", z=3):
    ax.annotate("", xy=start + vec, xytext=start, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=14))


def decompose(prev, mid, nxt):
    acc = nxt - 2 * mid + prev
    u = mid / np.linalg.norm(mid)
    radial = (acc @ u) * u
    return acc, radial, acc - radial, u


def draw(ax, pts, title, note, lim):
    prev, mid, nxt = pts
    acc, radial, tangential, u = decompose(prev, mid, nxt)
    r = np.linalg.norm(mid)

    # axes, origin, circle of radius |a[s]|, and the radial line through a[s]
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.add_patch(plt.Circle((0, 0), r, fill=False, ls=(0, (4, 3)), color=GRID, lw=1.2, zorder=0))
    ax.plot([0, u[0] * lim * 1.5], [0, u[1] * lim * 1.5], ls=":", color=RADIAL, lw=1.2, alpha=0.6, zorder=1)
    ax.plot(0, 0, "o", color=INK, ms=4, zorder=4)
    ax.text(-0.08, -0.08, "0", ha="right", va="top", color=MUTED, fontsize=10)

    # trajectory and step velocities
    arrow(ax, prev, mid - prev, PATH, lw=1.6)
    arrow(ax, mid, nxt - mid, PATH, lw=1.6)
    for p, name, off in ((prev, "a[s−1]", (-0.1, 0.05)), (mid, "a[s]", (0.12, -0.08)),
                         (nxt, "a[s+1]", (0.1, 0.05))):
        ax.plot(*p, "o", color=INK, ms=8, mec="#fcfcfb", mew=2, zorder=5)
        ax.text(p[0] + off[0], p[1] + off[1], name, color=INK, fontsize=11,
                ha="right" if off[0] < 0 else "left", va="center")
    n = np.array([-u[1], u[0]])  # unit normal, to the left of the radial line
    ax.text(*(0.3 * mid - 0.13 * n),
            "|a[s]|", color=MUTED, fontsize=10, rotation=np.degrees(np.arctan2(mid[1], mid[0])),
            ha="center", va="center")
    ax.plot([0, mid[0]], [0, mid[1]], color=GRID, lw=1.2, zorder=1)

    # force and its two parts, drawn from a[s]; dashed lines close the rectangle
    if np.linalg.norm(tangential) > 1e-6 and np.linalg.norm(radial) > 1e-6:
        ax.plot(*np.stack([mid + radial, mid + acc]).T, ls="--", color=MUTED, lw=0.8, zorder=2)
        ax.plot(*np.stack([mid + tangential, mid + acc]).T, ls="--", color=MUTED, lw=0.8, zorder=2)
    if np.linalg.norm(radial) > 1e-6:
        # with no tangential part the radial arrow equals the force; shift it aside to keep both visible
        shift = 0.0 if np.linalg.norm(tangential) > 1e-6 else 0.09
        arrow(ax, mid + shift * n, radial, RADIAL, lw=2.4, z=4)
    if np.linalg.norm(tangential) > 1e-6:
        arrow(ax, mid, tangential, TANGENTIAL, lw=2.4, z=4)
    arrow(ax, mid, acc, FORCE, lw=2.4, z=4)

    ax.set_xlim(-0.3, lim)
    ax.set_ylim(-0.3, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Re", color=MUTED)
    ax.set_ylabel("Im", color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.text(0.0, -0.13, note, transform=ax.transAxes, color=MUTED, fontsize=9.5, va="top", wrap=True)

    rad = acc @ u
    tan = acc @ n
    ax.text(0.98, 0.02, f"|force| = {np.linalg.norm(acc):.2f}\nradial = {rad:+.2f}\ntangential = {tan:+.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5, color=INK, family="monospace")
    print(f"{title}: force={np.linalg.norm(acc):.3f} radial={rad:+.3f} tangential={tan:+.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/figures/radial_force"),
                        help="output path without extension; writes .png and .pdf")
    args = parser.parse_args()

    # (a) a bending path: the step turns and slows down
    general = np.array([[1.2, 0.5], [1.9, 1.3], [2.0, 2.4]])
    # (b) moving outward along one ray with growing steps
    d = np.array([np.cos(np.radians(35)), np.sin(np.radians(35))])
    outward = np.stack([0.8 * d, 1.4 * d, 2.5 * d])
    # (c) constant radius and constant angular speed
    ang = np.radians([15, 45, 75])
    circle = 2.0 * np.stack([np.cos(ang), np.sin(ang)], 1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 6.0), facecolor="#fcfcfb")
    draw(axes[0], general, "(a) General step",
         "The force splits into a radial part (along a[s]) and a\n"
         "tangential part (perpendicular to it).", 3.0)
    draw(axes[1], outward, "(b) Amplitude speeds up",
         "Same direction, growing steps: the force lies on the\n"
         "radial line, so it is all radial, no tangential part.", 3.0)
    draw(axes[2], circle, "(c) Pure rotation",
         "|a| stays the same, yet the force points to the origin:\n"
         "force_radial ≈ v²/r comes from turning, not amplitude.", 3.0)
    for ax in axes:
        ax.set_facecolor("#fcfcfb")

    handles = [plt.Line2D([], [], color=c, lw=2.4, label=l) for c, l in (
        (FORCE, "force = a[s+1] − 2a[s] + a[s−1]"),
        (RADIAL, "force_radial = Re(force · conj(u)),  u = a[s]/|a[s]|"),
        (TANGENTIAL, "force_tangential = Im(force · conj(u))"),
        (PATH, "steps a[s] − a[s−1],  a[s+1] − a[s]"),
    )]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10,
               labelcolor=INK, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out.with_suffix(f".{ext}"), dpi=200, facecolor=fig.get_facecolor())
    print(f"saved {args.out}.png / .pdf")


if __name__ == "__main__":
    main()
