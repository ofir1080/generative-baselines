"""Paper-style figure of the band spectrum of z_t: Amplitude | Phase, side by side, one figure per run.

Reads <outputs>/<run>_user_bs1/user_funcs.npz (written by the band-size-1 runs: `power` (steps + 1, bands) = log1p band
power, `phase_unwrapped` (steps + 1, bands) = band phase unwrapped along the steps) and writes next to it
    paper_spectrum.png / paper_spectrum.pdf
in the paper figure style (3.5 in column width, cmr10 serif, open frame, inward ticks, 600 dpi, fixed margins,
no bbox_inches="tight"). Heatmaps use PowerNorm(gamma=0.6), magma, x = diffusion timestep counting down to 0,
y = frequency band (lowest at the bottom); the colorbar belongs to the phase panel and has no ticks.

Usage:
    python advanced_baselines/make_paper_spectrum.py                    # every outputs/*_user_bs1
    python advanced_baselines/make_paper_spectrum.py outputs/kimodo_spectrum_user_bs1 ...
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT = 3.5, 1.75          # inches, one column
TITLE, LABEL, TICK = 8.5, 8, 7.5   # points
GAMMA = 0.6

RC = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": TICK, "axes.labelsize": LABEL, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "axes.labelpad": 1.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "axes.linewidth": 0.5, "xtick.direction": "in", "ytick.direction": "in",
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "0.85", "grid.linewidth": 0.4,
    "savefig.dpi": 600,
}


def style_axes(ax):
    """Open frame, inward ticks on left/bottom only, no minor ticks."""
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(top=False, right=False)


def make_figure(power: np.ndarray, phase: np.ndarray, out_base: Path):
    """power, phase: (steps + 1, bands), row i = z_i (row 0 = pure noise). out_base: path without extension."""
    n = power.shape[0] - 1
    steps = np.arange(n, -1, -1)                        # timestep labels, n (noise) ... 0 (final latent)
    ticks = np.linspace(0, n, 6, dtype=int)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT))
        for ax, data, title in [(axes[0], power, "Amplitude"), (axes[1], phase, "Phase")]:
            style_axes(ax)
            ax.grid(False)  # the heatmap covers the whole axes
            im = ax.imshow(data.T, aspect="auto", origin="lower", cmap="magma", interpolation="nearest",
                           norm=mcolors.PowerNorm(gamma=GAMMA), rasterized=True)
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(steps[i]) for i in ticks])
            ax.set_yticks([])
            ax.set_xlabel(r"Diffusion timestep $t$")
            ax.set_title(title, fontsize=TITLE, pad=4)
        axes[0].set_ylabel("Frequency band")
        cax = axes[1].inset_axes([1.05, 0.0, 0.06, 1.0])  # same height as the plot
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Band phase", fontsize=LABEL, labelpad=3)
        cbar.outline.set_linewidth(0.5)
        cbar.set_ticks([])
        fig.subplots_adjust(left=0.085, right=0.87, bottom=0.20, top=0.875, wspace=0.17)
        for ext in ("png", "pdf"):
            fig.savefig(f"{out_base}.{ext}", dpi=600)  # no bbox_inches="tight"
        plt.close(fig)


def main():
    dirs = [Path(a) for a in sys.argv[1:]] or sorted((ROOT / "outputs").glob("*_user_bs1"))
    for d in dirs:
        z = np.load(d / "user_funcs.npz")
        make_figure(z["power"], z["phase_unwrapped"], d / "paper_spectrum")
        print(f"{d.name}: power {z['power'].shape} -> {d / 'paper_spectrum.png'}")


if __name__ == "__main__":
    main()
