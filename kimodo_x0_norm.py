"""Experiment: the norm of Kimodo's x0 prediction at every denoising step.

Kimodo samples with DDIM (eta = 0) and an x0-predicting denoiser. At each of the `--steps` steps the
denoiser (with CFG) returns x0_hat (B, L, D) in the model's normalized latent space; this script records
it by wrapping the DDIM sampler, and plots ||x0_hat||_2 (over all L x D entries) against the step.
The last x0_hat is the generated latent (at the final DDIM step alpha_bar_prev = 1).

Sampling is the same as run_kimodo.py (seeded CPU noise, seed + i for prompt i). By default the noise is
plain N(0, I). With --ref_dir it is phase-transferred as in run_kimodo.py: it keeps its own temporal
amplitude spectrum and takes the temporal Fourier phase of prompt i's reference motion
(<ref_dir>/<i:04d>_0.npz, encoded to the latent), mixed by --phase_lambda (1 = full reference phase).

--compare_with DIR compares this run with the run in DIR: x0_norm_mean.png (mean over all prompts and
samples per step, with a +-1 std band) and, for <= 10 prompts, x0_norm_compare.png (one panel per prompt).

Writes to --out_dir:
  x0_pred/<i:04d>.pt   (steps, B, L, D) float32, x0_hat at every step (first = most noisy)
  norms.npz            x0_norm (P, B, steps), eps_norm (P, B, steps): ||eps_hat|| implied by x0_hat,
                       xt_norm (P, B, steps + 1) for x_T..x_0, prompts, frames
  x0_norm.png          the plot
  x0_norm_mean.png     with --compare_with
  x0_norm_compare.png  with --compare_with and <= 10 prompts
  metadata.json

Usage (Kimodo env):
    python kimodo_x0_norm.py --num_prompts 5 --device cuda
    python kimodo_x0_norm.py --num_prompts 5 --device cpu      # works, slower
    python kimodo_x0_norm.py --ref_dir outputs/kimodo --out_dir outputs/kimodo_x0_norm_ref_phase \
        --compare_with outputs/kimodo_x0_norm                  # phase transfer, vs plain noise
    python kimodo_x0_norm.py --plot_only                       # redraw from norms.npz
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
from torch import nn

from run_hym import load_prompts, set_seed
from run_kimodo import DEFAULT_MODEL, generate, load_ref, make_noise

# Categorical slots 1-5 of the dataviz reference palette (light mode), in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


class RecordingSampler(nn.Module):
    """Wraps Kimodo's DDIMSampler: stores the x0 prediction it receives and the norm of the noise
    prediction implied by it, eps_hat = (x_t - sqrt(abar_t) x0_hat) / sqrt(1 - abar_t), computed with the
    sampler's own buffers exactly as DDIMSampler does, then returns the sampler's output."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        self.x0_preds = []
        self.eps_norms = []  # (B,) per step

    def forward(self, use_timesteps, x_t, pred_xstart, t):
        out = self.inner(use_timesteps, x_t, pred_xstart, t)  # also sets the diffusion buffers for use_timesteps
        diff = self.inner.diffusion
        eps = (diff.sqrt_recip_alphas_cumprod[t, None, None] * x_t - pred_xstart) \
            / diff.sqrt_recipm1_alphas_cumprod[t, None, None]
        self.x0_preds.append(pred_xstart.detach().float().cpu())
        self.eps_norms.append(eps.detach().float().flatten(1).norm(dim=-1).cpu())
        return out


def plot(norms_path: Path, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(norms_path, allow_pickle=False)
    x0_norm, prompts, frames, dim = d["x0_norm"], d["prompts"], d["frames"], int(d["feature_dim"])
    noise_label = str(d["noise"]) if "noise" in d.files else "plain noise"
    num_prompts, num_samples, steps = x0_norm.shape
    step_axis = np.arange(1, steps + 1)

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    many = num_prompts > len(SERIES)  # too many to tell apart: one thin translucent line each, no legend
    for i in range(num_prompts):
        color = SERIES[0] if many else SERIES[i]
        for k in range(num_samples):
            label = None if many or k else f"{i}: " + textwrap.shorten(str(prompts[i]), 60, placeholder="...")
            ax.plot(step_axis, x0_norm[i, k], color=color, lw=0.8 if many else 2, alpha=0.3 if many else 1,
                    label=label)
    # Reference: expected norm of the N(0, I) starting noise, sqrt(L * D), for the first prompt's length.
    noise_ref = float(np.sqrt(frames[0] * dim))
    ax.axhline(noise_ref, color="0.55", lw=1, ls="--")
    ax.annotate(rf"$\sqrt{{L\cdot D}}$ = {noise_ref:.0f}  (noise norm)", xy=(steps, noise_ref),
                xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom", fontsize=8, color="0.35")

    ax.set_xlabel("denoising step  (1 = pure noise, t = T  →  %d = final)" % steps)
    ax.set_ylabel(r"$\|\hat x_0\|_2$  (normalized latent)")
    ax.set_title(r"Kimodo: norm of the $x_0$ prediction at each DDIM step" + f"  ({noise_label})",
                 fontsize=11, loc="left")
    ax.set_xscale("log")  # the x0 prediction settles within the first ~10 steps
    ax.set_xlim(1, steps)
    ticks = [t for t in (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000) if t <= steps]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    style_axes(ax)
    if many:
        ax.text(0.99, 0.03, f"{num_prompts} prompts x {num_samples} sample(s), one line each", transform=ax.transAxes,
                ha="right", fontsize=8, color="0.35")
    else:
        ax.legend(fontsize=7.5, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.04))
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"wrote {out_png}")


def style_axes(ax) -> None:
    ax.grid(True, color="0.9", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("0.6")
    ax.tick_params(colors="0.3", labelsize=8)


def compare(dir_a: Path, dir_b: Path, out_png: Path) -> None:
    """One panel per prompt: ||x0_hat|| per step for run A (slot 1, blue) and run B (slot 2, orange)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    da, db = np.load(dir_a / "norms.npz"), np.load(dir_b / "norms.npz")
    if list(da["prompts"]) != list(db["prompts"]) or da["x0_norm"].shape != db["x0_norm"].shape:
        raise ValueError(f"{dir_a} and {dir_b} do not hold the same prompts / steps")
    label_a = str(da["noise"]) if "noise" in da.files else "plain noise"
    label_b = str(db["noise"]) if "noise" in db.files else "plain noise"
    num_prompts, num_samples, steps = da["x0_norm"].shape
    step_axis = np.arange(1, steps + 1)
    noise_ref = float(np.sqrt(da["frames"][0] * int(da["feature_dim"])))
    ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000) if t <= steps]

    ncols = min(num_prompts, 5)
    nrows = -(-num_prompts // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.3 * nrows + 0.7), dpi=150,
                             sharey=True, squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= num_prompts:
            ax.set_visible(False)
            continue
        for k in range(num_samples):
            ax.plot(step_axis, da["x0_norm"][i, k], color=SERIES[0], lw=2, label=label_a if k == 0 else None)
            ax.plot(step_axis, db["x0_norm"][i, k], color=SERIES[1], lw=2, label=label_b if k == 0 else None)
        ax.axhline(noise_ref, color="0.55", lw=1, ls="--", label=rf"noise norm $\sqrt{{L\cdot D}}$ = {noise_ref:.0f}")
        ax.set_xscale("log")
        ax.set_xlim(1, steps)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.set_title(f"{i}: " + "\n".join(textwrap.wrap(str(da["prompts"][i]), 38)[:2]), fontsize=8, loc="left")
        ax.set_xlabel("denoising step", fontsize=8)
        if i % ncols == 0:
            ax.set_ylabel(r"$\|\hat x_0\|_2$", fontsize=9)
        style_axes(ax)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.01, 1.0))
    fig.suptitle(r"Kimodo: norm of the $x_0$ prediction per DDIM step", fontsize=11, x=0.99, ha="right", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_png)
    plt.close(fig)
    print(f"wrote {out_png}")


# Paper style for the mean comparison: dark blue (blue ramp step 550) and red (categorical slot 8).
# Validated as a pair with the dataviz palette checks (CVD dE 18.4, normal dE 33.3).
PAPER_COLORS = ("#1c5cab", "#e34948")
PAPER_RC = {
    "font.family": "serif",
    "font.serif": ["cmr10"],             # Computer Modern, shipped with matplotlib
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,  # cmr10 has no minus glyph; mathtext draws numbers instead
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "pdf.fonttype": 42,
}


def compare_mean(dir_a: Path, dir_b: Path, out_png: Path, labels=(r"$z_T$", r"$z^*_T$"), key: str = "x0_norm",
                 ylabel: str = r"$\|\hat{z}_0\|_2$", log_x: bool = True, log_y: bool = False,
                 fname: str = "norms.npz", noise_line: bool = True) -> None:
    """Mean of norms.npz[key] per step over all prompts and samples: run A vs run B, +-1 std band.
    Sized for one column of a two-column paper (3.4 in); writes .png and .pdf.
    log_x suits x0_hat (changes early); eps_hat changes at the end, so it uses linear x and log y."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    da, db = np.load(dir_a / fname), np.load(dir_b / fname)
    if list(da["prompts"]) != list(db["prompts"]) or da[key].shape != db[key].shape:
        raise ValueError(f"{dir_a} and {dir_b} do not hold the same prompts / steps")
    steps = da[key].shape[-1]
    step_axis = np.arange(1, steps + 1)
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(3.4, 3.4))
        for d, color, label in ((da, PAPER_COLORS[0], labels[0]), (db, PAPER_COLORS[1], labels[1])):
            n = d[key].reshape(-1, steps)  # (prompts * samples, steps)
            mean, std = n.mean(0), n.std(0)
            ax.fill_between(step_axis, mean - std, mean + std, color=color, alpha=0.15, lw=0)
            ax.plot(step_axis, mean, color=color, lw=1.8, label=label)
        frames = set(int(f) for f in da["frames"]) if noise_line else set()
        if len(frames) == 1:
            noise_ref = float(np.sqrt(frames.pop() * int(da["feature_dim"])))
            ax.axhline(noise_ref, color="0.5", lw=0.8, ls="--")
            # x0 plot: label at the right end; eps plot (curves leave the line at the right): at the left
            ax.annotate(r"$\|\epsilon\|$", xy=(steps if log_x else 1, noise_ref), xytext=(-3 if log_x else 3, -3),
                        textcoords="offset points", ha="right" if log_x else "left", va="top", fontsize=9.5,
                        color="0.35")
        ax.set_xlim(1, steps)
        if log_x:
            ax.set_xscale("log")
            ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000) if t <= steps]
        else:
            every = 5 if steps <= 30 else 10 if steps <= 60 else 20
            ticks = [1] + list(range(every, steps + 1, every))
        ax.set_xticks(ticks, [str(t) for t in ticks])
        if log_y:
            from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

            ax.set_yscale("log")
            if noise_line:
                ax.set_ylim(bottom=min(150.0, ax.get_ylim()[0]))  # room for the ||eps|| label under the line
            lo, hi = ax.get_ylim()
            yt = [v for v in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 150, 200, 300, 500, 1000, 2000, 3000, 5000)
                  if lo <= v <= hi and (v >= 100 or not noise_line)]
            ax.yaxis.set_major_locator(FixedLocator(yt))
            ax.set_yticks(yt, [str(v) for v in yt])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_ylim(bottom=0)
        ax.minorticks_off()
        ax.set_xlabel("Denoising step")
        ax.set_ylabel(ylabel)
        ax.grid(True, color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("0.4")
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(colors="0.2", width=0.8)
        ax.set_box_aspect(0.75)  # plotting area 4:3 (height / width); the saved figure is cropped to its contents
        ax.legend(frameon=False, loc="lower right" if log_x else "upper left", handlelength=1.6, fontsize=11)
        fig.tight_layout(pad=0.3)
        fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    print(f"wrote {out_png} and {out_png.with_suffix('.pdf')}")


def compare_lambdas(runs, out_png: Path, key: str = "x0_norm", ylabel: str = r"$\|\hat{z}_0\|_2$",
                    fname: str = "norms.npz", noise_line: bool = True, log_x: bool = True,
                    log_y: bool = False, ymin: float | None = None,
                    aspect: float = 0.75) -> None:
    """Mean <fname>[key] (default ||x0_hat||) per step for several phase_lambda runs [(lambda, dir), ...] on one log-x axis.
    lambda is ordered, so the lines take an ordered color ramp (magma, dark = 0, light = 1)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, Normalize

    # magma without its near-white top end, so lambda = 1 stays visible on white
    cmap = ListedColormap(plt.get_cmap("magma")(np.linspace(0.05, 0.85, 256)))
    runs = sorted(runs)
    data = [(lam, np.load(d / fname)) for lam, d in runs]
    prompts0 = list(data[0][1]["prompts"])
    for lam, d in data:
        if list(d["prompts"]) != prompts0:
            raise ValueError(f"run lambda={lam} does not hold the same prompts")
    steps = data[0][1][key].shape[-1]
    step_axis = np.arange(1, steps + 1)
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(3.4, 3.4))
        for lam, d in data:
            mean = d[key].reshape(-1, steps).mean(0)
            ax.plot(step_axis, mean, color=cmap(lam), lw=1.6)
        frames = set(int(f) for f in data[0][1]["frames"])
        if noise_line and len(frames) == 1:
            noise_ref = float(np.sqrt(frames.pop() * int(data[0][1]["feature_dim"])))
            ax.axhline(noise_ref, color="0.5", lw=0.8, ls="--")
            # label under the line, or above it when the axis starts just below the line
            below = ymin is None or ymin < noise_ref - 0.08 * (ax.get_ylim()[1] - ymin)
            ax.annotate(r"$\|\epsilon\|$", xy=(1, noise_ref), xytext=(3, -3 if below else 2),
                        textcoords="offset points", ha="left", va="top" if below else "bottom", fontsize=9.5,
                        color="0.35")
        ax.set_xlim(1, steps)
        if log_x:
            ax.set_xscale("log")
            ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000) if t <= steps]
        else:
            ticks = [1] + list(range(20, steps + 1, 20))
        ax.set_xticks(ticks, [str(t) for t in ticks])
        if log_y:
            from matplotlib.ticker import FixedLocator, NullLocator

            ax.set_yscale("log")
            lo, hi = ax.get_ylim()
            yt = [v for v in (1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30,
                                  50, 100) if lo <= v <= hi]
            ax.yaxis.set_major_locator(FixedLocator(yt))
            ax.set_yticks(yt, [f"{v:g}" for v in yt])
            ax.yaxis.set_minor_locator(NullLocator())
        elif ymin is not None:
            ax.set_ylim(ymin, ymin + (ax.get_ylim()[1] - ymin) * 1.04)
        else:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.04)
        ax.minorticks_off()
        ax.set_xlabel("Denoising step")
        ax.set_ylabel(ylabel)
        ax.grid(True, color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("0.4")
            ax.spines[side].set_linewidth(0.8)
        ax.tick_params(colors="0.2", width=0.8)
        ax.set_box_aspect(aspect)  # plotting area height / width
        cax = ax.inset_axes([1.04, 0.0, 0.03, 1.0])  # same height as the plotting area
        cbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax, ticks=[0, 0.5, 1])
        cbar.ax.set_yticklabels(["0", "0.5", "1"])
        cbar.set_label(r"$\lambda$", rotation=0, labelpad=8, va="center")
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(colors="0.2", width=0.8, length=3)
        fig.tight_layout(pad=0.3)
        fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    print(f"wrote {out_png} and {out_png.with_suffix('.pdf')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=Path("bones_seed-100.txt"))
    parser.add_argument("--num_prompts", type=int, default=None, help="Use the first N prompts (default: all)")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/kimodo_x0_norm"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_samples", type=int, default=1, help="Samples per prompt")
    parser.add_argument("--num_frames", type=int, default=150)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ref_dir", type=Path, default=None,
                        help="Phase transfer: prompt i takes the temporal phase of <ref_dir>/<i:04d>_0.npz "
                        "(e.g. outputs/kimodo). Default: plain noise")
    parser.add_argument("--phase_lambda", type=float, default=1.0,
                        help="With --ref_dir: 0 = noise phase, 1 = reference phase (default)")
    parser.add_argument("--compare_with", type=Path, default=None,
                        help="Another run's out_dir: also draw x0_norm_compare.png (this run vs that one)")
    parser.add_argument("--plot_only", action="store_true", help="Only redraw the plots from norms.npz")
    args = parser.parse_args()
    args.out_dir = args.out_dir.expanduser().resolve()
    if args.ref_dir is not None:
        args.ref_dir = args.ref_dir.expanduser().resolve()
        if args.ref_dir == args.out_dir:
            parser.error("--out_dir must differ from --ref_dir")
    if args.compare_with is not None:
        args.compare_with = args.compare_with.expanduser().resolve()

    def draw():
        plot(args.out_dir / "norms.npz", args.out_dir / "x0_norm.png")
        if args.compare_with is not None:
            compare_mean(args.compare_with, args.out_dir, args.out_dir / "x0_norm_mean.png")
            if "eps_norm" in np.load(args.out_dir / "norms.npz").files:
                compare_mean(args.compare_with, args.out_dir, args.out_dir / "eps_norm_mean.png", key="eps_norm",
                             ylabel=r"$\|\hat{\epsilon}\|_2$", log_x=False, log_y=True)
            if len(np.load(args.out_dir / "norms.npz")["prompts"]) <= 10:
                compare(args.compare_with, args.out_dir, args.out_dir / "x0_norm_compare.png")

    if args.plot_only:
        draw()
        return
    noise_label = ("plain noise" if args.ref_dir is None else
                   f"phase transfer from {args.ref_dir.name}" + (f", λ={args.phase_lambda:g}" if args.phase_lambda != 1 else ""))

    prompts = load_prompts(args.prompts.expanduser().resolve(), args.num_frames)[: args.num_prompts]
    from kimodo import load_model

    set_seed(args.seed)
    model, resolved = load_model(args.model, device=args.device, default_family="Kimodo", return_resolved_name=True)
    recorder = RecordingSampler(model.sampler)
    model.sampler = recorder
    (args.out_dir / "x0_pred").mkdir(parents=True, exist_ok=True)

    x0_norms, eps_norms, xt_norms, meta = [], [], [], []
    for idx, (prompt, length) in enumerate(prompts):
        seed = args.seed + idx
        ref = load_ref(model, args.ref_dir, idx) if args.ref_dir is not None else None
        noise = make_noise(model, args.num_samples, length, seed, ref, args.phase_lambda)
        recorder.x0_preds.clear()
        recorder.eps_norms.clear()
        _, trajectory = generate(model, prompt, length, noise, args.steps, {}, post_processing=False,
                                 cfg_kwargs={})
        x0 = torch.stack(recorder.x0_preds)  # (steps, B, L, D)
        if x0.shape[0] != args.steps:
            raise RuntimeError(f"recorded {x0.shape[0]} x0 predictions, expected {args.steps}")
        if not torch.allclose(x0[-1], trajectory[-1], atol=1e-4):
            print("  note: last x0_hat differs from the final latent", file=sys.stderr)
        torch.save(x0, args.out_dir / "x0_pred" / f"{idx:04d}.pt")
        x0_norms.append(x0.flatten(2).norm(dim=-1).T.numpy())          # (B, steps)
        eps_norms.append(torch.stack(recorder.eps_norms).T.numpy())     # (B, steps)
        xt_norms.append(trajectory.flatten(2).norm(dim=-1).T.numpy())  # (B, steps + 1)
        meta.append({"index": idx, "prompt": prompt, "seed": seed, "frames": length})
        n = x0_norms[-1][0]
        print(f"[{idx + 1}/{len(prompts)}] frames={length} ||x0_hat||: first={n[0]:.1f} "
              f"min={n.min():.1f}@{n.argmin() + 1} final={n[-1]:.1f}  {prompt[:60]}", flush=True)

    # One value per step regardless of the prompt's length, so prompts of different lengths stack fine.
    x0_arr, xt_arr = np.stack(x0_norms), np.stack(xt_norms)
    eps_arr = np.stack(eps_norms)
    np.savez(args.out_dir / "norms.npz", x0_norm=x0_arr, eps_norm=eps_arr, xt_norm=xt_arr,
             prompts=np.array([m["prompt"] for m in meta]), frames=np.array([m["frames"] for m in meta]),
             feature_dim=model.motion_rep.motion_rep_dim, noise=noise_label)
    with open(args.out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   "resolved_model": resolved, "cfg": "model default", "noise": noise_label, "samples": meta},
                  f, indent=2)
    draw()


if __name__ == "__main__":
    main()
