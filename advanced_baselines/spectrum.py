"""Spectrum of z_t over the denoising process, as heatmaps (shared by run_flux.py and run_wan22.py).

`--spectrum` records, at every scheduler step, the band power and band phase of the latent z_t (the sample the
transformer sees; the last row is the final latent). The transform follows the latent's layout:
    image (B, C, h, w), video (B, C, T, h, w):  spatial, 2D rfft2 over (h, w), binned into radial bands of width 1
        (min(h, w) / 2 bands, rings up to the Nyquist of the shorter side); a video is done per latent frame, and
        frames, channels and batch are averaged
    motion (B, T, C):                            temporal, 1D rfft along T (the axis of the original band-spectrum
        functions), one band per temporal frequency (T // 2 + 1, DC first), averaged over batch and features
Power is log1p of the mean |F|^2 of the orthonormal FFT (white N(0, 1) noise: 0.69 in every band); phase is the
circular mean angle(mean(exp(i angle F))) (a plain mean of angles breaks at the +-pi wrap). Plots: left, power with
left, power with each column (step) normalized to sum to 1; right, phase unwrapped along the steps.

3D volumes (TRELLIS stage 1, 8 x 16^3): `--spectrum_dims xyz`, a 3D rfftn binned into spherical shells of width 1.

Offline (no model): `--spectrum_from_latents DIR` averages the spectra of saved trajectories DIR/*.pt, and
`--replot_spectrum npz ...` re-draws saved heatmaps (see `offline_cli`).
"""

import argparse
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


# ----------------------------------------------------------------------------------------------------- band stats

def _radial_bins(sizes, n_bands: int, skip_dc: bool = False):
    """Radial band index of every bin of an rfftn over axes of the given sizes (the last axis is the half-spectrum),
    and a mask of the bins used: radius <= Nyquist of the shortest axis (corners left out), optionally without DC."""
    freqs = [np.fft.fftfreq(n) * n for n in sizes[:-1]] + [np.fft.rfftfreq(sizes[-1]) * sizes[-1]]
    r = np.sqrt(sum(g ** 2 for g in np.meshgrid(*freqs, indexing="ij")))
    nyquist = min(sizes) / 2
    band = np.minimum((r / nyquist * n_bands).astype(int), n_bands - 1)
    return band, (r <= nyquist) & ((r > 0) if skip_dc else True)


def _band_mean(v: np.ndarray, band: np.ndarray, valid: np.ndarray, n_bands: int) -> np.ndarray:
    b = band[valid]
    cnt = np.bincount(b, minlength=n_bands)
    re = np.bincount(b, weights=v[valid].real, minlength=n_bands)
    im = np.bincount(b, weights=v[valid].imag, minlength=n_bands) if np.iscomplexobj(v) else 0
    out = (re + 1j * im) / np.maximum(cnt, 1)
    return out if np.iscomplexobj(v) else out.real


def _edge_mean(v: np.ndarray, n_bands: int) -> np.ndarray:
    """Mean of a 1D array over n_bands consecutive groups (edges linspace(0, len, n_bands + 1), as the original
    T-axis functions); one value per entry when n_bands = len."""
    edges = np.linspace(0, len(v), n_bands + 1).astype(int)
    return np.array([v[edges[i]: max(edges[i + 1], edges[i] + 1)].mean() for i in range(n_bands)])


def _unit(f: np.ndarray) -> np.ndarray:
    """exp(i angle f), but 0 where f is 0 (angle(0) = 0 would pull a circular mean toward 0; e.g. the constant
    channels HY-Motion zeroes)."""
    a = np.abs(f)
    return np.where(a > 1e-12, f / np.maximum(a, 1e-12), 0)


def default_bands(shape, dims: str = "auto") -> int:
    """Bands of width 1: motion (B, T, C) -> T // 2 + 1 frequencies; xyz -> min(x, y, z) // 2 shells; else
    min(h, w) // 2 rings of the (h, w) plane."""
    if dims == "xyz":
        return min(shape[-3:]) // 2
    return shape[1] // 2 + 1 if len(shape) == 3 else min(shape[-2:]) // 2


def band_stats(x: np.ndarray, n_bands: int = None, dims: str = "auto"):
    """Raw per-band statistics of one latent: (mean power, mean phasor), each (n_bands,); the second is complex.

    dims "auto", by layout: (B, T, C) motion latent: 1D bands along T, DC included. (B, C, h, w) image or
    (B, C, T, h, w) video latent (the frames are folded into the channels, so they are averaged too): 2D radial
    bands, the zero frequency left out of the phasor (its phase is only a sign).
    dims "xyz": (B, C, x, y, z) volume (e.g. TRELLIS stage 1, 8 x 16^3): 3D rfftn over the last three axes, spherical
    shells of width 1, same conventions.
    """
    x = x.astype(np.float64)
    n_bands = n_bands or default_bands(x.shape, dims)
    if dims == "auto" and x.ndim == 3:
        f = np.fft.rfft(x, axis=1, norm="ortho")  # (B, T // 2 + 1, C)
        power, phasor = (np.abs(f) ** 2).mean(axis=(0, 2)), _unit(f).mean(axis=(0, 2))
        return _edge_mean(power, n_bands), _edge_mean(phasor.real, n_bands) + 1j * _edge_mean(phasor.imag, n_bands)
    if dims == "xyz":
        axes = (-3, -2, -1)
    else:
        axes = (-2, -1)
        if x.ndim == 5:
            x = x.reshape(x.shape[0], -1, *x.shape[-2:])
    f = np.fft.rfftn(x, axes=axes, norm="ortho")
    lead = tuple(range(f.ndim - len(axes)))  # batch and channel axes
    power = (np.abs(f) ** 2).mean(axis=lead)
    phasor = _unit(f).mean(axis=lead)
    sizes = x.shape[-len(axes):]
    band, valid = _radial_bins(sizes, n_bands)
    band_p, valid_p = _radial_bins(sizes, n_bands, skip_dc=True)
    return _band_mean(power, band, valid, n_bands), _band_mean(phasor, band_p, valid_p, n_bands)


def band_power_spectrum(x: np.ndarray, n_bands: int = None) -> np.ndarray:
    """log1p band power of a latent (see `band_stats`)."""
    return np.log1p(band_stats(x, n_bands)[0])


def band_phase_spectrum(x: np.ndarray, n_bands: int = None) -> np.ndarray:
    """Circular-mean band phase of a latent, in (-pi, pi] (see `band_stats`)."""
    return np.angle(band_stats(x, n_bands)[1])


def spectrum_from_latents(latent_dir: Path, n_bands: int = None, dims: str = "auto", key: str = None) -> dict:
    """Band power / phase of z_t at every step, averaged over the saved trajectories <latent_dir>/*.pt (each
    (steps + 1, B, C, [T,] h, w) or (steps + 1, B, T, C) for motion, z at every step incl. the final latent).

    The files act as extra batch entries: the raw band power is averaged over files (then log1p) and the phase is
    the circular mean over files, channels and bins. `key`: files that are dicts (TRELLIS: "ss_latents" = stage 1)
    hold the trajectory under this key. `dims`: see `band_stats`. Returns {"power", "phase"} (steps + 1, n_bands)
    and n_files.
    """
    files = sorted(Path(latent_dir).glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"no *.pt trajectories in {latent_dir}")
    power = phasor = None
    for k, f in enumerate(files):
        traj = torch.load(f, map_location="cpu")
        if key is not None:
            traj = traj[key]
        stats = [band_stats(x.float().numpy(), n_bands, dims) for x in traj]
        p, ph = np.stack([s[0] for s in stats]), np.stack([s[1] for s in stats])
        power = p if power is None else power + p
        phasor = ph if phasor is None else phasor + ph
        print(f"[{k + 1}/{len(files)}] {f.name}", flush=True)
    return {"power": np.log1p(power / len(files)), "phase": np.angle(phasor), "n_files": len(files)}


# --------------------------------------------------------------------------------------------------------- record

class SpectrumRecorder:
    """Records the band power / phase spectrum of z_t at every denoising step, from inside scheduler.step.

    Row i is z_i, the sample the model sees at step i (row 0 = the starting latent, which in inject mode is plain
    noise); the last row is the final latent z_0 the scheduler returns. The hook sits on the scheduler, so it also
    sees the jump of an injection, and it is the same for every model. Latents are the pipeline's own dtype (bf16
    for FLUX).
    """

    def __init__(self, model, n_bands: int = None):
        self.model, self.n_bands = model, n_bands
        self.sigma, self.power, self.phase = [], [], []

    def _add(self, sigma: float, z: torch.Tensor):
        x = self.model.to_grid(z.float()).cpu().numpy()
        self.sigma.append(sigma)
        self.power.append(band_power_spectrum(x, self.n_bands))
        self.phase.append(band_phase_spectrum(x, self.n_bands))

    @contextmanager
    def record(self):
        sch = self.model.scheduler
        prev, had_override = sch.step, "step" in vars(sch)

        def step(sch_self, model_output, timestep, sample, *args, **kwargs):
            if sch_self is not sch:
                return type(sch_self).step(sch_self, model_output, timestep, sample, *args, **kwargs)
            if sch.step_index is None:
                sch._init_step_index(timestep)
            i = sch.step_index
            self._add(float(sch.sigmas[i]), sample)
            out = prev(model_output, timestep, sample, *args, **kwargs)
            self._last = (float(sch.sigmas[i + 1]), out[0])
            return out

        sch.step = types.MethodType(step, sch)
        try:
            yield self
        finally:
            if had_override:
                sch.step = prev
            else:
                del sch.step
        self._add(*self._last)

    def arrays(self, inject_level=None) -> dict:
        return {"power": np.stack(self.power), "phase": np.stack(self.phase), "sigma": np.array(self.sigma),
                "inject_level": np.nan if inject_level is None else inject_level}


# ----------------------------------------------------------------------------------------------------------- plot

def plot_spectrum(npz_path: Path, png_path: Path, title: str = "") -> None:
    """Two heatmaps of z_t, saved as .png and .pdf: log1p band power, normalized so each column (step) sums to 1
    over the bands (left), and mean phase (right). x = diffusion step counting down to 0 (the final latent), y =
    frequency band (bottom = lowest). The phase is unwrapped along the step axis (starting from the wrapped value at
    the noise end), so it can leave (-pi, pi]; an absolute offset of 2 pi is meaningless, changes are what to read.
    Only the phase has a colorbar, bare."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(npz_path)
    power = d["power"] / d["power"].sum(axis=1, keepdims=True)  # each column (step) sums to 1 over the bands
    phase = np.unwrap(d["phase"], axis=0)  # continuous in the step: no jump when a band's phase crosses +-pi
    n = power.shape[0] - 1  # steps; rows are z_n (noise) ... z_0 (final)
    ticks = np.unique(np.linspace(0, n, 6).round().astype(int))

    with plt.rc_context({"font.family": "serif", "font.size": 11}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, constrained_layout=True)
        for ax, data in [(axes[0], power), (axes[1], phase)]:
            im = ax.imshow(data.T, origin="lower", aspect="auto", interpolation="nearest", cmap="magma",
                           extent=[-0.5, n + 0.5, 0, data.shape[1]])
            ax.set_xticks(ticks, [str(n - i) for i in ticks])
            ax.set_yticks([])
            ax.set_xlabel("Diffusion step", fontsize=16)
            if ax is axes[1]:
                fig.colorbar(im, ax=ax, pad=0.02).set_ticks([])
        axes[0].set_ylabel("Frequency band")
        if title:
            fig.suptitle(title)
        fig.savefig(png_path, dpi=150)
        fig.savefig(Path(png_path).with_suffix(".pdf"))  # vector axes / text, heatmap embedded as an image
        plt.close(fig)


# Stand-ins for constants of the paper's plotting code (not defined where `plot_spectral_heatmap` came from):
FREQ_BANDS = 32
ACM_COLUMN_WIDTH = 3.33  # inches, acmart single column
SIGGRAPH_RC = {"font.family": "serif", "font.size": 8, "axes.labelsize": 9, "axes.linewidth": 0.5,
               "xtick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42}


def plot_spectral_heatmap(spectral_log: dict, n_bands: int = FREQ_BANDS,
                          cmap: str = "magma", save_path: str = None,
                          width: float = ACM_COLUMN_WIDTH, height: float = None,
                          gamma: float = 0.6, show: bool = True):
    """Single square heatmap of {timestep: [band arrays]} (the arrays of a timestep are averaged), T on the left,
    0 on the right, PowerNorm(gamma) colours, bare colorbar. As given, apart from the imports moved inside."""
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    timesteps = sorted(spectral_log.keys(), reverse=True)   # T -> 0
    matrix    = np.stack(
        [np.stack(spectral_log[t]).mean(axis=0) for t in timesteps],
        axis=1
    )  # shape: (n_bands, n_timesteps)
    n_bands = matrix.shape[0]
    height  = height if height is not None else width

    with plt.rc_context(SIGGRAPH_RC):
        fig, ax = plt.subplots(figsize=(width, height))
        ax.set_box_aspect(1)   # square plot area regardless of colorbar
        im = ax.imshow(
            matrix,
            aspect="auto",
            origin="lower",
            cmap=cmap,
            norm=mcolors.PowerNorm(gamma=gamma),
            interpolation="nearest",
            rasterized=True,   # keep the PDF light; axes/text stay vector
        )

        ax.set_xlabel(r"Diffusion timestep $t$")
        ax.set_ylabel("Frequency band")

        n_xticks = min(6, len(timesteps))
        xt_idx   = np.linspace(0, len(timesteps) - 1, n_xticks, dtype=int)
        ax.set_xticks(xt_idx)
        ax.set_xticklabels([str(timesteps[i]) for i in xt_idx])

        ax.set_yticks([])

        cax  = ax.inset_axes([1.03, 0.0, 0.04, 1.0])   # same height as the plot
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Band power")
        cbar.outline.set_linewidth(0.5)
        cbar.set_ticks([])

        fig.tight_layout(pad=0.2)
        if save_path:
            fig.savefig(save_path, bbox_inches="tight", dpi=300)
        if show:
            plt.show()
        else:
            plt.close(fig)
    return fig


# ------------------------------------------------------------------------------------------------ model integration

def add_spectrum_args(parser):
    parser.add_argument("--spectrum", action="store_true",
                        help="Record the band power / phase spectrum of z_t at every denoising step; saves "
                             "<out_dir>/spectrum/<name>.npz and a heatmap .png/.pdf")
    parser.add_argument("--spectrum_bands", type=int, default=None,
                        help="Radial bands of --spectrum. Default: bins of width 1, min(h, w) / 2 bands (64 for "
                             "FLUX.1 at 1024 px, 30 for Wan2.2 at 480x832)")


def with_spectrum(cls):
    """Class decorator for a `Model`: `--spectrum` records z_t's spectrum during `generate`; `after_save` (called by
    common.main after each saved output) writes the files. The class's add_args must call `add_spectrum_args`."""
    generate = cls.generate

    def gen(self, prompt, start):
        if not self.args.spectrum:
            return generate(self, prompt, start)
        rec = SpectrumRecorder(self, self.args.spectrum_bands)
        with rec.record():
            out = generate(self, prompt, start)
        self._spectrum = rec
        return out

    def after_save(self, out_dir, name):
        if not self.args.spectrum:
            return
        d = Path(out_dir) / "spectrum"
        d.mkdir(exist_ok=True)
        stem = Path(name).stem
        np.savez(d / f"{stem}.npz", **self._spectrum.arrays(self.inject_level))
        try:
            plot_spectrum(d / f"{stem}.npz", d / f"{stem}.png", title=f"{self.name}  {stem}")
        except ImportError:
            print("matplotlib is not installed here; plot later with --replot_spectrum <npz ...>", flush=True)

    cls.generate, cls.after_save = gen, after_save
    return cls


def offline_cli() -> bool:
    """Handle the model-free flags; True if one ran (the caller then exits):
    --spectrum_from_latents DIR [--spectrum_out OUT] [--spectrum_dims xyz] [--spectrum_key K] [--spectrum_bands N]
                                                      mean spectrum of DIR/*.pt -> OUT/mean_spectrum.{npz,png,pdf}
                                                      (default OUT: outputs/<run>_spectrum for DIR = outputs/<run>/latents)
    --replot_spectrum npz ...                         re-draw saved heatmaps (needs matplotlib)
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--replot_spectrum", nargs="+", type=Path, default=None)
    pre.add_argument("--spectrum_from_latents", type=Path, default=None, metavar="DIR")
    pre.add_argument("--spectrum_out", type=Path, default=None)
    pre.add_argument("--spectrum_dims", choices=["auto", "xyz"], default="auto",
                     help="xyz: 3D FFT over the last three axes of a (B, C, x, y, z) volume (TRELLIS stage 1)")
    pre.add_argument("--spectrum_key", default=None, help="Key of the trajectory in dict files (TRELLIS: ss_latents)")
    pre.add_argument("--spectrum_bands", type=int, default=None, help="Bands (default: width-1 bins, see band_stats)")
    a = pre.parse_known_args()[0]
    if a.replot_spectrum:
        for f in a.replot_spectrum:
            plot_spectrum(f, f.with_suffix(".png"))
            print(f"-> {f.with_suffix('.png')}")
        return True
    if a.spectrum_from_latents:
        src = a.spectrum_from_latents
        out = a.spectrum_out or Path("outputs") / f"{src.resolve().parent.name}_spectrum"
        out.mkdir(parents=True, exist_ok=True)
        res = spectrum_from_latents(src, n_bands=a.spectrum_bands, dims=a.spectrum_dims, key=a.spectrum_key)
        np.savez(out / "mean_spectrum.npz", **res)
        plot_spectrum(out / "mean_spectrum.npz", out / "mean_spectrum.png")
        print(f"mean over {res['n_files']} trajectories -> {out / 'mean_spectrum.png'}")
        return True
    return False


if __name__ == "__main__":  # python advanced_baselines/spectrum.py --spectrum_from_latents DIR  (e.g. outputs/hym/latents)
    if not offline_cli():
        sys.exit(__doc__)
