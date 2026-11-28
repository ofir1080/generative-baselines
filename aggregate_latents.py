"""Stack paired latent trajectories of X and X_ref_phase into one array per model.

Writes outputs/aggregated/<model>/<name>.npy, one file per sample, of shape [2, T, ...]
(index 0: 0 = X, 1 = X_ref_phase),
with the batch dim (size 1) of each file squeezed. Pairs are matched by file name (a trailing
_lam1 in ref_phase names is ignored) and sorted. TRELLIS gets one folder per stage
(<model>_s1/, <model>_s2/), s2 densified to a 64^3 grid. bfloat16 is stored as float32.

    python aggregate_latents.py                    # every model with a *_ref_phase run
    python aggregate_latents.py --models flux sdxl
"""
import argparse
import re
from pathlib import Path

import numpy as np
import torch

from latent_amp_phase_change import list_latents, load_latent


def key(p: Path) -> str:
    return re.sub(r"_lam1$", "", p.stem)


def to_np(x: torch.Tensor) -> np.ndarray:
    if x.dtype == torch.bfloat16:
        x = x.float()
    x = x.squeeze(1) if x.ndim > 1 and x.shape[1] == 1 else x
    return x.numpy()


def pairs(root: Path, model: str):
    """-> list of (out_name, ref_dir_name, stage)."""
    out = []
    for stage in ("s1", "s2"):
        if (root / f"{model}_ref_phase_{stage}" / "latents").is_dir():
            out.append((f"{model}_{stage}", f"{model}_ref_phase_{stage}", stage))
    if (root / f"{model}_ref_phase" / "latents").is_dir():
        out.append((model, f"{model}_ref_phase", "s1"))
    return out


def aggregate(root: Path, model: str, ref_name: str, stage: str, out_path: Path):
    base = {key(p): p for p in list_latents(root / model / "latents")}
    ref = {key(p): p for p in list_latents(root / ref_name / "latents")}
    names = sorted(base.keys() & ref.keys())
    if not names:
        print(f"{model} vs {ref_name}: no common file names, skipped")
        return
    out_path.mkdir(parents=True, exist_ok=True)
    for n in names:
        xb, xr = (to_np(load_latent(p, stage)) for p in (base[n], ref[n]))
        if xb.shape != xr.shape:
            raise SystemExit(f"{n}: shape {xb.shape} in {model} vs {xr.shape} in {ref_name}")
        x = np.stack([xb, xr])
        np.save(out_path / f"{n}.npy", x)
    print(f"{out_path}/: {len(names)} files of {x.shape} {x.dtype}  ("
          f"skipped {len(base) - len(names)} only in {model}, {len(ref) - len(names)} only in {ref_name})",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--out_dir", type=Path, default=None, help="default: <root>/aggregated")
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()
    out_dir = args.out_dir or args.root / "aggregated"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = args.models or sorted(
        d.name for d in args.root.iterdir()
        if "ref_phase" not in d.name and (d / "latents").is_dir() and pairs(args.root, d.name))
    for m in models:
        for out_name, ref_name, stage in pairs(args.root, m):
            aggregate(args.root, m, ref_name, stage, out_dir / out_name)


if __name__ == "__main__":
    main()
