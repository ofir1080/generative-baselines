"""Mean L2 norm of the 3D meshes (.glb) under a folder (searched recursively).

Each mesh is its vertex positions (all sub-meshes of the file, with their scene transforms
applied), flattened to one vector of 3 * V numbers; its norm is sqrt(sum of squared values).
The norm grows with the vertex count, which depends on mesh resolution and simplification,
so the per-value RMS (norm / sqrt(number of values)) is printed too and is the comparable one.

With --normalize, each mesh is first centered on its bounding box and scaled so its longest
side is 1 (the [-0.5, 0.5] cube TRELLIS works in), so meshes from sources with different
units are comparable. Without it, positions are used as stored.

Needs trimesh (installed in the trellis env).

Usage:
    python 3d_mean_norm.py --mesh_dir outputs/trellis
    python 3d_mean_norm.py --mesh_dir outputs/trellis_ref_phase_s1 --normalize
"""

import argparse
from pathlib import Path

import numpy as np
import trimesh


def load_vertices(path: Path) -> np.ndarray:
    """All vertex positions in the file, in world coordinates -> (V, 3)."""
    loaded = trimesh.load(path, force="scene")
    meshes = loaded.dump()  # one Trimesh per scene node, transforms applied
    meshes = [m for m in meshes if isinstance(m, trimesh.Trimesh) and len(m.vertices)]
    if not meshes:
        raise ValueError("no mesh geometry")
    return np.concatenate([np.asarray(m.vertices, dtype=np.float64) for m in meshes])


def normalize(v: np.ndarray) -> np.ndarray:
    """Center on the bounding box and scale the longest side to 1."""
    lo, hi = v.min(0), v.max(0)
    return (v - (lo + hi) / 2) / (hi - lo).max()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh_dir", type=Path, default="outputs/trellis")
    parser.add_argument("--normalize", action="store_true", help="Fit each mesh into the unit cube first")
    args = parser.parse_args()

    paths = sorted(args.mesh_dir.rglob("*.glb"))
    if not paths:
        raise FileNotFoundError(f"No .glb files under {args.mesh_dir}")

    norms, rms, counts = [], [], []
    for p in paths:
        try:
            v = load_vertices(p)
        except Exception as e:
            print(f"skipped {p}: {e}")
            continue
        if args.normalize:
            v = normalize(v)
        n = np.linalg.norm(v)
        norms.append(n)
        rms.append(n / np.sqrt(v.size))
        counts.append(len(v))
    if not norms:
        raise SystemExit("no readable meshes")
    norms, rms, counts = np.array(norms), np.array(rms), np.array(counts)

    print(f"{len(norms)} meshes under {args.mesh_dir}" + (", normalized to the unit cube" if args.normalize else ""))
    print(f"vertices:      mean {counts.mean():.0f}  min {counts.min()}  max {counts.max()}")
    print(f"L2 norm:       mean {norms.mean():.4f}  std {norms.std():.4f}  min {norms.min():.4f}  max {norms.max():.4f}")
    print(f"per-value RMS: mean {rms.mean():.4f}  std {rms.std():.4f}  min {rms.min():.4f}  max {rms.max():.4f}")


if __name__ == "__main__":
    main()
