"""Turn a GLB / OBJ mesh into a structure reference for advanced_baselines/run_trellis.py.

The mesh is centred, scaled so its longest side fills the unit cube, voxelized (surface) on TRELLIS's 64^3 grid and
encoded with TRELLIS's sparse-structure VAE encoder. Writes <out_dir>/<id:04d>.pt. Only stage 1 (structure) is filled
in; the stage-2 features are zeros, so use the reference with --chroma_direct.

Needs the `trellis` conda env. The encoder weights are downloaded on first use.

Usage:
    python advanced_baselines/mesh_to_ref.py my_object.glb --out_dir outputs/mesh_refs/my_object
    python advanced_baselines/mesh_to_ref.py my_object.obj --out_dir ... --up z     # mesh whose up axis is z
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh


def voxelize(path: Path, up: str) -> np.ndarray:
    """Occupied voxels (M, 3) of the mesh surface on the 64^3 grid, in TRELLIS's z-up frame."""
    mesh = trimesh.load(path, force="scene").to_geometry()  # node transforms applied, parts merged
    v = np.asarray(mesh.vertices, dtype=np.float64)
    if up == "y":  # GLB convention; undoes the rotation TRELLIS applies when it exports a GLB
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    lo, hi = v.min(0), v.max(0)
    v = np.clip((v - (lo + hi) / 2) / (hi - lo).max(), -0.5 + 1e-6, 0.5 - 1e-6)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(np.asarray(mesh.faces)))
    grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        m, voxel_size=1 / 64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
    c = np.array([vx.grid_index for vx in grid.get_voxels()], dtype=np.int64)
    return c[((c >= 0) & (c < 64)).all(1)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mesh", type=Path, help=".glb / .obj / .ply / .stl")
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--id", type=int, default=0, help="Reference index: the file is <out_dir>/<id:04d>.pt")
    p.add_argument("--up", choices=["y", "z"], default="y", help="The mesh's up axis (GLB and most OBJ: y)")
    p.add_argument("--trellis_root", type=Path, default=Path("~/TRELLIS"))
    p.add_argument("--encoder", default="microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16")
    args = p.parse_args()

    c = torch.from_numpy(voxelize(args.mesh, args.up))
    sys.path.insert(0, str(args.trellis_root.expanduser().resolve()))
    import trellis.models as models
    encoder = models.from_pretrained(args.encoder).eval().cuda()
    occ = torch.zeros(1, 1, 64, 64, 64)
    occ[0, 0, c[:, 0], c[:, 1], c[:, 2]] = 1
    with torch.no_grad():
        z = encoder(occ.cuda(), sample_posterior=False).float().cpu()  # (1, 8, 16, 16, 16)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.id:04d}.pt"
    coords = torch.cat([torch.zeros(len(c), 1, dtype=torch.long), c], 1).int()
    torch.save({"ss_latents": z[None], "slat_coords": coords, "slat_feats": torch.zeros(1, len(c), 8)}, out)
    print(f"{args.mesh}: {len(c)} voxels -> {out}")


if __name__ == "__main__":
    main()
