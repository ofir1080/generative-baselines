"""Mean L2 norm of the motion sequences (.npz) under a folder (searched recursively).

Reads AMASS files and HY-Motion outputs (run_hym.py / run_hyml.py, e.g. outputs/hym), which both
store SMPL-H `poses`. Each sequence is its body-joint rotations (axis-angle, toes dropped: 57
numbers per frame, same features as amass_amp_phase_variation.py), flattened to one vector; its
norm is sqrt(sum of squared values). The norm grows with sequence length, so the per-value RMS
(norm / sqrt(number of values)) is printed too.

Kimodo outputs come in two formats, both mapped to the same 57 features: AMASS exports
(`pose_body`, 21 body joints in axis-angle, e.g. outputs/kimodo/amass_*.npz) and native files
(`local_rot_mats`, 22 SMPL joints incl. root, e.g. outputs/kimodo_ref_phase), whose body-joint
rotations are converted to axis-angle.

MDM outputs (run_mdm.py, e.g. outputs/mdm) store `hml_vec`, the HumanML3D vector; its 21 body-joint
rotations (6D) are converted to the same 57 axis-angle features. They are relative to HumanML3D's rest
pose, not SMPL's, so compare MDM runs with each other rather than with AMASS.

Files with none of these (older motex) fall back to `global_rot_mats` in the full-sequence mode.
Every rotation matrix has norm sqrt(3), so that norm depends only on the sequence length.

By default the full sequence is used at its native frame rate. With --fps and
--frames, it is resampled and only the middle window is used (as in the FFT
script), so all sequences have the same length.

Skips files that can't be read or have no poses (e.g. *_stagei.npz, or the
amp_phase_change.npz that latent_amp_phase_change.py writes into outputs/hym).

Usage:
    python motion_mean_norm.py --data_dir outputs/hym
    python motion_mean_norm.py --data_dir outputs/hym_ref_phase --fps 30 --frames 64
    python motion_mean_norm.py --data_dir outputs/kimodo
    python motion_mean_norm.py --data_dir outputs/kimodo_ref_phase
    python motion_mean_norm.py --data_dir ~/datasets/AMASS/extracted
    python motion_mean_norm.py --data_dir ~/datasets/AMASS/extracted --fps 30 --frames 64
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from amass_amp_phase_variation import BODY_CHANNELS, TOES, load_body_pose

BODY_JOINTS = [j for j in range(21) if j not in TOES]  # body joints (root excluded), toes dropped


HML_ROT = slice(4 + 21 * 3, 4 + 21 * 3 + 21 * 6)  # HumanML3D vector: root(4), joint positions(63), rotations(126), ...


def hml_vec_to_axis_angle(hml_vec: np.ndarray) -> np.ndarray:
    """Unnormalized HumanML3D vectors (T, 263), as run_mdm.py saves them -> body-joint axis-angle,
    toes dropped (T, 57). The 21 body-joint rotations (SMPL joints 1..21, relative to their parents)
    are stored in 6D; this is HumanML3D's cont6d_to_matrix (Gram-Schmidt, columns x, y, z). They are
    relative to HumanML3D's rest pose, not SMPL's, so compare MDM runs with each other."""
    six = hml_vec[:, HML_ROT].reshape(len(hml_vec), 21, 6)[:, BODY_JOINTS].astype(np.float64)
    x = six[..., :3] / np.linalg.norm(six[..., :3], axis=-1, keepdims=True)
    z = np.cross(x, six[..., 3:])
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    y = np.cross(z, x)
    mats = np.stack([x, y, z], axis=-1)  # (T, 19, 3, 3), columns x, y, z
    return Rotation.from_matrix(mats.reshape(-1, 3, 3)).as_rotvec().reshape(len(hml_vec), 57)


def load_full(path: Path):
    """Full sequence at native frame rate, or None if unusable.

    Body-joint axis-angle, toes dropped -> (T, 57), from `poses` (AMASS, HY-Motion), `pose_body`
    (Kimodo AMASS export) or `local_rot_mats` (native Kimodo). Otherwise (older motex):
    `global_rot_mats` -> (T, 22, 3, 3).
    """
    try:
        d = np.load(path, allow_pickle=True)
        if "poses" in d.files:
            return d["poses"][:, BODY_CHANNELS].astype(np.float64)
        if "pose_body" in d.files:
            return d["pose_body"].reshape(len(d["pose_body"]), 21, 3)[:, BODY_JOINTS].reshape(-1, 57).astype(np.float64)
        if "hml_vec" in d.files:
            return hml_vec_to_axis_angle(d["hml_vec"])
        if "local_rot_mats" in d.files:
            mats = d["local_rot_mats"][:, 1:][:, BODY_JOINTS].astype(np.float64)  # drop root
            return Rotation.from_matrix(mats.reshape(-1, 3, 3)).as_rotvec().reshape(len(mats), 57)
        if "global_rot_mats" in d.files:
            return d["global_rot_mats"].astype(np.float64)
        return None
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default='outputs/motex_benchmark_v1')
    parser.add_argument("--fps", type=float, default=None, help="Resample to this rate (needs --frames)")
    parser.add_argument("--frames", type=int, default=None, help="Use only the middle window of this length")
    args = parser.parse_args()
    if (args.fps is None) != (args.frames is None):
        parser.error("--fps and --frames go together")

    paths = sorted(args.data_dir.rglob("*.npz"))
    norms, rms, per_frame = [], [], set()
    for p in paths:
        x = load_full(p) if args.frames is None else load_body_pose(p, args.fps, args.frames)
        if x is None or len(x) == 0:
            continue
        n = np.linalg.norm(x)
        norms.append(n)
        rms.append(n / np.sqrt(x.size))
        per_frame.add(x.size // len(x))
    if not norms:
        raise FileNotFoundError(f"No usable motion .npz files under {args.data_dir}")
    norms, rms = np.array(norms), np.array(rms)

    how = "full sequences" if args.frames is None else f"middle {args.frames} frames at {args.fps:g} fps"
    sizes = "/".join(str(s) for s in sorted(per_frame))
    print(f"{len(paths)} files, {len(norms)} used ({how}), {sizes} values per frame")
    print(f"L2 norm:       mean {norms.mean():.4f}  std {norms.std():.4f}  min {norms.min():.4f}  max {norms.max():.4f}")
    print(f"per-value RMS: mean {rms.mean():.4f}  std {rms.std():.4f}  min {rms.min():.4f}  max {rms.max():.4f}")


if __name__ == "__main__":
    main()
