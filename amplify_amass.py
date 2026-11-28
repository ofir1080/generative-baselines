"""Amplify the motion of an AMASS sequence.

Amplifies the body pose ("pose_body": 21 joints, no global orientation, so
root_orient is left untouched). For each joint, take the rotation
relative to a reference pose, scale its angle by --alpha, and compose it back:

    R_new(t) = R_ref * exp(alpha * log(R_ref^-1 * R(t)))

alpha=1 leaves the motion unchanged, alpha>1 exaggerates it, 0<alpha<1 damps it.
The reference is either the first frame or the mean rotation of each joint
over the sequence (--reference). Root translation is scaled around the same
reference only with --amplify_translation. If "poses" is present, its body
part (poses[:, 3:66]) is updated to match. All other fields are copied as-is.

Runs on every .npz under input_dir (recursively), skipping files without
pose_body (SMPL+H *_poses.npz, *_stagei.npz, shape.npz). For each alpha, results go to
<output_dir>/alpha_<alpha>/, keeping the input's relative paths.

Usage:
    python amplify_amass.py ~/datasets/AMASS/extracted/ACCAD --alpha 0.5 1.5 2
    python amplify_amass.py in_dir -o out_dir --alpha 2 --reference mean --amplify_translation
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm


def amplify_amass(input_path, output_path, alpha=2.0, reference="first", amplify_translation=False):
    data = np.load(input_path, allow_pickle=True)
    if "pose_body" not in data.files:
        print(f"Skipping {input_path}: no 'pose_body' field (only SMPL-X *_stageii.npz files have it)")
        return
        raise ValueError(f"{input_path} has no 'pose_body' field (only SMPL-X *_stageii.npz files have it)")

    pose_body = data["pose_body"].astype(np.float64)  # (T, 63): 21 body joints, no global orientation
    trans = data["trans"].astype(np.float64)
    T, D = pose_body.shape
    J = D // 3
    rotvecs = pose_body.reshape(T, J, 3)

    amplified = rotvecs.copy()
    for j in range(J):
        R_t = R.from_rotvec(rotvecs[:, j])
        R_ref = R_t[0] if reference == "first" else R_t.mean()
        relative = (R_ref.inv() * R_t).as_rotvec()
        amplified[:, j] = (R_ref * R.from_rotvec(alpha * relative)).as_rotvec()
    amplified = amplified.reshape(T, D)

    if amplify_translation:
        trans_ref = trans[0] if reference == "first" else trans.mean(axis=0)
        trans_out = trans_ref + alpha * (trans - trans_ref)
    else:
        trans_out = trans

    output = {key: data[key] for key in data.files}
    output["pose_body"] = amplified.astype(data["pose_body"].dtype)
    output["trans"] = trans_out.astype(data["trans"].dtype)
    # Keep the full `poses` vector consistent: its body part is poses[:, 3:66] == pose_body
    if "poses" in data.files and np.allclose(data["poses"][:, 3:3 + D], data["pose_body"]):
        poses = data["poses"].copy()
        poses[:, 3:3 + D] = output["pose_body"]
        output["poses"] = poses
    np.savez_compressed(output_path, **output)
    return output["pose_body"], output["trans"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input_dir", default=Path("outputs/kimodo_benchmark_seed42"), type=Path, help="Directory with AMASS .npz sequences (searched recursively)")
    parser.add_argument("-o", "--output_dir", type=Path, default=Path("outputs/motion_exaggeration_bl"),
                        help="Output root; each alpha gets its own alpha_<alpha>/ subdir")
    parser.add_argument("--alpha", type=float, nargs="+", default=[2.0], help="One or more amplification factors")
    parser.add_argument("--reference", choices=["first", "mean"], default="first",
                        help="Pose to amplify around: first frame or per-joint mean rotation")
    parser.add_argument("--amplify_translation", action="store_true", help="Also scale root translation")
    args = parser.parse_args()

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    files = sorted(input_dir.rglob("*.npz"))
    print(f"Found {len(files)} .npz files in {input_dir}")

    skipped = []
    for path in tqdm(files):
        for alpha in args.alpha:
            out = output_dir / f"alpha_{alpha:g}" / path.relative_to(input_dir)
            out.parent.mkdir(parents=True, exist_ok=True)
            try:
                amplify_amass(path, out, alpha, args.reference, args.amplify_translation)
            except Exception as e:
                skipped.append((path, e))
                break  # same failure for every alpha

    print(f"Wrote {len(files) - len(skipped)} sequences x {len(args.alpha)} alphas to {output_dir}")
    if skipped:
        print(f"Skipped {len(skipped)} files, e.g. {skipped[0][0].name}: {skipped[0][1]}")


if __name__ == "__main__":
    main()
