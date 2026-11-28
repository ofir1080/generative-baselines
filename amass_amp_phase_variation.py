"""How much do FFT amplitude and phase vary across AMASS motion sequences?

Same measure as amp_phase_variation.py, but over time instead of image pixels.

For each sequence: take the body-joint rotations (axis-angle), dropping the two
toe joints (SMPL joints 10, 11), which are all-zero in ~70% of AMASS fits; that
leaves 19 joints = 57 numbers per frame. Resample to --fps, take a --frames-long window from the middle, and run
an FFT over time per channel. That gives two vectors over all frequencies F
(frames x 57 channels): log-amplitude and phase. Stacking them gives an
(N sequences x F) matrix for each.

Variation ratio = (mean over F of the variance across sequences) / (variance of all values)
    0: every sequence has the same vector
    1: the values vary across sequences as much as they vary at all

Skips files that can't be read, have no poses (e.g. *_stagei.npz), or are too short.

Usage:
    python amass_amp_phase_variation.py --data_dir ~/datasets/AMASS/extracted
"""

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from amp_phase_variation import report

# Body joints are poses[:, 3:66] (21 joints x 3) in both SMPL+H (156-dim) and SMPL-X (165-dim) files.
# Drop body joints 9 and 10 of those 21 (= SMPL joints 10, 11: the toes), often fixed at zero.
TOES = [9, 10]
BODY_CHANNELS = [3 + 3 * j + a for j in range(21) if j not in TOES for a in range(3)]


def load_body_pose(path: Path, fps: float, frames: int):
    """Body pose (no toes) resampled to `fps`, middle `frames` frames -> (frames, 57), or None if unusable."""
    try:
        d = np.load(path, allow_pickle=True)
        if "poses" not in d.files:
            return None
        rate = float(d["mocap_frame_rate"] if "mocap_frame_rate" in d.files else d["mocap_framerate"])
        poses = d["poses"]
    except Exception:
        return None
    body = poses[:, BODY_CHANNELS].astype(np.float64)
    idx = np.round(np.arange(0, len(body), rate / fps)).astype(int)  # nearest-frame resampling
    body = body[idx[idx < len(body)]]
    if len(body) < frames:
        return None
    start = (len(body) - frames) // 2
    return body[start : start + frames]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path.home() / "datasets/AMASS/extracted")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--frames", type=int, default=64, help="Window length after resampling")
    args = parser.parse_args()

    paths = sorted(args.data_dir.rglob("*.npz"))
    amps, phases = [], []
    for p in tqdm(paths):
        x = load_body_pose(p, args.fps, args.frames)
        if x is None:
            continue
        f = np.fft.fft(x, axis=0, norm="ortho").flatten()  # FFT over time, per channel
        amps.append(np.abs(f) + 1e-8)
        phases.append(np.angle(f))
    amps, phases = np.stack(amps), np.stack(phases)  # (N, F)

    print(f"{len(paths)} files, {len(amps)} usable sequences, F = {amps.shape[1]} frequencies "
          f"({args.frames} frames at {args.fps:g} fps x {len(BODY_CHANNELS)} channels)\n")
    print(f"{'':10s} {'var across':>12s} {'var total':>12s} {'ratio':>10s}")
    report("amplitude", amps)
    report("phase", phases)


if __name__ == "__main__":
    main()
