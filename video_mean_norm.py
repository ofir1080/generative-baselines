"""Mean L2 norm of the videos in a folder.

A video is either a video file (.mp4, .avi, .mov, .mkv, .webm) or a subfolder of
frame images (DAVIS layout: JPEGImages/480p/<video>/00000.jpg ...).

Each video is read as RGB with values in [0, 1] and flattened to one vector;
its norm is sqrt(sum of squared values). The norm grows with the number of
frames and pixels, so the per-value RMS (norm / sqrt(number of values)) is printed too.

With --frames, only the first N frames are used (videos with fewer are skipped).
With --size H W, frames are center-cropped to that aspect and resized, so videos
of different sizes are comparable.

Usage:
    python video_mean_norm.py --video_dir outputs/wan22
    python video_mean_norm.py --video_dir ../datasets/DAVIS/DAVIS/JPEGImages/480p --frames 32 --size 480 832
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def read_frames(path: Path, max_frames):
    """Video file or frame folder -> list of RGB uint8 frames."""
    frames = []
    if path.is_dir():
        for p in sorted(q for q in path.iterdir() if q.suffix.lower() in IMAGE_EXTS):
            if max_frames is not None and len(frames) == max_frames:
                break
            frames.append(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
    else:
        cap = cv2.VideoCapture(str(path))
        while max_frames is None or len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
    return frames


def crop_resize(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    """Center-crop to width:height aspect, then resize to (height, width)."""
    h, w = frame.shape[:2]
    cw, ch = min(w, round(h * width / height)), min(h, round(w * height / width))
    left, top = (w - cw) // 2, (h - ch) // 2
    return cv2.resize(frame[top : top + ch, left : left + cw], (width, height), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_dir", type=Path, default=Path("outputs/wan22"))
    parser.add_argument("--frames", type=int, default=None, help="Optional: use only the first N frames")
    parser.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), default=None,
                        help="Optional: center-crop and resize frames to H x W")
    args = parser.parse_args()

    paths = sorted(
        p for p in args.video_dir.iterdir()
        if p.suffix.lower() in VIDEO_EXTS or (p.is_dir() and any(q.suffix.lower() in IMAGE_EXTS for q in p.iterdir()))
    )
    if not paths:
        raise FileNotFoundError(f"No videos in {args.video_dir}")

    norms, rms = [], []
    for p in paths:
        frames = read_frames(p, args.frames)
        if not frames or (args.frames is not None and len(frames) < args.frames):
            continue
        if args.size is not None:
            frames = [crop_resize(f, *args.size) for f in frames]
        x = np.stack(frames).astype(np.float64) / 255.0  # (T, H, W, 3)
        n = np.linalg.norm(x)
        norms.append(n)
        rms.append(n / np.sqrt(x.size))
    if not norms:
        raise ValueError(f"No usable videos in {args.video_dir}")
    norms, rms = np.array(norms), np.array(rms)

    extra = (f", first {args.frames} frames" if args.frames else "") + (
        f", resized to {args.size[0]}x{args.size[1]}" if args.size else "")
    print(f"{len(paths)} videos in {args.video_dir}, {len(norms)} used{extra}")
    print(f"L2 norm:       mean {norms.mean():.4f}  std {norms.std():.4f}  min {norms.min():.4f}  max {norms.max():.4f}")
    print(f"per-value RMS: mean {rms.mean():.4f}  std {rms.std():.4f}  min {rms.min():.4f}  max {rms.max():.4f}")


if __name__ == "__main__":
    main()
