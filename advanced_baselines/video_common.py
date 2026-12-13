"""Shared parts of the video adapters (run_wan22.py, run_ltx25.py) on top of common.py.

Grids are the unpacked video latents (B, C, T', H', W'). The phase FFTs run over --phase_dims of that grid:
    thw  3D FFT over (T', H', W') (default): the reference's layout and its motion
    hw   2D FFT over (H', W'), per channel and latent frame: as the image models, frame by frame
    t    1D FFT over T', per channel and latent position: the reference's timing only
References and outputs are .mp4 files; a reference is read at the run's size (centre crop to the aspect ratio) and
its first --num_frames frames. --chroma_direct takes the gray copy of the whole decoded video.
"""

import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from common import ROOT, Model

PHASE_DIMS = {"thw": (-3, -2, -1), "hw": (-2, -1), "t": (-3,)}
DAVIS_PROMPTS = ROOT / "davis-2017-obj1-val.txt"


def save_video(frames: np.ndarray, path: Path, fps: int) -> None:
    """frames: (T, H, W, 3) float in [0, 1] -> .mp4 (H.264, yuv420p: plays in VS Code / browsers; cv2's mp4v does not)."""
    t, h, w, _ = frames.shape
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in (frames * 255).round().clip(0, 255).astype(np.uint8):
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def load_video(path: Path, num_frames: int, height: int, width: int) -> list:
    """First `num_frames` frames, centre-cropped to the width:height aspect -> list of PIL images."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < num_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < num_frames:
        raise ValueError(f"{path} has {len(frames)} frames, need {num_frames}")
    out = []
    for f in frames:
        h, w = f.shape[:2]
        cw, ch = min(w, round(h * width / height)), min(h, round(w * height / width))
        left, top = (w - cw) // 2, (h - ch) // 2
        out.append(Image.fromarray(f[top: top + ch, left: left + cw]))
    return out


def add_video_args(parser, num_frames: int, fps: float, offload=("model", "sequential", "none")):
    parser.add_argument("--num_frames", type=int, default=num_frames, help=f"Frames (default {num_frames})")
    parser.add_argument("--fps", type=float, default=fps, help=f"Frame rate of the saved .mp4 (default {fps:g})")
    parser.add_argument("--phase_dims", choices=list(PHASE_DIMS), default="thw",
                        help="Latent axes of the phase FFT: thw = 3D (default), hw = 2D per frame, t = time only")
    parser.add_argument("--offload", choices=list(offload), default="model",
                        help="model: move whole components to the GPU when used; sequential: lowest memory, very "
                             "slow; none: everything on the GPU" + ("; group: stream transformer blocks to the GPU"
                                                                     if "group" in offload else ""))


class VideoModel(Model):
    """A text-to-video model: .mp4 references and outputs, FFT axes from --phase_dims."""

    ref_ext = out_ext = ".mp4"
    prompts = DAVIS_PROMPTS

    def __init__(self, args, device):
        super().__init__(args, device)
        self.fft_dims = PHASE_DIMS[args.phase_dims]
        self.extra_metadata = {"phase_dims": args.phase_dims, "num_frames": args.num_frames, "fps": args.fps,
                               "height": args.height, "width": args.width}

    @classmethod
    def tag_suffix(cls, args):
        return f"_{args.phase_dims}"

    def load_reference(self, path):  # (1, 3, T, H, W) in [-1, 1]
        frames = load_video(path, self.args.num_frames, self.args.height, self.args.width)
        return self.pipe.video_processor.preprocess_video(frames, height=self.args.height, width=self.args.width)

    def save(self, output, path):  # output: (T, H, W, 3) in [0, 1]
        save_video(output, path, round(self.args.fps))

    def _offload(self, pipe):
        mode = self.args.offload
        if mode == "model":
            pipe.enable_model_cpu_offload(device=self.device)
        elif mode == "group":
            pipe.enable_group_offload(onload_device=self.device, offload_type="leaf_level", use_stream=True)
        elif mode == "sequential":
            pipe.enable_sequential_cpu_offload(device=self.device)
        else:
            pipe.to(self.device)
        pipe.set_progress_bar_config(disable=True)

    @property
    def exec_device(self):
        return self.pipe._execution_device  # where offloaded components run


def check_frames(args, temporal: int, spatial: int):
    if (args.num_frames - 1) % temporal:
        raise SystemExit(f"--num_frames must be {temporal}k + 1")
    if args.height % spatial or args.width % spatial:
        raise SystemExit(f"--height and --width must be multiples of {spatial}")
