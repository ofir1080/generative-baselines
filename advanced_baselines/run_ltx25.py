"""LTX-2.5 text-to-video (video only) with reference-phase control (see common.py and video_common.py).

Distilled transformer by default (Lightricks' recipe: the fixed 8-sigma schedule, every guidance term off); --full
uses the full transformer with --steps (default 30) and the pipeline's guidance (--guidance overrides the CFG scale).
544x960, 121 frames at 24 fps. Grid: the normalized, unpacked video latent (128, T', H/32, W/32),
T' = (num_frames - 1) / 8 + 1. Phase FFTs over --phase_dims (default thw, the 3D (T', H', W') FFT). References:
outputs/ltx25/<R:04d>_0.mp4 (the root run_ltx25.py on plain noise, same seeds, so --lambda 0 reproduces them).

LTX-2.5 always denoises an audio stream alongside the video; only the video is phase-controlled and saved (no sound).
The audio noise is drawn from the run's seed, as in the root script.

The distilled noise levels are 1, .99375, .9875, .98125, .975, .909375, .725, .421875: the injection happens at the
first one <= --sigma, so --sigma 0.95 injects at 0.909375 and --sigma 0.8 at 0.725.

Needs the `ltx` conda env (diffusers from GitHub main).

Usage:
    # prompt 3 with the layout and motion of reference 7, prompt's colours
    python advanced_baselines/run_ltx25.py --prompt 3 --ref_id 7 --sigma 0.95 --lambda 1 --chroma_direct
    # temporal phase only
    python advanced_baselines/run_ltx25.py --prompt 3 --ref_id 7 --sigma 0.95 --phase_dims t
    # half-way phase swap into the starting noise (no --sigma); --lambda 0 is the plain-noise baseline
    python advanced_baselines/run_ltx25.py --prompt 3 --ref_id 7 --lambda 0.5
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import cpu_randn, main  # noqa: E402
from video_common import VideoModel, add_video_args, check_frames  # noqa: E402


class LTX25(VideoModel):
    """LTX-2.5 (video stream) with reference-phase control."""

    name = "ltx25"
    model_id = "Lightricks/LTX-2.5-Diffusers"
    ref_dir = "outputs/ltx25"
    steps = None  # distilled: its fixed schedule; --full: 30
    guidance = None  # distilled: off; --full: the pipeline's
    height, width = 544, 960

    @classmethod
    def add_args(cls, parser):
        add_video_args(parser, num_frames=121, fps=24.0, offload=("model", "group", "sequential", "none"))
        parser.add_argument("--full", action="store_true",
                            help="Full transformer, --steps steps (default 30) with guidance (default: distilled)")

    @classmethod
    def tag_suffix(cls, args):
        return super().tag_suffix(args) + ("_full" if args.full else "")

    def __init__(self, args, device):
        check_frames(args, 8, 32)
        super().__init__(args, device)
        from diffusers import FlowMatchEulerDiscreteScheduler, LTX2Pipeline, LTX2VideoTransformer3DModel
        from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES
        dtype = torch.bfloat16
        if args.full:
            transformer = LTX2VideoTransformer3DModel.from_pretrained(args.model, subfolder="transformer_full",
                                                                      dtype=dtype)
            pipe = LTX2Pipeline.from_pretrained(args.model, transformer=transformer, dtype=dtype)
            # The repo's scheduler is set up for the distilled transformer; the full one needs shifting back on.
            pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
                pipe.scheduler.config, use_dynamic_shifting=True, shift_terminal=0.1)
            args.steps = args.steps or 30
            self.sampling = dict(num_inference_steps=args.steps)
            if args.guidance is not None:
                self.sampling["guidance_scale"] = args.guidance
        else:
            if args.steps not in (None, len(DISTILLED_SIGMA_VALUES)) or args.guidance is not None:
                raise SystemExit("the distilled model has a fixed schedule and no guidance; use --full for "
                                 "--steps / --guidance")
            pipe = LTX2Pipeline.from_pretrained(args.model, dtype=dtype)
            args.steps = len(DISTILLED_SIGMA_VALUES)
            self.sampling = dict(sigmas=DISTILLED_SIGMA_VALUES, guidance_scale=1.0, audio_guidance_scale=1.0,
                                 stg_scale=0.0, audio_stg_scale=0.0, modality_scale=1.0, audio_modality_scale=1.0)
        self.negative_prompt = DEFAULT_NEGATIVE_PROMPT
        self._offload(pipe)
        pipe.vae.enable_tiling()
        self.pipe, self.scheduler, self.vae = pipe, pipe.scheduler, pipe.vae
        self.shape = (pipe.transformer.config.in_channels,
                      (args.num_frames - 1) // pipe.vae_temporal_compression_ratio + 1,
                      args.height // pipe.vae_spatial_compression_ratio,
                      args.width // pipe.vae_spatial_compression_ratio)
        self.patch = (pipe.transformer_spatial_patch_size, pipe.transformer_temporal_patch_size)
        self.extra_metadata["full"] = args.full
        self.seed = None

    def noise_grid(self, seed, batch):
        self.seed = seed  # the audio noise of the next generate() is drawn from it
        return cpu_randn((batch, *self.shape), seed)

    def to_grid(self, t):  # (B, T'H'W', 128) tokens -> (B, 128, T', H', W')
        return self.pipe._unpack_latents(t, *self.shape[1:], *self.patch)

    def from_grid(self, g):
        return self.pipe._pack_latents(g, *self.patch)

    def encode(self, px):  # most likely latent (as LTX-2's conditioning pipelines), normalized
        vae = self.vae
        lat = vae.encode(px.to(self.exec_device, vae.dtype)).latent_dist.mode()
        return self.pipe._normalize_latents(lat, vae.latents_mean, vae.latents_std, vae.config.scaling_factor).float()

    def decode(self, g):  # as the pipeline (decode timestep 0, no decode noise)
        vae = self.vae
        lat = self.pipe._denormalize_latents(g.float().to(self.exec_device), vae.latents_mean, vae.latents_std,
                                             vae.config.scaling_factor)
        timestep = None
        if vae.config.timestep_conditioning:
            timestep = torch.zeros(lat.shape[0], device=lat.device, dtype=vae.dtype)
        return vae.decode(lat.to(vae.dtype), timestep, return_dict=False)[0]

    def generate(self, prompt, start):
        a = self.args
        # Packed (3D) latents are used as given; 5D ones would be re-normalized as if they were VAE latents.
        return self.pipe(prompt=prompt, negative_prompt=self.negative_prompt, height=a.height, width=a.width,
                         num_frames=a.num_frames, frame_rate=a.fps, latents=self.from_grid(start).to(self.device),
                         generator=torch.Generator(device="cpu").manual_seed(self.seed), output_type="np",
                         **self.sampling).frames


if __name__ == "__main__":
    main(LTX25)
