"""PixelDiT-T2I 1.3B (1024px) with reference-phase control (see common.py). 50 steps, guidance 2.75. Grid: the
image itself, (3, H, W) in [-1, 1].

PixelDiT has no VAE: it samples flow matching directly in pixel space (x_s = (1 - s) x0 + s eps, v = eps - x0), so
encode / decode are the identity and the FFTs run on the RGB pixels. With --chroma_direct, VAE(gray(decode(x0))) is
just gray(x0): only the luma of x0 is moved toward the gray reference's phase, x0 - gray(x0) (the colour) is kept.

Weights: the diffusers conversion BiliSakura/PixelDiT-diffusers (subfolder PixelDiT-T2I-1024) of
nvidia/PixelDiT-1300M-1024px, with the Gemma-2-2B-IT text encoder. Its pipeline samples with a flow DPM-solver that
neither takes starting latents nor goes through `pipe.scheduler`, so sampling here is our own loop: CFG (negative
prompt as in the official inference) + FlowMatchEulerDiscreteScheduler (shift 4), which `patch_scheduler` hooks into.
Prompts are wrapped in the model's default "enhanced prompt" instruction, as in the official inference
(--no-chi_prompt to drop it).

References: outputs/pixeldit/<i:04d>_0.png, PixelDiT on plain noise (seed --seed + i). Make them first with
--make_refs (or point --ref_dir at any other image folder: in pixel space any image is a valid reference).

Usage:
    # references: prompt i on plain noise -> outputs/pixeldit/<i:04d>_0.png
    python advanced_baselines/run_pixeldit.py --make_refs
    # prompt 109 with the structure of reference 18, prompt's colours (inject at sigma 0.9)
    python advanced_baselines/run_pixeldit.py --prompt 109 --ref_id 18 --sigma 0.9 --lambda 1 --chroma_direct
    # half-way phase swap into the starting noise (no --sigma); --lambda 0 is the plain-noise baseline
    python advanced_baselines/run_pixeldit.py --prompt 109 --ref_id 18 --lambda 0.5
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, Model, build_parser, cpu_randn, load_prompts, main, set_seed  # noqa: E402

VARIANT = "PixelDiT-T2I-1024"
NEGATIVE_PROMPT = "low quality, worst quality, over-saturated, blurry, deformed, watermark"


def _load_module(name, path):
    """Import `path` as module `name` (registered in sys.modules, so sibling files can import it by name; the files'
    own sys.path trick fails in the HF cache, where they are symlinks into blobs/)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def resolve_model_dir(model: str) -> Path:
    """A local variant folder, a local clone of the repo, or a hub id (downloaded once, T2I variant only)."""
    path = Path(model)
    if not path.is_dir():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(model, allow_patterns=[f"{VARIANT}/*", f"{VARIANT}/**"],
                                      ignore_patterns=["*.pyc", "*/__pycache__/*", "*.png"]))
    return path / VARIANT if (path / VARIANT).is_dir() else path


class PixelDiT(Model):
    """PixelDiT-T2I 1.3B with reference-phase control."""

    name = "pixeldit"
    model_id = "BiliSakura/PixelDiT-diffusers"
    ref_dir = "outputs/pixeldit"
    steps = 50
    guidance = 2.75

    @classmethod
    def add_args(cls, parser):
        parser.add_argument("--negative_prompt", default=NEGATIVE_PROMPT, help="Negative prompt for CFG")
        parser.add_argument("--chi_prompt", action=argparse.BooleanOptionalAction, default=True,
                            help="Wrap the prompt in the model's 'enhanced prompt' instruction (as trained)")
        parser.add_argument("--shift", type=float, default=4.0, help="Flow shift of the sigma schedule")
        parser.add_argument("--make_refs", action="store_true",
                            help="Only write the references: prompt i on plain noise -> <ref_dir>/<i:04d>_0.png")

    def __init__(self, args, device):
        super().__init__(args, device)
        from diffusers import FlowMatchEulerDiscreteScheduler
        from transformers import AutoModelForCausalLM, AutoTokenizer
        root = resolve_model_dir(args.model)
        pipe_cls = _load_module("pixeldit_t2i_pipeline", root / "pipeline.py").PixelDiTT2IPipeline
        _load_module("transformer_pixeldit", root / "transformer" / "transformer_pixeldit.py")
        tr_cls = _load_module("transformer_pixeldit_t2i",
                              root / "transformer" / "transformer_pixeldit_t2i.py").PixelDiTT2ITransformer2DModel
        transformer = tr_cls.from_pretrained(str(root / "transformer"), torch_dtype=torch.bfloat16)
        text_encoder = AutoModelForCausalLM.from_pretrained(str(root / "text_encoder"),
                                                            dtype=torch.bfloat16).get_decoder()
        tokenizer = AutoTokenizer.from_pretrained(str(root / "tokenizer"))
        tokenizer.padding_side = "right"
        scheduler = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=args.shift)
        # The pipeline object only serves encode_prompt; sampling is generate()'s own loop.
        self.pipe = pipe_cls(transformer=transformer, scheduler=scheduler, text_encoder=text_encoder,
                             tokenizer=tokenizer).to(device)
        self.transformer, self.scheduler = transformer.eval(), scheduler
        patch = transformer.config.patch_size
        if args.height % patch or args.width % patch:
            raise ValueError(f"--height / --width must be multiples of the patch size {patch}")

    def noise_grid(self, seed, batch):
        return cpu_randn((batch, 3, self.args.height, self.args.width), seed)

    def to_grid(self, t):
        return t

    def from_grid(self, g):
        return g

    def pil_to_pixels(self, image):
        image = image.convert("RGB").resize((self.args.width, self.args.height), Image.BICUBIC)
        return torch.from_numpy(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None]

    def encode(self, px):
        return px.float().to(self.device)

    def decode(self, g):
        return g.float().to(self.device)

    @torch.no_grad()
    def generate(self, prompt, start):
        emb, _ = self.pipe.encode_prompt(prompt, negative_prompt=self.args.negative_prompt, device=self.device,
                                         dtype=self.transformer.dtype, do_classifier_free_guidance=True,
                                         use_chi_prompt=self.args.chi_prompt)  # [negative, positive]
        b = start.shape[0]
        emb = emb.repeat_interleave(b, 0) if b > 1 else emb
        sch = self.scheduler
        sch.set_timesteps(self.args.steps, device=self.device)
        x = start.to(self.device, torch.float32)  # the state stays fp32; only the transformer input is bf16
        for t in sch.timesteps:
            v = self.transformer(torch.cat([x, x]).to(self.transformer.dtype), timestep=t.expand(2 * b),
                                 encoder_hidden_states=emb).sample.float()
            v_neg, v_pos = v.chunk(2)
            x = sch.step(v_neg + self.args.guidance * (v_pos - v_neg), t, x).prev_sample.float()
        images = ((x.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()
        return self.pipe.numpy_to_pil(images)


def make_refs(model_cls):
    """Prompt i on plain noise (seed --seed + i) -> <ref_dir>/<i:04d>_0.png."""
    args = build_parser(model_cls).parse_args()
    args.steps = args.steps or model_cls.steps
    args.guidance = model_cls.guidance if args.guidance is None else args.guidance
    args.model = args.model or model_cls.model_id
    ref_dir = Path(args.ref_dir or ROOT / model_cls.ref_dir)
    ref_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(args.prompts)
    set_seed(args.seed)
    model = model_cls(args, torch.device(args.device))
    for i in range(len(prompts)) if args.prompt is None else [args.prompt]:
        path = ref_dir / f"{i:04d}_0.png"
        if args.skip_existing and path.exists():
            continue
        with torch.inference_mode():
            model.generate(prompts[i], model.noise_grid(args.seed + i, 1))[0].save(path)
        print(f"{model_cls.name} reference prompt={i} seed={args.seed + i} -> {path}", flush=True)


if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--make_refs", action="store_true")
    if pre.parse_known_args()[0].make_refs:
        make_refs(PixelDiT)
    else:
        main(PixelDiT)
