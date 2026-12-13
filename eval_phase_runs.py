"""Score the images written by run_flux_phase_guidance.py: artifacts, structure taken from the reference, prompt adherence.

Per image (job), against the job's prompt and reference image (both read from <variant>/stats_shard*.json):
  clip_score  100 * cos(CLIP ViT-L/14 image, text)                      prompt adherence (higher = better)
  dino_ssim   MSE between the DINO ViT-B/8 self-similarity matrices (last-layer keys, 224 px) of image and
              reference (Tumanyan et al., "Splicing ViT features"); structure distance (lower = closer)
  edge_corr   Pearson corr. of Sobel gradient magnitudes (grayscale, 256 px, blur 1.5 px) with the reference
  layout_corr Pearson corr. of the 32 x 32 grayscale thumbnails with the reference
  clipped     share of decoded pixel values outside [-1, 1] before clamping (from stats)
  sat_px      share of pixels with HSV saturation > 0.9 or any channel at 0 / 255
  colorful    Hasler-Suesstrunk colorfulness
  amp_<band>  final latent amplitude / reference latent amplitude per radial band (from stats)

Writes <variant>/eval.json (per job) and prints a table of means over jobs, one row per variant.

    CUDA_VISIBLE_DEVICES=1 python eval_phase_runs.py outputs/phase_fix/self/*/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

BANDS = ["1-4", "4-8", "8-16", "16-32", "32-64", "64-91"]


def _emb(out):
    """CLIP get_*_features returns the projected embedding (transformers 4) or an output whose pooler_output is it (5)."""
    return out if torch.is_tensor(out) else out.pooler_output


class Scorer:
    def __init__(self, device):
        from transformers import CLIPModel, CLIPProcessor, ViTModel
        self.device = device
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.dino = ViTModel.from_pretrained("facebook/dino-vitb8", add_pooling_layer=False).to(device).eval()
        self._keys = None
        last = self.dino.layers[-1] if hasattr(self.dino, "layers") else self.dino.encoder.layer[-1]  # transformers 5 / 4
        key = last.attention.k_proj if hasattr(last.attention, "k_proj") else last.attention.attention.key
        key.register_forward_hook(
            lambda m, i, o: setattr(self, "_keys", o))
        self._text = {}

    @torch.no_grad()
    def clip_score(self, img, prompt):
        if prompt not in self._text:
            t = self.clip_proc(text=[prompt], return_tensors="pt", padding=True, truncation=True).to(self.device)
            self._text[prompt] = F.normalize(_emb(self.clip.get_text_features(**t)), dim=-1)
        x = self.clip_proc(images=img, return_tensors="pt").to(self.device)
        e = F.normalize(_emb(self.clip.get_image_features(**x)), dim=-1)
        return float(100 * (e * self._text[prompt]).sum())

    @torch.no_grad()
    def dino_selfsim(self, img):
        x = torch.from_numpy(np.asarray(img.convert("RGB").resize((224, 224), Image.BICUBIC), np.float32) / 255)
        x = (x - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
        self.dino(pixel_values=x.permute(2, 0, 1)[None].to(self.device))
        k = F.normalize(self._keys[0, 1:], dim=-1)  # drop CLS, (N, D)
        return k @ k.T


def gray(img, size):
    return np.asarray(img.convert("L").resize((size, size), Image.BICUBIC), np.float64) / 255


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def sobel_mag(img):
    g = np.asarray(img.convert("L").resize((256, 256), Image.BICUBIC).filter(ImageFilter.GaussianBlur(1.5)), np.float64)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[1:-1, 1:-1] = (g[:-2, 2:] + 2 * g[1:-1, 2:] + g[2:, 2:]) - (g[:-2, :-2] + 2 * g[1:-1, :-2] + g[2:, :-2])
    gy[1:-1, 1:-1] = (g[2:, :-2] + 2 * g[2:, 1:-1] + g[2:, 2:]) - (g[:-2, :-2] + 2 * g[:-2, 1:-1] + g[:-2, 2:])
    return np.hypot(gx, gy)


def pixel_stats(img):
    a = np.asarray(img.convert("RGB"), np.float64)
    hsv = np.asarray(img.convert("RGB").convert("HSV"), np.float64) / 255
    extreme = ((a <= 0) | (a >= 255)).any(-1)
    sat = float(((hsv[..., 1] > 0.9) | extreme).mean())
    rg, yb = a[..., 0] - a[..., 1], 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    colorful = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    return sat, colorful


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("variant_dirs", type=Path, nargs="+")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()

    scorer = None
    ref_cache = {}
    rows = []
    for d in args.variant_dirs:
        st = {}
        for f in sorted(d.glob("stats_shard*.json")):
            st.update(json.loads(f.read_text()))
        if not st:
            continue
        out_path = d / "eval.json"
        ev = {} if args.recompute or not out_path.exists() else json.loads(out_path.read_text())
        for job, s in sorted(st.items()):
            if job in ev or not (d / f"{job}.png").exists():
                continue
            if scorer is None:
                scorer = Scorer(args.device)
            img = Image.open(d / f"{job}.png").convert("RGB")
            if s["ref"] not in ref_cache:
                ref = Image.open(s["ref"]).convert("RGB")
                ref_cache[s["ref"]] = (ref, scorer.dino_selfsim(ref), sobel_mag(ref), gray(ref, 32))
            ref, ref_ss, ref_edges, ref_thumb = ref_cache[s["ref"]]
            sat, colorful = pixel_stats(img)
            ev[job] = {
                "clip_score": scorer.clip_score(img, s["prompt"]),
                "dino_ssim": float(((scorer.dino_selfsim(img) - ref_ss) ** 2).mean()),
                "edge_corr": corr(sobel_mag(img), ref_edges),
                "layout_corr": corr(gray(img, 32), ref_thumb),
                "clipped": s["clip"], "sat_px": sat, "colorful": colorful,
                **{f"amp_{b}": r for b, r in zip(BANDS, s["final_ratio"])},
            }
        out_path.write_text(json.dumps(ev, indent=1))
        keys = list(next(iter(ev.values())).keys())
        rows.append((d.name, len(ev), {k: np.mean([e[k] for e in ev.values()]) for k in keys}))

    cols = ["clip_score", "dino_ssim", "edge_corr", "layout_corr", "clipped", "sat_px", "colorful",
            "amp_4-8", "amp_16-32", "amp_32-64"]
    print(f"{'variant':44s} {'n':>3s} " + " ".join(f"{c:>11s}" for c in cols))
    for name, n, m in rows:
        print(f"{name:44s} {n:3d} " + " ".join(f"{m[c]:11.4f}" for c in cols))


if __name__ == "__main__":
    main()
