"""A4K comparison table: layout match, DINO structure gap closed, CLIP, edge match, contour F gain, over the 200 pairs.

  layout      Pearson corr. of 32x32 grayscale thumbnails, sample vs reference; low = number of samples below 0.5
  gap_closed  1 - mean DINO self-similarity distance to the pair's reference / same to a mismatched reference
  clip        100 * cos(CLIP ViT-L/14 sample, transfer prompt)
  edge        Pearson corr. of Sobel-magnitude maps (256 px, extra blur sigma 4)
  F_gain      Canny contour F-score (4 px tolerance) minus the same against a mismatched reference
  aesthetic   LAION aesthetic predictor v2 (MLP on the CLIP ViT-L/14 image embedding, about 1-10); ignores prompt and
              reference. Weights: github.com/christophschuhmann/improved-aesthetic-predictor
The "source" row scores the reference image itself (structure metrics are its ceiling by construction).

    CUDA_VISIBLE_DEVICES=1 python score_table.py [model ...]       models: source flux1 cn flux1_po flux2 ... sdxl
Writes table_scores.json (per pair).
"""
import csv, json, sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from eval_phase_runs import Scorer, _emb, corr, gray, sobel_mag  # noqa: E402

OUT = Path(__file__).resolve().parent
DATA = ROOT / "data_release/images"
TOL = 4
pairs = list(csv.DictReader(open(DATA / "pairs.csv")))
N = len(pairs)
models = sys.argv[1:] or ["source", "flux1", "cn", "flux1_po"]
scorer = Scorer("cuda")


class AestheticHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                                    nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))


aes = AestheticHead()
aes.load_state_dict(torch.load(Path.home() / ".cache/laion_aesthetic/sac_logos_ava1_l14_linearMSE.pth",
                               map_location="cpu", weights_only=True))
aes = aes.cuda().eval()


@torch.no_grad()
def aesthetic(img):
    x = scorer.clip_proc(images=img, return_tensors="pt").to("cuda")
    return float(aes.layers(F.normalize(_emb(scorer.clip.get_image_features(**x)), dim=-1)))


def ref_path(p):
    return DATA / "originals" / f"{int(p['ref_index']):04d}_0.png"


def path(key, p):
    if key == "source":
        return ref_path(p)
    i = int(p["pair_id"])
    return OUT / "full" / key / f"p{i:04d}_r{int(p['ref_index']):04d}_seed{7000 + i}.png"


def canny(img):
    g = np.asarray(img.convert("L").resize((256, 256), Image.BICUBIC), np.uint8)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    m = np.median(g)
    return cv2.Canny(g, int(max(0, 0.66 * m)), int(min(255, 1.33 * m))) > 0


def contour_f(a, b):
    if not a.any() or not b.any():
        return 0.0
    da, db = distance_transform_edt(~a), distance_transform_edt(~b)
    prec, rec = (db[a] <= TOL).mean(), (da[b] <= TOL).mean()
    return float(2 * prec * rec / (prec + rec + 1e-9))


def feats(f):
    img = Image.open(f).convert("RGB")
    return {"img": img, "thumb": gray(img, 32), "dino": scorer.dino_selfsim(img),
            "edge": gaussian_filter(sobel_mag(img), 4), "can": canny(img)}


refs = [feats(ref_path(p)) for p in pairs]
perm = np.random.default_rng(0).permutation(N)
mismatch = []  # same mismatched reference per pair as score_edges.py
for i, p in enumerate(pairs):
    j = int(perm[i])
    if pairs[j]["ref_index"] == p["ref_index"]:
        j = (j + 7) % N
    mismatch.append(j)

out_file = OUT / "table_scores.json"
res = json.loads(out_file.read_text()) if out_file.exists() else {}
for key in models:
    missing = [p["pair_id"] for p in pairs if not path(key, p).exists()]
    assert not missing, f"{key}: missing pairs {missing[:10]}"
    rows = []
    for i, p in enumerate(pairs):
        f = refs[i] if key == "source" else feats(path(key, p))
        r, c = refs[i], refs[mismatch[i]]
        row = {
            "pair": int(p["pair_id"]),
            "layout": corr(f["thumb"], r["thumb"]), "layout_ch": corr(f["thumb"], c["thumb"]),
            "dino": float(((f["dino"] - r["dino"]) ** 2).mean()), "dino_ch": float(((f["dino"] - c["dino"]) ** 2).mean()),
            "clip": scorer.clip_score(f["img"], p["transferred_prompt"]),
            "aesthetic": aesthetic(f["img"]),
            "edge": corr(f["edge"], r["edge"]), "edge_ch": corr(f["edge"], c["edge"]),
            "F": contour_f(f["can"], r["can"]), "F_ch": contour_f(f["can"], c["can"]),
        }
        if key == "source":
            row["clip_own_caption"] = scorer.clip_score(f["img"], p["original_prompt"])
        rows.append(row)
    res[key] = rows
    out_file.write_text(json.dumps(res))
    m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "pair"}
    low = sum(r["layout"] < 0.5 for r in rows)
    print(f"{key:9s} layout {m['layout']:.3f} (chance {m['layout_ch']:.3f}) low {low:3d}  gap_closed {1 - m['dino'] / m['dino_ch']:.1%}"
          f"  clip {m['clip']:.2f}  aesthetic {m['aesthetic']:.3f}  edge {m['edge']:.3f} (chance {m['edge_ch']:.3f})  F {m['F']:.3f} chance {m['F_ch']:.3f} gain {m['F'] - m['F_ch']:+.3f}"
          + (f"  clip_own_caption {m['clip_own_caption']:.2f}" if key == "source" else ""), flush=True)
