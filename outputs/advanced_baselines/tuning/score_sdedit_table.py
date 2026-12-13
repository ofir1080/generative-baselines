"""The 4 chosen metrics (layout match, edge match, CLIP, aesthetic; see a4k_models/METRICS.md) for the SDEdit sweep on the
30 tuning pairs (eval/flux1), next to the reference itself, the prompt-only images and the phase injection (S=0.9).
Columns with fewer images (the S >= 0.96 runs) are scored on the pairs they have and compared with the other columns on those same
pairs. Writes eval/flux1/sdedit_table.json.

    CUDA_VISIBLE_DEVICES=1 python outputs/advanced_baselines/tuning/score_sdedit_table.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from eval_phase_runs import Scorer, _emb, corr, gray, sobel_mag  # noqa: E402

T = Path(__file__).resolve().parent
D = T / "eval" / "flux1"
pairs = [tuple(map(int, l.split(":"))) for l in (T / "pairs_eval.txt").read_text().split()]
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


def names(p, r):
    return f"p{p:04d}_r{r:04d}_seed{1000 + p}.png"


prompt_of = {}
for f in (D / "_prompt_only" / "metadata.jsonl").read_text().splitlines():
    m = json.loads(f)
    prompt_of[m["file"]] = m["prompt"]
ref_img = {r: Image.open(ROOT / f"outputs/flux/{r:04d}_0.png").convert("RGB") for _, r in pairs}
ref_feat = {r: (gray(im, 32), gaussian_filter(sobel_mag(im), 4)) for r, im in ref_img.items()}

cols = {"source": None, "prompt_only": D / "_prompt_only"}
cols |= {c.name: c for c in sorted(D.iterdir()) if c.is_dir() and c.name.startswith(("inject_s0.9_", "sdedit_s"))}
res = {}
for key, d in cols.items():
    rows, have = [], []
    for p, r in pairs:
        n = names(p, r)
        if d is not None and not (d / n).exists():
            continue
        have.append(n)
        img = ref_img[r] if d is None else Image.open(d / n).convert("RGB")
        th, ed = gray(img, 32), gaussian_filter(sobel_mag(img), 4)
        rows.append({"layout": corr(th, ref_feat[r][0]), "edge": corr(ed, ref_feat[r][1]),
                     "clip": scorer.clip_score(img, prompt_of[n]), "aesthetic": aesthetic(img)})
    res[key] = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]} | {"n": len(rows), "files": have, "per_pair": rows}

order = ["source", "prompt_only"] + sorted((k for k in res if k.startswith("sdedit")), key=lambda k: -float(k[8:])) \
    + [k for k in res if k.startswith("inject")]
print(f"{'setting':26s} {'n':>3s} {'layout':>7s} {'edge':>6s} {'clip':>6s} {'aesth':>6s}")
for k in order:
    s = res[k]
    if s["n"] == len(pairs):
        print(f"{k:26s} {s['n']:3d} {s['layout']:7.2f} {s['edge']:6.2f} {s['clip']:6.1f} {s['aesthetic']:6.2f}")
for k in order:  # partial columns: every column on the pairs this one has
    if res[k]["n"] < len(pairs):
        common = set(res[k]["files"])
        print(f"-- on the {res[k]['n']} pairs of {k}")
        for k2 in ["source", "prompt_only", k] + [c for c in order if c.startswith("inject")]:
            rows = [x for x, n in zip(res[k2]["per_pair"], res[k2]["files"]) if n in common]
            m = {q: np.mean([x[q] for x in rows]) for q in rows[0]}
            print(f"{k2:26s} {len(rows):3d} {m['layout']:7.2f} {m['edge']:6.2f} {m['clip']:6.1f} {m['aesthetic']:6.2f}")
(D / "sdedit_table.json").write_text(json.dumps(res))
