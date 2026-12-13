"""A4K, FLUX.1: reference-content leak (CLIP of the sample vs the REFERENCE's original caption) and colour correlation
with the reference, plus paired bootstrap 95% CIs of inject minus SDEdit on every metric (table_scores.json for the
four table metrics). Also a contact sheet of the first 10 pairs.
    CUDA_VISIBLE_DEVICES=0 python score_sdedit_leak.py"""
import csv, json, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from eval_phase_runs import Scorer, corr  # noqa: E402

OUT = Path(__file__).resolve().parent
DATA = ROOT / "data_release/images"
pairs = list(csv.DictReader(open(DATA / "pairs.csv")))
keys = ["flux1_po", "flux1", "flux1_sdedit/sdedit_s0.95", "flux1_sdedit/sdedit_s0.9", "cn"]
names = ["prompt only", "inject 0.9", "SDEdit 0.95", "SDEdit 0.90", "ControlNet"]
scorer = Scorer("cuda")


def ref_path(p):
    return DATA / "originals" / f"{int(p['ref_index']):04d}_0.png"


def path(k, p):
    i = int(p["pair_id"])
    return OUT / "full" / k / f"p{i:04d}_r{int(p['ref_index']):04d}_seed{7000 + i}.png"


def thumb(img):
    return np.asarray(img.resize((8, 8), Image.BICUBIC), np.float64) / 255


scores = json.loads((OUT / "table_scores.json").read_text())
extra = {}
for k in keys:
    leak, col = [], []
    for p in pairs:
        img, ref = Image.open(path(k, p)).convert("RGB"), Image.open(ref_path(p)).convert("RGB")
        leak.append(scorer.clip_score(img, p["original_prompt"]))
        col.append(corr(thumb(img), thumb(ref)))
    extra[k] = {"leak": np.array(leak), "color": np.array(col)}
(OUT / "sdedit_leak_scores.json").write_text(json.dumps({k: {m: v.tolist() for m, v in d.items()} for k, d in extra.items()}))


def vec(k, m):
    if m in extra[k]:
        return extra[k][m]
    by = {r["pair"]: r[m] for r in scores[k]}
    return np.array([by[int(p["pair_id"])] for p in pairs])


metrics = ["layout", "edge", "clip", "aesthetic", "leak", "color"]
print(f"{'':14s}" + "".join(f"{m:>10s}" for m in metrics))
for k, n in zip(keys, names):
    print(f"{n:14s}" + "".join(f"{vec(k, m).mean():10.3f}" for m in metrics))
rng = np.random.default_rng(0)
idx = rng.integers(0, len(pairs), (10000, len(pairs)))
for k, n in zip(keys[2:4], names[2:4]):
    print(f"\ninject 0.9 minus {n}: mean [95% CI]")
    for m in metrics:
        d = vec("flux1", m) - vec(k, m)
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        print(f"  {m:10s} {d.mean():+7.3f}  [{lo:+.3f}, {hi:+.3f}]")

t = 224
sheet = Image.new("RGB", (t * 6, 24 + t * 10), "white")
dr = ImageDraw.Draw(sheet)
for j, h in enumerate(["reference"] + names):
    dr.text((j * t + 4, 6), h, fill="black")
for i, p in enumerate(pairs[:10]):
    for j, f in enumerate([ref_path(p)] + [path(k, p) for k in keys]):
        sheet.paste(Image.open(f).convert("RGB").resize((t, t)), (j * t, 24 + i * t))
sheet.save(OUT / "sdedit_a4k_sheet.jpg", quality=88)
