"""SDEdit vs the phase-only inject on FLUX.1 (eval pairs): deltas from the same-seed prompt-only image.

Columns = every folder under eval/flux1 starting with "inject" or "sdedit" (inject from run_eval.sh, sdedit from
run_sdedit.sh). Same metrics as score.py (clipP, clipR = leak, dino_gain, layout) plus, to see what SDEdit copies
that inject does not, `color` = correlation of the 8x8 RGB thumbnails with the reference's (colour leak) and
`psnr_ref` = PSNR to the reference at 128 px (content copy).
Writes eval/flux1/sdedit_scores.json and eval/flux1/sdedit_sheet.jpg (ref | prompt only | sdedit sweep | inject).

    python outputs/advanced_baselines/tuning/score_sdedit.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("/home/ofir_abramovich/generative_baselines")
sys.path.insert(0, str(ROOT))
from eval_phase_runs import Scorer, corr, gray  # noqa: E402

T = Path(__file__).resolve().parent
D = T / "eval" / "flux1"
prompts = [l.strip() for l in (ROOT / "austhetic-4k-eval.txt").read_text().splitlines() if l.strip()]
pairs = [tuple(map(int, l.split(":"))) for l in (T / "pairs_eval.txt").read_text().split()]
scorer = Scorer("cuda")
cache = {}


def ss(path):
    if path not in cache:
        cache[path] = scorer.dino_selfsim(Image.open(path).convert("RGB"))
    return cache[path]


def small(img, n):
    return np.asarray(img.convert("RGB").resize((n, n), Image.BICUBIC), np.float32) / 255


def score(path, p, r, ref_path):
    img, ref = Image.open(path).convert("RGB"), Image.open(ref_path).convert("RGB")
    a, b = small(img, 128), small(ref, 128)
    return {"clipP": scorer.clip_score(img, prompts[p]), "clipR": scorer.clip_score(img, prompts[r]),
            "dino": float(((ss(path) - ss(ref_path)) ** 2).mean()), "layout": corr(gray(img, 32), gray(ref, 32)),
            "color": corr(small(img, 8).ravel(), small(ref, 8).ravel()),
            "psnr_ref": float(10 * np.log10(1 / max(((a - b) ** 2).mean(), 1e-9)))}


def level(c):
    f = c / "metadata.jsonl"
    return json.loads(f.read_text().splitlines()[0])["inject_level"] if f.exists() else float("nan")


cols = [c for c in D.iterdir() if c.is_dir() and c.name.startswith(("inject", "sdedit"))]
cols.sort(key=lambda c: (c.name.startswith("inject"), -float(c.name.split("_s")[1].split("_")[0])))
res, rows = {}, []
for p, r in pairs:
    name = f"p{p:04d}_r{r:04d}_seed{1000 + p}.png"
    ref = ROOT / f"outputs/flux/{r:04d}_0.png"
    b = D / "_prompt_only" / name
    if not b.exists():
        continue
    sb = score(b, p, r, ref)
    row = [ref, b]
    for c in cols:
        f = c / name
        row.append(f)
        if f.exists():
            s = score(f, p, r, ref)
            res.setdefault(c.name, []).append({k: s[k] - sb[k] for k in s} | {"dino_gain": 1 - s["dino"] / max(sb["dino"], 1e-9)})
    rows.append(row)
out = {c: {k: float(np.mean([v[k] for v in vs])) for k in vs[0]} | {"n": len(vs), "level": level(D / c)} for c, vs in res.items()}
print(f"{'setting':26s} {'level':>6s} {'n':>3s} {'clipP':>6s} {'clipR':>6s} {'dino_gain':>9s} {'layout':>7s} {'color':>6s} {'psnr_ref':>8s}")
for c, s in out.items():
    print(f"{c:26s} {s['level']:6.3f} {s['n']:3d} {s['clipP']:+6.2f} {s['clipR']:+6.2f} {s['dino_gain']:9.2f} "
          f"{s['layout']:+7.2f} {s['color']:+6.2f} {s['psnr_ref']:+8.2f}")
(D / "sdedit_scores.json").write_text(json.dumps(out, indent=1))
t = 150
sheet = Image.new("RGB", ((2 + len(cols)) * t, 28 + len(rows) * t), "white")
dr = ImageDraw.Draw(sheet)
for j, h in enumerate(["reference", "prompt only"] + [c.name.split("_l1")[0] + f" @{level(c):.2f}" for c in cols]):
    dr.text((j * t + 3, 8), h, fill="black")
for i, row in enumerate(rows):
    for j, f in enumerate(row):
        if Path(f).exists():
            sheet.paste(Image.open(f).convert("RGB").resize((t, t)), (j * t, 28 + i * t))
sheet.save(D / "sdedit_sheet.jpg", quality=85)
