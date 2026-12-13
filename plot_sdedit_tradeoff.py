"""Trade-off plot from eval/flux1/sdedit_scores.json: structure transferred (x) vs prompt lost / reference leaked (y).
Lines = SDEdit sweep over S, points = the phase-only inject at S 0.95 / 0.93 / 0.9.   python plot_sdedit_tradeoff.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = Path("outputs/advanced_baselines/tuning/eval/flux1")
sc = json.loads((D / "sdedit_scores.json").read_text())
sd = sorted((v["level"], v) for k, v in sc.items() if k.startswith("sdedit"))
inj = sorted((v["level"], v) for k, v in sc.items() if k.startswith("inject"))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a, (key, lab) in zip(ax, [("clipP", "prompt adherence change (CLIP, higher = better)"),
                              ("clipR", "reference content leak (change in CLIP vs its prompt, lower = better)"),
                              ("color", "colour leak (change in 8x8 RGB corr. with reference, lower = better)")]):
    a.plot([v["dino_gain"] for _, v in sd], [v[key] for _, v in sd], "o-", c="tab:gray", label="SDEdit (noised reference)")
    for l, v in sd:
        a.annotate(f"{l:.2f}", (v["dino_gain"], v[key]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    a.plot([v["dino_gain"] for _, v in inj], [v[key] for _, v in inj], "s-", c="tab:red", label="inject (phase only)")
    for l, v in inj:
        a.annotate(f"{l:.2f}", (v["dino_gain"], v[key]), fontsize=7, color="tab:red", xytext=(3, -9), textcoords="offset points")
    a.set_xlabel("structure transferred (DINO gain, 1 = reference's structure)")
    a.set_ylabel(lab, fontsize=8)
    a.grid(alpha=.3)
ax[0].legend(fontsize=8)
fig.suptitle("FLUX.1-dev, 30 prompt/reference pairs, deltas vs same-seed prompt-only (labels = noise level)", fontsize=10)
fig.tight_layout()
fig.savefig(D / "sdedit_tradeoff.png", dpi=140)
