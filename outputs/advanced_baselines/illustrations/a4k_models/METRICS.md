# Evaluation metrics for phase transfer

## What is being evaluated

Each test case is a pair: a **reference image** and a **new text prompt**. A good output shows what the prompt asks for, keeps the structure of the reference, and looks good. There are 200 pairs, taken from Aesthetic-4K.

Four metrics cover these goals. For all of them, **higher is better**.

| Metric | Question it answers | Compares the output with |
|---|---|---|
| Layout match | Are the light and dark areas in the same places? | the reference image |
| Edge match | Are the edges in the same places? | the reference image |
| CLIP score | Does the image show what the prompt says? | the new prompt |
| Aesthetic score | Does the image look good? | nothing (image only) |

## Layout match

**Computation.** Convert the output and the reference to grayscale, resize both to 32×32, and take the Pearson correlation of the pixel values.

**Reading.** 1 means the same light/dark pattern and 0 means unrelated. An output compared with a random, unrelated reference scores about 0.02–0.06. Overall brightness and contrast do not affect the score.

**Limitation.** An output with the right shapes but different or inverted tones scores low.

## Edge match

**Computation.** For each image: convert to grayscale at 256×256, apply a light blur, and compute the Sobel gradient magnitude (edge strength). Blur that edge map (Gaussian, σ = 4 px) so that edges a few pixels apart still count. Take the Pearson correlation of the two maps.

**Reading.** 1 means identical edge maps. A random reference scores about 0.08–0.09.

**Limitation.** An output with the right outlines but the wrong content still scores well.

## CLIP score

**Computation.** 100 × the cosine similarity between the CLIP embeddings of the output and of the new prompt (`openai/clip-vit-large-patch14`).

**Reading.** The useful range is narrow. The unedited reference scores 21.5 against the new prompts and 28.2 against its own captions. Outputs that follow the new prompt well score about 30.

**Limitation.** It checks mainly that the described content is present, not how well it is rendered.

## Aesthetic score

**Computation.** [LAION-Aesthetics Predictor V2](https://github.com/christophschuhmann/improved-aesthetic-predictor) (`sac+logos+ava1-l14-linearMSE`): a small network on top of the CLIP ViT-L/14 image embedding, trained to predict human ratings.

**Reading.** Roughly a 1–10 scale. In this evaluation the method averages fall between 6.1 and 6.7, and the standard deviation across images of one generation method is about 0.45.

**Limitation.** It measures visual appeal. Local artifacts, such as a deformed hand, may not lower the score.

## Results on FLUX.1-dev

All 200 pairs, one image per pair with no hand-picking, same prompt and seed for every method. SDEdit noises the reference's own latent to level S and denoises it with the new prompt; higher S means a weaker pull from the reference.

| Method | Layout match | Edge match | CLIP score | Aesthetic score |
|---|---|---|---|---|
| *Reference image, unedited* | *1.00* | *1.00* | *21.5* | *6.67* |
| Phase injection, S = 0.9 | 0.76 | 0.44 | 30.4 | 6.32 |
| SDEdit, S = 0.95 | 0.71 | 0.43 | 29.8 | 6.52 |
| SDEdit, S = 0.9 | **0.85** | **0.63** | 28.4 | **6.57** |
| Canny ControlNet | 0.37 | 0.61 | 24.2 | 6.10 |
| Prompt only (no reference) | 0.18 | 0.15 | **30.5** | 6.35 |

Bold marks the best in each column, not counting the reference.

- Phase injection matches prompt-only generation on CLIP and aesthetic score (aesthetic difference −0.03, 95% interval ±0.05) while following the reference much more closely.
- **Against SDEdit at S = 0.95** (paired differences, phase injection minus SDEdit, 95% bootstrap interval over pairs):
  - Layout match is higher: +0.05 (+0.03 to +0.07).
  - Edge match shows no difference: +0.01 (−0.01 to +0.03).
  - CLIP is slightly higher: +0.6 (+0.1 to +1.2).
  - Aesthetic score is lower: −0.20 (−0.26 to −0.14).
- **SDEdit at S = 0.9** follows the reference more closely than phase injection, but loses 2.0 CLIP points (1.4 to 2.6).
- ControlNet follows edges more closely than phase injection, but scores lower on the prompt and on aesthetics.
- Keep in mind that ControlNet is conditioned on Canny edges, which favors it on edge match, and that phase injection carries over the coarse brightness pattern, which favors it on layout match.
- The A4K prompts give each reference's composition a new subject (for example "moored boats → giant fallen petals"). That suits methods that copy the reference's structure and tones. The tuning pairs below do not have this property.

The intervals cover variation between pairs, not between seeds (one seed per pair).

### Content copied from the reference

The four metrics do not show whether an output took over the reference's *content*. As an additional check, this is the CLIP score of each output against the **reference's own caption**. Lower means less copied content.

| Method | CLIP against the reference's caption |
|---|---|
| Prompt only (no reference) | 18.9 |
| Phase injection, S = 0.9 | 19.5 |
| SDEdit, S = 0.95 | 21.2 |
| SDEdit, S = 0.9 | 23.0 |
| Canny ControlNet | 25.4 |
| *Reference image, unedited* | *28.2* |

Phase injection is 1.7 (1.1 to 2.2) below SDEdit at S = 0.95 and 3.5 (2.9 to 4.1) below SDEdit at S = 0.9.

## SDEdit sweep on the tuning pairs

These runs are on **30 tuning pairs**, not the 200 A4K pairs, so the numbers are not comparable with the tables above. Each prompt is paired with a *different* but similar-looking reference image, so the unedited reference matches the prompt poorly (CLIP 14.2). All rows use the same 30 pairs and seeds.

| Method | Layout match | Edge match | CLIP score | Aesthetic score |
|---|---|---|---|---|
| *Reference image, unedited* | *1.00* | *1.00* | *14.2* | *6.63* |
| Prompt only (no reference) | 0.18 | 0.15 | 28.8 | 6.63 |
| **Phase injection, S = 0.9** | 0.77 | 0.46 | 27.9 | 6.68 |
| SDEdit, S = 0.99 | 0.43 | 0.19 | 28.7 | 6.72 |
| SDEdit, S = 0.98 | 0.67 | 0.30 | 27.8 | 6.66 |
| SDEdit, S = 0.97 | 0.74 | 0.37 | 27.6 | 6.67 |
| SDEdit, S = 0.96 | 0.79 | 0.43 | 27.4 | 6.74 |
| SDEdit, S = 0.95 | 0.87 | 0.58 | 26.0 | 6.71 |
| SDEdit, S = 0.93 | 0.92 | 0.69 | 24.1 | 6.73 |
| SDEdit, S = 0.9 | 0.95 | 0.80 | 21.8 | 6.77 |
| SDEdit, S = 0.85 | 0.98 | 0.90 | 18.7 | 6.71 |
| SDEdit, S = 0.8 | 0.99 | 0.95 | 16.2 | 6.70 |
| SDEdit, S = 0.7 | 1.00 | 0.97 | 15.0 | 6.69 |

SDEdit at S = 0.6 and 0.5 is nearly indistinguishable from the unedited reference.

- **At the same S = 0.9, SDEdit copies the reference far more** (layout 0.95 vs 0.77, edge 0.80 vs 0.46) **and follows the prompt much less** (CLIP 21.8 vs 27.9).
- **At matched structure the gap is small.** SDEdit needs S ≈ 0.96 to come down to phase injection's layout and edge match. There it scores 0.5 lower on CLIP and 0.06 higher on aesthetics. No confidence intervals were computed for these pairs.

Script: `outputs/advanced_baselines/tuning/score_sdedit_table.py`.

## Reproducing the numbers

Download the aesthetic predictor weights once:

```bash
mkdir -p ~/.cache/laion_aesthetic
curl -L -o ~/.cache/laion_aesthetic/sac_logos_ava1_l14_linearMSE.pth \
  "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/main/sac%2Blogos%2Bava1-l14-linearMSE.pth"
```

Then, from the repository root:

```bash
A=outputs/advanced_baselines/illustrations/a4k_models
$A/run_sdedit_flux1.sh 0 a   # SDEdit images, S = 0.9 and 0.95, all 200 pairs (GPU 0)
CUDA_VISIBLE_DEVICES=0 python $A/score_table.py source flux1 cn flux1_po flux1_sdedit/sdedit_s0.95 flux1_sdedit/sdedit_s0.9
CUDA_VISIBLE_DEVICES=0 python $A/score_sdedit_leak.py   # reference-caption CLIP and the paired intervals
```

`source` is the unedited reference, `flux1` is phase injection, `cn` is ControlNet, `flux1_po` is prompt only and `flux1_sdedit/...` are the SDEdit runs. Per-pair scores are written to `table_scores.json` next to the script. The script also computes a few secondary metrics that are not covered here.
