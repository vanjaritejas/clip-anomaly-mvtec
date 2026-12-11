# Zero-Shot Industrial Anomaly Localization with CLIP (MVTec-AD)

Find and highlight defects on industrial parts **without training on any defect images**.
A frozen CLIP model compares image windows with text prompts such as
"a photo of a flawless screw" vs. "a photo of a damaged screw"; the per-window scores form a
defect heatmap. A few-shot variant adds 1–4 normal images as a visual memory bank.
Everything is compared against PatchCore (anomalib), which uses the full normal training set.

**Headline (mean over all 15 MVTec-AD categories, image AUROC / pixel AUROC):**

| Method | Training data | Image AUROC | Pixel AUROC |
|---|---|---|---|
| Zero-shot CLIP (this repo) | none | **91.2** | **76.2** |
| 4-shot CLIP, visual memory (this repo) | 4 normal images | 95.2 | **96.7** |
| 4-shot CLIP, text + visual, calibrated fusion (this repo) | 4 normal images | **95.6** | 92.5 |
| PatchCore (anomalib) | full normal train set (~240 images/category) | 98.3 | 97.9 |

No method sees a defect image or a mask during training. Masks are used only to score.

![heatmaps](assets/heatmaps.png)

## Method

| Step | What happens |
|---|---|
| Windows | Each image (resized to 480 px) is cut into overlapping square windows at 3 scales: 3×3 (½ side), 5×5 (⅓ side) and 7×7 (¼ side), plus the full image. Each window is resized to 240 px and encoded by CLIP **ViT-B/16+ (LAION-400M)**: 84 crops per image in one batch. |
| Text | Normal and anomalous text embeddings are averaged over a prompt ensemble: 7 normal / 5 anomalous state phrases × 22 templates (WinCLIP-style). |
| Zero-shot map | Each window's score is `softmax(100 · [cos(w, t_normal), cos(w, t_anomalous)])[anomalous]`. Scores are averaged onto the pixels each window covers, averaged across scales, then Gaussian-smoothed (σ = 4). |
| Image score | `0.5 · global-image text score + 0.5 · max(heatmap)` |
| Few-shot | Memory bank = window embeddings + ViT patch tokens (layers 6/9/12) of *k* random normal training images. A test feature scores `1 − max cosine similarity` to the bank. "Visual only" uses this map alone; "plain mean" averages it with the zero-shot map. |
| Calibrated fusion | Each map is turned into a z-score using the mean/std of that map on the *normal shot images only* (visual map leave-one-out across shots; for 1 shot, against the image's own other windows/patches). The two z-maps are averaged; image score = peak of the fused map. |

Features are extracted once (`cache/`), so every ablation is scored from the same CLIP pass.
The original fusion rules were fixed before looking at test results; where the ablation shows a
pre-chosen rule was not the best one, both are reported (see Findings). Calibrated fusion was
added *after* the first results showed the plain mean failing. It was specified once (equal
weights, no tuning) and run once; nothing in it was adjusted on test data.

## Results

Metrics: image-level AUROC (detection) and pixel-level AUROC (localization), in %.
CLIP maps are evaluated at 240×240; PatchCore at anomalib's default 256×256.
Few-shot numbers are the mean over 3 random draws of the normal shots (± = std over draws).

<!-- RESULTS:START -->
### Ablation (mean over 15 categories; few-shot = mean of 3 random seeds)

| Setting | Image AUROC | Pixel AUROC |
|---|---|---|
| Zero-shot, 1 prompt pair, 1 scale (5x5 windows) | 87.7 | 74.2 |
| + prompt ensemble (7 + 5 state phrases × 22 templates) | 90.0 | 76.4 |
|   ensemble, 3x3 windows only | 90.0 | 68.0 |
|   ensemble, 7x7 windows only | 89.5 | 79.1 |
| + multi-scale (3x3 + 5x5 + 7x7)  **= zero-shot CLIP** | 91.2 | 76.2 |
| 1-shot, visual memory only | 91.2 ± 0.7 | 95.7 ± 0.1 |
| 1-shot, text + visual memory (plain mean) | 93.0 ± 0.7 | 86.6 ± 0.1 |
| 1-shot, text + visual memory (calibrated) | 93.1 ± 0.9 | 91.6 ± 0.3 |
| 2-shot, text + visual memory (plain mean) | 93.4 ± 0.5 | 86.8 ± 0.1 |
| 2-shot, text + visual memory (calibrated) | 93.8 ± 1.0 | 91.7 ± 0.3 |
| 4-shot, visual memory only | 95.2 ± 0.5 | 96.7 ± 0.1 |
| 4-shot, text + visual memory (plain mean) | 94.0 ± 0.1 | 87.0 ± 0.1 |
| 4-shot, text + visual memory (calibrated) | 95.6 ± 0.6 | 92.5 ± 0.2 |

### Per-category results (Image AUROC / Pixel AUROC, %)

| Category | Zero-shot CLIP | 4-shot CLIP (text + visual, calibrated) | 4-shot CLIP (visual only) | PatchCore (full train set) |
|---|---|---|---|---|
| bottle | 94.8 / 80.0 | 98.1 / 95.2 | 99.9 / 98.2 | 100.0 / 98.5 |
| cable | 84.7 / 71.2 | 93.0 / 93.0 | 97.0 / 97.0 | 98.9 / 98.3 |
| capsule | 86.8 / 87.6 | 90.8 / 95.3 | 87.1 / 96.4 | 99.2 / 99.0 |
| carpet | 100.0 / 91.8 | 100.0 / 95.0 | 100.0 / 99.4 | 98.6 / 99.0 |
| grid | 98.2 / 85.8 | 98.6 / 92.1 | 98.9 / 97.8 | 98.0 / 98.2 |
| hazelnut | 94.9 / 96.1 | 99.6 / 99.0 | 99.0 / 99.0 | 100.0 / 98.8 |
| leather | 99.9 / 94.8 | 100.0 / 99.1 | 100.0 / 99.4 | 100.0 / 99.2 |
| metal_nut | 87.3 / 30.8 | 97.2 / 76.3 | 100.0 / 95.5 | 100.0 / 98.7 |
| pill | 79.3 / 35.3 | 96.1 / 90.4 | 97.0 / 97.7 | 95.0 / 98.3 |
| screw | 83.4 / 94.6 | 82.4 / 96.4 | 69.9 / 93.0 | 97.5 / 98.2 |
| tile | 99.8 / 84.9 | 100.0 / 88.0 | 100.0 / 96.5 | 100.0 / 95.6 |
| toothbrush | 86.7 / 55.7 | 97.1 / 97.5 | 95.8 / 98.7 | 90.6 / 98.8 |
| transistor | 87.1 / 59.4 | 88.1 / 83.5 | 88.7 / 94.3 | 99.5 / 96.6 |
| wood | 99.2 / 85.1 | 100.0 / 91.2 | 99.1 / 94.9 | 98.7 / 93.6 |
| zipper | 86.5 / 89.4 | 93.6 / 95.3 | 94.9 / 93.4 | 98.3 / 98.1 |
| **Mean** | **91.2 / 76.2** | **95.6 / 92.5** | **95.2 / 96.7** | **98.3 / 97.9** |

### Hardest defect types for zero-shot CLIP (lowest pixel AUROC)

| Category / defect | # images | Zero-shot image / pixel | 4-shot calibrated image / pixel | 4-shot visual-only image / pixel |
|---|---|---|---|---|
| pill / pill_type | 9 | 0.4 / 19.4 | 96.2 / 92.3 | 100.0 / 98.0 |
| metal_nut / flip | 23 | 61.7 / 28.3 | 90.3 / 78.9 | 100.0 / 96.2 |
| cable / cable_swap | 12 | 64.1 / 52.3 | 65.4 / 85.6 | 81.3 / 94.7 |
| toothbrush / defective | 30 | 86.7 / 55.7 | 98.1 / 96.9 | 96.7 / 98.8 |
| transistor / misplaced | 10 | 78.7 / 58.3 | 77.8 / 81.2 | 91.8 / 94.6 |
| transistor / cut_lead | 10 | 81.5 / 64.5 | 81.2 / 75.9 | 71.7 / 79.7 |
| pill / scratch | 24 | 79.8 / 66.5 | 96.6 / 97.1 | 99.7 / 98.7 |
| metal_nut / scratch | 23 | 93.9 / 71.0 | 97.6 / 95.9 | 100.0 / 97.9 |
| cable / combined | 11 | 95.8 / 72.8 | 100.0 / 95.7 | 100.0 / 98.7 |
| cable / missing_cable | 12 | 87.5 / 73.3 | 99.3 / 99.1 | 100.0 / 99.4 |
<!-- RESULTS:END -->

## Findings: what each change bought

- **Prompt ensemble: +2.3 image / +2.2 pixel AUROC.** Averaging 154 normal and 110 anomalous
  prompts makes the text anchors much less sensitive to wording than one prompt pair.
- **Window scale matters more than anything else for localization.** Small windows (7×7 grid)
  give 79.1 pixel AUROC; big windows (3×3) only 68.0, because a large window scores the
  whole region it covers. Combining all three scales gives the best *image* AUROC (91.2) but
  a lower pixel AUROC (76.2) than 7×7 alone; the coarse windows blur the map.
- **A few normal images help far more than more text.** One normal image as a visual memory
  bank lifts pixel AUROC from 76.2 to 95.7; four images reach 95.2 / 96.7, only 1.2 pixel-AUROC
  points behind PatchCore (97.9), which uses the entire training set (~60× more normal images).
- **4-shot CLIP vs PatchCore, per category.** With 4 normal images, CLIP's visual memory matches
  or beats PatchCore's pixel AUROC on carpet, leather, tile, wood and hazelnut. Its weak spot
  is `screw` (69.9 image AUROC vs 97.5): screws appear at random orientations, and 4 shots
  likely don't cover enough of them.
- **Naive text + visual fusion hurts; calibration fixes most of it.** Averaging the raw text map
  into the 4-shot visual map drops pixel AUROC from 96.7 to 87.0. The text map's pixel scores
  spread about 3× wider than the visual map's (on `screw`, 1st–99th percentile 0.04–0.67 vs
  0.05–0.21), so the coarse text map dominates the average. Putting both maps on the scale of
  the normal shots (z-scores) recovers pixel AUROC to 92.5 at 4 shots (91.6 at 1 shot) and
  gives the **best image AUROC of any CLIP variant, 95.6**.
- **Text still helps detection, not localization.** Calibrated fusion beats visual-only image
  AUROC on the hardest objects, `screw` (69.9 → 82.4) and `capsule` (87.1 → 90.8): the text
  prior catches defects that a 4-image memory misses. But visual-only remains the best
  localizer (96.7 pixel AUROC), because the text map is window-level and blurs the fine
  patch-level visual map. Use calibrated fusion to decide *whether* a part is defective and
  the visual map to show *where*.

## Where it fails

![failures](assets/failures.png)

*Worst zero-shot localizations (lowest per-image pixel AUROC). Full list:
`results/worst_cases.txt`; per-defect scores: `results/clip_per_defect.csv` (few-shot per-defect
numbers use shot draw 0).*

1. **Logical anomalies: the part is "wrong", not "damaged".** `cable/cable_swap` (two wires of
   the same colour), `metal_nut/flip` (nut upside down) and `transistor/misplaced` contain no
   scratch, crack or stain, so prompts about damage have nothing to fire on (zero-shot pixel
   AUROC 52, 28 and 58). Four normal images fix localization (visual-only 95, 96, 95), because
   a flipped nut or a wrong-coloured wire does look different from the normal examples. But
   `cable_swap` *detection* stays the hardest case for every CLIP variant (image AUROC 81 at
   best): each wire is individually normal, only the combination is wrong.
2. **Inverted scores on `pill/pill_type`** (image AUROC 0.4, i.e. ranked almost perfectly
   *backwards*). Normal pills already carry red speckles; the defect is a different speckle
   colour/pattern. CLIP rates the defective pills as *more* "flawless" than the good ones. A
   text-only detector has no notion of what normal looks like for this specific product; four
   normal images fix it completely (visual-only 100 image / 98 pixel AUROC).
3. **Object-vs-background bias.** On `toothbrush` and `metal_nut` the zero-shot map lights up
   the whole object: "a damaged toothbrush" is closer to any toothbrush window than to the
   black background. The 4-shot visual memory removes this (toothbrush pixel AUROC 55.7 → 98.7
   with 4-shot visual memory).
4. **Small defects vs window size.** Thin scratches (`pill/scratch`, `metal_nut/scratch`,
   `cable/poke_insulation`) cover a small part of even the smallest window, so the score is
   diluted and the map shows square block artifacts. Dense patch-level features (the 4-shot
   path) fix most of these.
5. **Textures are easy.** Carpet, leather, tile, wood and grid reach 98–100 image AUROC
   zero-shot: anything that breaks a regular texture reads as "damaged" to CLIP.

## Reproduce

**Free cloud GPU.** Open [`notebooks/clip_anomaly_mvtec.ipynb`](notebooks/clip_anomaly_mvtec.ipynb)
on Kaggle (add the "MVTec AD" dataset, GPU T4, Internet on) or Google Colab (T4 GPU) and
*Run All*. It installs everything, runs the full pipeline and gives you a zip of
`results/`, `assets/` and the filled-in README. The notebook is generated from this repo by
`python scripts/build_notebook.py`.

**Locally:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Get MVTec-AD from https://www.mvtec.com/company/research/datasets/mvtec-ad
# and extract it so the folders are data/mvtec/bottle, data/mvtec/cable, ...
./run_all.sh          # or ./run_local.sh on a laptop (low priority, PatchCore on CPU)
```

| Script | Output |
|---|---|
| `scripts/extract_features.py` | `cache/<category>.pt`: CLIP features for every test image and 16 normal train images |
| `scripts/evaluate_clip.py` | `results/clip_results.csv`, `results/clip_per_defect.csv` |
| `scripts/run_patchcore.py` | `results/patchcore_results.csv` |
| `scripts/make_report.py` | `results/tables.md`, `results/headline.txt`, README results block |
| `scripts/visualize.py` | `assets/heatmaps.png`, `assets/failures.png`, `results/worst_cases.txt` |

### Run details

- Hardware: Apple M5 laptop (MPS, fp16 for CLIP). CLIP feature extraction for all
  1,725 test + 240 train images took ~40 min; scoring all 32 config × seed runs × 15 categories ~15 min.
- PatchCore: anomalib 2.9 defaults (WideResNet-50, layers 2+3, 9 neighbours) except the
  coreset ratio, set to **1%** and run on CPU so it fits in laptop memory. The PatchCore paper
  reports near-identical results at 1% and 10%; the four categories finished at 10% before
  memory ran out (`results/patchcore_coreset10_partial.csv`) differ from the 1% run by at most
  0.2 AUROC points.
- Data: a copy of MVTec-AD from Hugging Face (the official server was unreachable from the
  run network). Its file list matches the official release exactly: 15 categories,
  3,629 train / 1,725 test images, 1,258 masks.

## References

- Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
- Jeong et al., *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*, CVPR 2023.
- Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022.
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.

MVTec-AD is licensed CC BY-NC-SA 4.0 and is not included in this repository.
