## Ablation (mean over 15 categories; few-shot = mean of 3 random seeds)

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

## Per-category results (Image AUROC / Pixel AUROC, %)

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

## Hardest defect types for zero-shot CLIP (lowest pixel AUROC)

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
