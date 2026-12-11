#!/usr/bin/env bash
# Full pipeline. Expects MVTec-AD extracted at data/mvtec/<category>/...
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results assets
python scripts/extract_features.py --data data/mvtec      # CLIP features (~45 min on Apple M-series)
python scripts/evaluate_clip.py                           # zero-/few-shot ablations
python scripts/run_patchcore.py --data data/mvtec         # PatchCore baseline (anomalib)
python scripts/make_report.py                             # results/tables.md
python scripts/visualize.py                               # assets/heatmaps.png, assets/failures.png
