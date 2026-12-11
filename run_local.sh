#!/usr/bin/env bash
# Low-priority full run on this Mac, one stage at a time; logs in runs/logs/.
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
mkdir -p runs/logs results assets
export PYTORCH_ENABLE_MPS_FALLBACK=1
nice -n 10 python scripts/extract_features.py --data data/mvtec      > runs/logs/1_extract.log 2>&1
nice -n 10 python scripts/evaluate_clip.py                           > runs/logs/2_evaluate.log 2>&1
nice -n 10 python scripts/run_patchcore.py --data data/mvtec --accelerator cpu --coreset-ratio 0.01 > runs/logs/3_patchcore.log 2>&1
python scripts/make_report.py                                        > runs/logs/4_report.log 2>&1
python scripts/visualize.py                                          > runs/logs/5_visualize.log 2>&1
echo ALL_DONE
