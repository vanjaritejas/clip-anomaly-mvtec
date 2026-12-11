"""Score every config on every category from the feature cache.

Writes results/clip_results.csv (one row per category x config x seed).

    python scripts/evaluate_clip.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clip_ad import CATEGORIES  # noqa: E402
from scoring import Config, evaluate, load_mask, score_category  # noqa: E402

SEEDS = [0, 1, 2]


def configs():
    cfgs = [
        # Zero-shot ablation ladder
        Config("zs_simple_s3", prompts="simple", scales=["s3"]),
        Config("zs_ensemble_s3", prompts="ensemble", scales=["s3"]),
        Config("zs_ensemble_s2", prompts="ensemble", scales=["s2"]),
        Config("zs_ensemble_s4", prompts="ensemble", scales=["s4"]),
        Config("zs_ensemble_multi", prompts="ensemble"),          # s2+s3+s4  (final zero-shot)
    ]
    for k in (1, 2, 4):
        for s in SEEDS:
            cfgs.append(Config(f"fs{k}_visual_only", shots=k, use_text=False, seed=s))
            cfgs.append(Config(f"fs{k}", shots=k, seed=s))            # text + visual, plain mean
            cfgs.append(Config(f"fs{k}_calibrated", shots=k, fusion="calibrated", seed=s))
    return cfgs


def per_defect_metrics(cache, cat, cfg_name, scores, maps, masks):
    """Image/pixel AUROC of each defect type against the good test images."""
    from sklearn.metrics import roc_auc_score
    defects = np.array([it["defect"] for it in cache["test"]])
    good = defects == "good"
    out = []
    for d in sorted(set(defects) - {"good"}):
        sel = good | (defects == d)
        lab = (defects[sel] == d).astype(int)
        out.append({"category": cat, "defect": d, "config": cfg_name, "n": int((defects == d).sum()),
                    "image_auroc": roc_auc_score(lab, scores[sel]),
                    "pixel_auroc": roc_auc_score(masks[sel].ravel(), maps[sel].ravel())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="results/clip_results.csv")
    ap.add_argument("--categories", nargs="*", default=CATEGORIES)
    ap.add_argument("--only", nargs="*", default=None,
                    help="score only these config names and merge into the existing CSVs")
    args = ap.parse_args()

    rows, defect_rows = [], []
    per_defect = {"zs_ensemble_multi": 0, "fs4": 0, "fs4_visual_only": 0,
                  "fs4_calibrated": 0}                # config -> seed to break down
    out, dout = Path(args.out), Path(args.out).with_name("clip_per_defect.csv")
    keep, dkeep = pd.DataFrame(), pd.DataFrame()
    if args.only:
        keep = pd.read_csv(out)
        keep = keep[~keep.config.isin(args.only)]
        if dout.exists():
            dkeep = pd.read_csv(dout)
            dkeep = dkeep[~dkeep.config.isin(args.only)]
    for cat in args.categories:
        cache = torch.load(Path(args.cache) / f"{cat}.pt", weights_only=False)
        masks = np.stack([load_mask(it["mask"]) for it in cache["test"]])
        todo = [c for c in configs() if not args.only or c.name in args.only]
        for cfg in tqdm(todo, desc=cat):
            scores, maps = score_category(cache, cfg)
            m = evaluate(cache, scores, maps, masks)
            rows.append({"category": cat, "config": cfg.name, "seed": cfg.seed, **m})
            if per_defect.get(cfg.name) == cfg.seed:
                defect_rows += per_defect_metrics(cache, cat, cfg.name, scores, maps, masks)
    # write once at the end so a crash never leaves a half-merged file
    pd.concat([keep, pd.DataFrame(rows)]).to_csv(out, index=False)
    pd.concat([dkeep, pd.DataFrame(defect_rows)]).to_csv(dout, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
