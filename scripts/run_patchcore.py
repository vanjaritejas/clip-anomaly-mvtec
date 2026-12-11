"""PatchCore baseline (anomalib) on all 15 MVTec-AD categories.

Trains on normal images only (full train split), evaluates image and pixel AUROC.
Writes results/patchcore_results.csv.

    python scripts/run_patchcore.py --data data/mvtec
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clip_ad import CATEGORIES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mvtec")
    ap.add_argument("--out", default="results/patchcore_results.csv")
    ap.add_argument("--categories", nargs="*", default=CATEGORIES)
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--coreset-ratio", type=float, default=0.1,
                    help="fraction of training patches kept in the memory bank (paper: 0.01-0.25)")
    args = ap.parse_args()

    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    out = Path(args.out)
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {r["category"] for r in rows}
    for cat in args.categories:
        if cat in done:
            print(f"[skip] {cat}")
            continue
        dm = MVTecAD(root=args.data, category=cat, num_workers=4)
        model = Patchcore(coreset_sampling_ratio=args.coreset_ratio, visualizer=False)
        engine = Engine(accelerator=args.accelerator, devices=1, logger=False,
                        default_root_dir="runs/patchcore")
        engine.fit(model=model, datamodule=dm)
        res = engine.test(model=model, datamodule=dm)[0]
        rows.append({"category": cat, "coreset_ratio": args.coreset_ratio, "image_auroc": res["image_AUROC"],
                     "pixel_auroc": res["pixel_AUROC"]})
        pd.DataFrame(rows).to_csv(out, index=False)
        print(cat, rows[-1])


if __name__ == "__main__":
    main()
