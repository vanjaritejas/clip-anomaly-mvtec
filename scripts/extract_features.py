"""Encode every MVTec-AD test image (and a pool of normal train images) once.

Saves cache/<category>.pt holding window embeddings for each scale and
intermediate ViT patch tokens, so every ablation can be scored without re-running CLIP.

    python scripts/extract_features.py --data data/mvtec
"""
import argparse
import random
import sys
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clip_ad import CATEGORIES, CLIPAnomaly  # noqa: E402


def list_test(root: Path, cat: str):
    items = []
    for d in sorted((root / cat / "test").iterdir()):
        for p in sorted(d.glob("*.png")):
            label = int(d.name != "good")
            mask = root / cat / "ground_truth" / d.name / f"{p.stem}_mask.png" if label else None
            items.append({"path": str(p), "label": label, "defect": d.name,
                          "mask": str(mask) if mask else None})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mvtec")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--categories", nargs="*", default=CATEGORIES)
    ap.add_argument("--train-pool", type=int, default=16,
                    help="normal train images encoded for few-shot sampling")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = CLIPAnomaly()

    for cat in args.categories:
        dst = out / f"{cat}.pt"
        if dst.exists():
            print(f"[skip] {cat}")
            continue
        test = list_test(root, cat)
        train_all = sorted(str(p) for p in (root / cat / "train" / "good").glob("*.png"))
        train = random.Random(args.seed).sample(train_all, args.train_pool)

        test_feats = [model.extract(it["path"]) for it in tqdm(test, desc=f"{cat} test")]
        train_feats = [model.extract(p) for p in tqdm(train, desc=f"{cat} train")]
        text = {"ensemble": model.text_embeddings(cat, ensemble=True).cpu(),
                "simple": model.text_embeddings(cat, ensemble=False).cpu()}
        torch.save({"test": test, "test_feats": test_feats, "train": train,
                    "train_feats": train_feats, "text": text}, dst)


if __name__ == "__main__":
    main()
