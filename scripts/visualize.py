"""Heatmap figures for the README.

  assets/heatmaps.png  - one defective test image per category:
                         image | ground truth | zero-shot | 4-shot visual memory
  assets/failures.png  - the defective images where zero-shot CLIP's map
                         overlaps the ground truth worst (lowest per-image pixel AUROC)

    python scripts/visualize.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clip_ad import CATEGORIES  # noqa: E402
from scoring import EVAL_RES, Config, load_mask, score_category  # noqa: E402

ZS = Config("zs_ensemble_multi")
FS = Config("fs4_visual_only", shots=4, use_text=False, seed=0)


def show(ax, img, overlay=None, title=None, vmin=None, vmax=None):
    ax.imshow(img)
    if overlay is not None:
        ax.imshow(overlay, cmap="jet", alpha=0.5, vmin=vmin, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB").resize((EVAL_RES, EVAL_RES)))


def main(cache_dir=sys.argv[1] if len(sys.argv) > 1 else "cache"):
    Path("assets").mkdir(exist_ok=True)
    picks, failures = [], []
    for cat in [c for c in CATEGORIES if (Path(cache_dir) / f"{c}.pt").exists()]:
        cache = torch.load(Path(cache_dir) / f"{cat}.pt", weights_only=False)
        zs_s, zs_m = score_category(cache, ZS)
        _, fs_m = score_category(cache, FS)
        lo, hi = np.percentile(zs_m, 1), np.percentile(zs_m, 99.9)   # one colour scale per category
        flo, fhi = np.percentile(fs_m, 1), np.percentile(fs_m, 99.9)
        for i, it in enumerate(cache["test"]):
            if not it["label"]:
                continue
            m = load_mask(it["mask"])
            auc = roc_auc_score(m.ravel(), zs_m[i].ravel()) if 0 < m.sum() < m.size else np.nan
            rec = dict(cat=cat, item=it, mask=m, zs=zs_m[i], fs=fs_m[i], auc=auc,
                       zs_range=(lo, hi), fs_range=(flo, fhi))
            failures.append(rec)
        # representative example: defective image with the median per-image pixel AUROC
        cands = sorted((r for r in failures if r["cat"] == cat and not np.isnan(r["auc"])),
                       key=lambda r: r["auc"])
        picks.append(cands[len(cands) // 2])

    def grid(recs, path, label):
        fig, axes = plt.subplots(len(recs), 4, figsize=(8, 2.1 * len(recs)))
        for row, r in zip(axes, recs):
            img = rgb(r["item"]["path"])
            show(row[0], img, title=f"{r['cat']} / {r['item']['defect']}")
            show(row[1], img, r["mask"], "ground truth", 0, 1)
            show(row[2], img, r["zs"], f"zero-shot (pixel AUROC {100*r['auc']:.0f})", *r["zs_range"])
            show(row[3], img, r["fs"], "4-shot (visual memory)", *r["fs_range"])
        fig.suptitle(label, fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print("wrote", path)

    grid(picks, "assets/heatmaps.png", "Typical case per category (median per-image pixel AUROC)")
    worst = sorted((r for r in failures if not np.isnan(r["auc"])), key=lambda r: r["auc"])[:8]
    grid(worst, "assets/failures.png", "Worst zero-shot localizations")
    with open("results/worst_cases.txt", "w") as f:
        for r in sorted((r for r in failures if not np.isnan(r["auc"])), key=lambda r: r["auc"])[:40]:
            f.write(f"{r['auc']:.3f}\t{r['cat']}\t{r['item']['defect']}\t{r['item']['path']}\n")


if __name__ == "__main__":
    main()
