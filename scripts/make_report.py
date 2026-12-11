"""Build the markdown tables for the README from the result CSVs.

    python scripts/make_report.py   ->  results/tables.md
"""
from pathlib import Path

import pandas as pd

R = Path("results")
ABLATION_ORDER = [
    ("zs_simple_s3", "Zero-shot, 1 prompt pair, 1 scale (5x5 windows)"),
    ("zs_ensemble_s3", "+ prompt ensemble (7 + 5 state phrases × 22 templates)"),
    ("zs_ensemble_s2", "  ensemble, 3x3 windows only"),
    ("zs_ensemble_s4", "  ensemble, 7x7 windows only"),
    ("zs_ensemble_multi", "+ multi-scale (3x3 + 5x5 + 7x7)  **= zero-shot CLIP**"),
    ("fs1_visual_only", "1-shot, visual memory only"),
    ("fs1", "1-shot, text + visual memory (plain mean)"),
    ("fs1_calibrated", "1-shot, text + visual memory (calibrated)"),
    ("fs2", "2-shot, text + visual memory (plain mean)"),
    ("fs2_calibrated", "2-shot, text + visual memory (calibrated)"),
    ("fs4_visual_only", "4-shot, visual memory only"),
    ("fs4", "4-shot, text + visual memory (plain mean)"),
    ("fs4_calibrated", "4-shot, text + visual memory (calibrated)"),
]


def pct(x):
    return f"{100 * x:.1f}"


def main():
    clip = pd.read_csv(R / "clip_results.csv")
    # average few-shot seeds first, then categories
    per_cat = clip.groupby(["config", "category"])[["image_auroc", "pixel_auroc"]].mean()
    seed_std = (clip.groupby(["config", "seed"])[["image_auroc", "pixel_auroc"]].mean()
                .groupby("config").std())
    mean = per_cat.groupby("config").mean()

    lines = ["## Ablation (mean over 15 categories; few-shot = mean of 3 random seeds)\n",
             "| Setting | Image AUROC | Pixel AUROC |", "|---|---|---|"]
    for key, label in ABLATION_ORDER:
        if key not in mean.index:
            continue
        i, p = mean.loc[key]
        sd = seed_std.loc[key] if key in seed_std.index and seed_std.loc[key].notna().all() else None
        si = f" ± {pct(sd['image_auroc'])}" if sd is not None else ""
        sp = f" ± {pct(sd['pixel_auroc'])}" if sd is not None else ""
        lines.append(f"| {label} | {pct(i)}{si} | {pct(p)}{sp} |")

    pc_path = R / "patchcore_results.csv"
    pc = pd.read_csv(pc_path).set_index("category") if pc_path.exists() else None
    zs, fs, fv = (per_cat.loc["zs_ensemble_multi"], per_cat.loc["fs4_calibrated"],
                  per_cat.loc["fs4_visual_only"])
    lines += ["\n## Per-category results (Image AUROC / Pixel AUROC, %)\n",
              "| Category | Zero-shot CLIP | 4-shot CLIP (text + visual, calibrated) | 4-shot CLIP (visual only) "
              "| PatchCore (full train set) |",
              "|---|---|---|---|---|"]
    for cat in zs.index:
        pcs = f"{pct(pc.loc[cat, 'image_auroc'])} / {pct(pc.loc[cat, 'pixel_auroc'])}" \
            if pc is not None and cat in pc.index else "–"
        lines.append(f"| {cat} | {pct(zs.loc[cat, 'image_auroc'])} / {pct(zs.loc[cat, 'pixel_auroc'])} "
                     f"| {pct(fs.loc[cat, 'image_auroc'])} / {pct(fs.loc[cat, 'pixel_auroc'])} "
                     f"| {pct(fv.loc[cat, 'image_auroc'])} / {pct(fv.loc[cat, 'pixel_auroc'])} | {pcs} |")
    pcm = f"**{pct(pc.image_auroc.mean())} / {pct(pc.pixel_auroc.mean())}**" if pc is not None else "–"
    lines.append(f"| **Mean** | **{pct(zs.image_auroc.mean())} / {pct(zs.pixel_auroc.mean())}** "
                 f"| **{pct(fs.image_auroc.mean())} / {pct(fs.pixel_auroc.mean())}** "
                 f"| **{pct(fv.image_auroc.mean())} / {pct(fv.pixel_auroc.mean())}** | {pcm} |")
    pd_path = R / "clip_per_defect.csv"
    if pd_path.exists():
        dfd = pd.read_csv(pd_path)
        z = dfd[dfd.config == "zs_ensemble_multi"].sort_values("pixel_auroc").head(10)
        f4 = dfd[dfd.config == "fs4_calibrated"].set_index(["category", "defect"])
        lines += ["\n## Hardest defect types for zero-shot CLIP (lowest pixel AUROC)\n",
                  "| Category / defect | # images | Zero-shot image / pixel | 4-shot calibrated image / pixel | 4-shot visual-only image / pixel |",
                  "|---|---|---|---|---|"]
        fvd = dfd[dfd.config == "fs4_visual_only"].set_index(["category", "defect"])
        for _, r in z.iterrows():
            k = (r.category, r.defect)
            fs_s = (f"{pct(f4.loc[k, 'image_auroc'])} / {pct(f4.loc[k, 'pixel_auroc'])}"
                    if k in f4.index else "–")
            fv_s = (f"{pct(fvd.loc[k, 'image_auroc'])} / {pct(fvd.loc[k, 'pixel_auroc'])}"
                    if k in fvd.index else "–")
            lines.append(f"| {r.category} / {r.defect} | {r.n} | {pct(r.image_auroc)} / "
                         f"{pct(r.pixel_auroc)} | {fs_s} | {fv_s} |")

    text = "\n".join(lines) + "\n"
    (R / "tables.md").write_text(text)
    print(text)

    # Headline numbers for the resume line
    head = (f"Zero-shot CLIP: {pct(zs.image_auroc.mean())} image AUROC / "
            f"{pct(zs.pixel_auroc.mean())} pixel AUROC\n"
            f"4-shot CLIP (calibrated):    {pct(fs.image_auroc.mean())} / {pct(fs.pixel_auroc.mean())}\n"
            f"4-shot CLIP (visual only):   {pct(fv.image_auroc.mean())} / {pct(fv.pixel_auroc.mean())}\n")
    if pc is not None:
        head += f"PatchCore:      {pct(pc.image_auroc.mean())} / {pct(pc.pixel_auroc.mean())}\n"
    (R / "headline.txt").write_text(head)
    print(head)

    # Fill the README results block, if present
    readme = Path("README.md")
    if readme.exists():
        s = readme.read_text()
        a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
        if a in s and b in s:
            s = s[: s.index(a) + len(a)] + "\n" + text.replace("## ", "### ") + s[s.index(b):]
            readme.write_text(s)
            print("README results block updated")


if __name__ == "__main__":
    main()
