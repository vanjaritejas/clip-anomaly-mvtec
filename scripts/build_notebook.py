"""Bundle the repo into one self-contained notebook for a free cloud GPU.

    python scripts/build_notebook.py  ->  notebooks/clip_anomaly_mvtec.ipynb

The notebook writes every source file with %%writefile, finds or downloads
MVTec-AD, runs the full pipeline and zips results/, assets/ and README.md.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["src/clip_ad.py", "src/scoring.py", "scripts/extract_features.py",
         "scripts/evaluate_clip.py", "scripts/run_patchcore.py", "scripts/make_report.py",
         "scripts/visualize.py", "README.md", "requirements.txt"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [md("""
# Zero-Shot Industrial Anomaly Localization with CLIP (MVTec-AD)

Runs the whole project end to end on a free GPU: CLIP features, zero-/few-shot ablations,
the PatchCore baseline (anomalib), result tables, heatmaps and the failure analysis.
At the end it zips `results/`, `assets/` and the filled-in `README.md` for you to download.

**Kaggle (recommended):** *Add Input* → search **"MVTec AD"** and add the dataset ·
*Settings* → Accelerator **GPU T4** · Internet **On** · then *Run All*.

**Google Colab:** *Runtime → Change runtime type → T4 GPU*, then *Run All*. The dataset
(~4.9 GB, CC BY-NC-SA 4.0) is downloaded from MVTec's official server. By running it you
accept [MVTec's licence](https://www.mvtec.com/company/research/datasets/mvtec-ad).

Expected run time on a T4: about 15 min for CLIP and 30–60 min for PatchCore.
"""),
         code("""
import torch
assert torch.cuda.is_available(), (
    "No GPU. Kaggle: Settings > Accelerator > GPU T4. Colab: Runtime > Change runtime type > T4 GPU.")
print(torch.__version__, torch.cuda.get_device_name(0))
"""),
         code("""
import urllib.request
try:
    urllib.request.urlopen("https://huggingface.co", timeout=10)
    print("Internet OK")
except Exception as e:
    raise SystemExit("No internet. Kaggle: Settings > Internet On "
                     "(needs a phone-verified account). Error: %s" % e)
"""),
         md("Installs packages while keeping the platform's preinstalled torch/torchvision, "
            "so pip can't swap in a mismatched CUDA build."),
         code("""
import subprocess, sys, torch, torchvision
open("constraints.txt", "w").write(f"torch=={torch.__version__}\\ntorchvision=={torchvision.__version__}\\n")
pkgs = ["open_clip_torch", "anomalib[core]>=2.0", "scikit-learn", "scipy", "pandas", "matplotlib", "tqdm"]
pip = [sys.executable, "-m", "pip", "install", "-q"]
if subprocess.run(pip + ["-c", "constraints.txt"] + pkgs).returncode != 0:
    print("Pinned install failed (preinstalled torch too old?); installing without the pin.")
    subprocess.run(pip + pkgs, check=True)
    print("torch was upgraded: restart the kernel, then Run All again.")
"""),
         code("""
# If this cell fails with a numpy/binary error: Run > Restart (Kaggle) or
# Runtime > Restart session (Colab), then Run All again. Packages stay installed.
import anomalib, open_clip, sklearn
print("anomalib", anomalib.__version__, "| open_clip", open_clip.__version__)
"""),
         code("""
import os
WORK = "/kaggle/working/clip-anomaly" if os.path.isdir("/kaggle/working") else "/content/clip-anomaly"
for d in ["src", "scripts", "data", "results", "assets"]:
    os.makedirs(f"{WORK}/{d}", exist_ok=True)
os.chdir(WORK)
print(os.getcwd())
""")]

for f in FILES:
    body = (ROOT / f).read_text()
    if f == "scripts/run_patchcore.py":
        body = body.replace("num_workers=4", "num_workers=2")   # cloud VMs have 2-4 cores
    cells.append(code(f"%%writefile {f}\n{body}"))

cells += [md("## Find or download MVTec-AD"),
          code("""
import glob, hashlib, os, subprocess, urllib.request
from pathlib import Path

def find_mvtec():
    for base in ["/kaggle/input", "/content/data", "data/mvtec_raw"]:
        for hit in glob.glob(f"{base}/**/bottle/train/good", recursive=True):
            return Path(hit).parents[2]
    return None

root = find_mvtec()
if root is None:
    URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz"
    SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"   # from anomalib
    os.makedirs("data/download", exist_ok=True)
    tar = "data/download/mvtec_anomaly_detection.tar.xz"
    if not os.path.exists(tar):
        print("Downloading MVTec-AD (~4.9 GB)...")
        subprocess.run(["wget", "-q", "--show-progress", "-O", tar, URL], check=True)
    h = hashlib.sha256()
    with open(tar, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    assert h.hexdigest() == SHA256, "checksum mismatch: download is incomplete or altered"
    os.makedirs("data/mvtec_raw", exist_ok=True)
    subprocess.run(["tar", "-xf", tar, "-C", "data/mvtec_raw"], check=True)
    os.remove(tar)
    root = find_mvtec()

assert root is not None, "MVTec-AD not found"
os.makedirs("data", exist_ok=True)
if not os.path.lexists("data/mvtec"):
    os.symlink(root.resolve(), "data/mvtec")
cats = sorted(p.name for p in Path("data/mvtec").iterdir() if (p / "train" / "good").exists())
print(root, len(cats), cats)
assert len(cats) == 15
"""),
          md("## 1. CLIP features (computed once, reused by every ablation)"),
          code("!mkdir -p results assets && python scripts/extract_features.py --data data/mvtec"),
          md("## 2. Zero-shot and few-shot CLIP ablations"),
          code("!python scripts/evaluate_clip.py"),
          md("## 3. PatchCore baseline (anomalib, full normal training set)"),
          code("!python scripts/run_patchcore.py --data data/mvtec"),
          md("## 4. Tables, heatmaps, failure cases"),
          code("""
!python scripts/make_report.py
!python scripts/visualize.py
!head -20 results/worst_cases.txt
"""),
          code("""
from IPython.display import Image, Markdown, display
display(Markdown(open("results/tables.md").read()))
print(open("results/headline.txt").read())
display(Image("assets/heatmaps.png"))
display(Image("assets/failures.png"))
"""),
          md("## 5. Download the results\nUnzip `clip_anomaly_results.zip` into your repo folder: it holds `results/`, `assets/` and the filled-in `README.md`."),
          code("""
!rm -f ../clip_anomaly_results.zip && zip -qr ../clip_anomaly_results.zip results assets README.md
import os
print("zip:", os.path.abspath("../clip_anomaly_results.zip"))
try:
    from google.colab import files
    files.download("../clip_anomaly_results.zip")
except ImportError:
    import shutil
    if os.path.isdir("/kaggle/working"):
        shutil.copy("../clip_anomaly_results.zip", "/kaggle/working/clip_anomaly_results.zip")
        print("Saved to the Kaggle Output tab: clip_anomaly_results.zip")
""")]

nb = {"cells": cells, "metadata": {"accelerator": "GPU",
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "clip_anomaly_mvtec.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
