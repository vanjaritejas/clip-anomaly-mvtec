"""Turn cached CLIP features into anomaly maps and image scores for one config."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

from clip_ad import DEFAULT_SCALES, memory_scores, windows_to_map, zero_shot_window_scores

EVAL_RES = 240          # maps and masks are compared at CLIP's input resolution
SCALES = {s.name: s for s in DEFAULT_SCALES}
WINDOW_SCALES = ["s2", "s3", "s4"]


@dataclass
class Config:
    name: str
    prompts: str = "ensemble"                  # "simple" | "ensemble"
    scales: list[str] = field(default_factory=lambda: list(WINDOW_SCALES))
    shots: int = 0                             # 0 = zero-shot
    use_text: bool = True                      # include zero-shot text map
    fusion: str = "mean"                       # "mean" | "calibrated" (text + visual only)
    seed: int = 0


def _upsample_tokens(score: torch.Tensor) -> torch.Tensor:
    g = int(round(score.numel() ** 0.5))
    return F.interpolate(score.view(1, 1, g, g), size=(EVAL_RES, EVAL_RES),
                         mode="bilinear", align_corners=False)[0, 0]


def _memory_scores_excl_self(query: torch.Tensor) -> torch.Tensor:
    """1 - max cosine similarity of each row to the *other* rows of the same image."""
    sim = query.float() @ query.float().T
    sim.fill_diagonal_(-1.0)
    return 1.0 - sim.max(dim=1).values


def _text_map(f, text, scales):
    tm = [windows_to_map(zero_shot_window_scores(f["emb"][s], text), SCALES[s], EVAL_RES)
          for s in scales]
    return torch.stack(tm).mean(0)


def _visual_map(f, bank_emb, bank_tok, scales):
    """bank_* = None scores each feature against the other features of the same image."""
    def mem(q, b):
        return _memory_scores_excl_self(q) if b is None else memory_scores(q, b)
    vm = [windows_to_map(mem(f["emb"][s], bank_emb and bank_emb[s]), SCALES[s], EVAL_RES)
          for s in scales]
    vm += [_upsample_tokens(mem(f["tokens"][li], bank_tok and bank_tok[li]))
           for li in f["tokens"]]
    return torch.stack(vm).mean(0)


def _banks(shots, scales):
    return ({s: torch.cat([f["emb"][s] for f in shots]) for s in scales},
            {li: torch.cat([f["tokens"][li] for f in shots]) for li in shots[0]["tokens"]})


def _normal_stats(shots, text, scales):
    """Mean/std of the smoothed text and visual maps on the normal shot images only.

    Visual maps of the shots are leave-one-out: each shot is scored against the
    other shots (k >= 2) or, for k = 1, against its own other windows/patches.
    No test image or mask is used.
    """
    tvals, vvals = [], []
    for i, f in enumerate(shots):
        tvals.append(gaussian_filter(_text_map(f, text, scales).numpy(), sigma=4))
        others = shots[:i] + shots[i + 1:]
        be, bt = _banks(others, scales) if others else (None, None)
        vvals.append(gaussian_filter(_visual_map(f, be, bt, scales).numpy(), sigma=4))
    t, v = np.stack(tvals), np.stack(vvals)
    return (t.mean(), t.std() + 1e-8), (v.mean(), v.std() + 1e-8)


def score_category(cache: dict, cfg: Config):
    """Returns (image_scores, maps) for every test image in the cache."""
    text = cache["text"][cfg.prompts]
    bank_emb = bank_tok = stats = None
    if cfg.shots:
        idx = random.Random(cfg.seed).sample(range(len(cache["train_feats"])), cfg.shots)
        shots = [cache["train_feats"][i] for i in idx]
        bank_emb, bank_tok = _banks(shots, cfg.scales)
        if cfg.fusion == "calibrated":
            stats = _normal_stats(shots, text, cfg.scales)

    img_scores, maps = [], []
    for f in cache["test_feats"]:
        if stats is not None:
            # Calibrated fusion: put both maps on the scale of normal-image statistics
            # (z-scores), then average. Image score = peak of the fused map.
            (tm, ts), (vm, vs) = stats
            t = gaussian_filter(_text_map(f, text, cfg.scales).numpy(), sigma=4)
            v = gaussian_filter(_visual_map(f, bank_emb, bank_tok, cfg.scales).numpy(), sigma=4)
            amap = 0.5 * (t - tm) / ts + 0.5 * (v - vm) / vs
            img_scores.append(float(amap.max()))
            maps.append(amap.astype(np.float32))
            continue

        parts = []
        if cfg.use_text:
            parts.append(_text_map(f, text, cfg.scales))
        if cfg.shots:
            parts.append(_visual_map(f, bank_emb, bank_tok, cfg.scales))
        amap = gaussian_filter(torch.stack(parts).mean(0).numpy(), sigma=4)

        # Image score: global zero-shot score blended with the map's peak.
        glob = zero_shot_window_scores(f["emb"]["full"], text).item() if cfg.use_text else None
        peak = float(amap.max())
        img_scores.append(peak if glob is None else 0.5 * glob + 0.5 * peak)
        maps.append(amap.astype(np.float32))
    return np.array(img_scores), np.stack(maps)


def load_mask(path: str | None) -> np.ndarray:
    if path is None:
        return np.zeros((EVAL_RES, EVAL_RES), dtype=np.uint8)
    m = Image.open(path).convert("L").resize((EVAL_RES, EVAL_RES), Image.NEAREST)
    return (np.asarray(m) > 127).astype(np.uint8)


def evaluate(cache: dict, scores: np.ndarray, maps: np.ndarray, masks: np.ndarray) -> dict:
    labels = np.array([it["label"] for it in cache["test"]])
    return {
        "image_auroc": roc_auc_score(labels, scores),
        "pixel_auroc": roc_auc_score(masks.ravel(), maps.ravel()),
    }
