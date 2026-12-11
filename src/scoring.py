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
    seed: int = 0


def _upsample_tokens(score: torch.Tensor) -> torch.Tensor:
    g = int(round(score.numel() ** 0.5))
    return F.interpolate(score.view(1, 1, g, g), size=(EVAL_RES, EVAL_RES),
                         mode="bilinear", align_corners=False)[0, 0]


def score_category(cache: dict, cfg: Config):
    """Returns (image_scores, maps) for every test image in the cache."""
    text = cache["text"][cfg.prompts]
    bank_emb, bank_tok = None, None
    if cfg.shots:
        idx = random.Random(cfg.seed).sample(range(len(cache["train_feats"])), cfg.shots)
        shots = [cache["train_feats"][i] for i in idx]
        bank_emb = {s: torch.cat([f["emb"][s] for f in shots]) for s in cfg.scales}
        bank_tok = {li: torch.cat([f["tokens"][li] for f in shots])
                    for li in shots[0]["tokens"]}

    img_scores, maps = [], []
    for f in cache["test_feats"]:
        parts, text_map, vis_map = [], None, None
        if cfg.use_text:
            tm = [windows_to_map(zero_shot_window_scores(f["emb"][s], text), SCALES[s], EVAL_RES)
                  for s in cfg.scales]
            text_map = torch.stack(tm).mean(0)
            parts.append(text_map)
        if cfg.shots:
            vm = [windows_to_map(memory_scores(f["emb"][s], bank_emb[s]), SCALES[s], EVAL_RES)
                  for s in cfg.scales]
            vm += [_upsample_tokens(memory_scores(f["tokens"][li], bank_tok[li]))
                   for li in bank_tok]
            vis_map = torch.stack(vm).mean(0)
            parts.append(vis_map)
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
