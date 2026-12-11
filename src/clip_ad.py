"""Zero-/few-shot anomaly localization with CLIP (WinCLIP-style).

Pipeline
--------
1. Every image is cut into overlapping windows at several scales. Each window is
   resized to CLIP's input size and encoded by the CLIP image encoder, giving one
   embedding per window.
2. Zero-shot: each window embedding is compared with two text embeddings
   ("normal" and "anomalous" prompt ensembles). The softmax probability of the
   anomalous prompt is that window's score. Window scores are spread back onto the
   pixels they cover and averaged, giving a heatmap.
3. Few-shot: a memory bank is built from the same features of k normal training
   images (window embeddings + intermediate ViT patch tokens). A test feature's
   score is 1 - its max cosine similarity to the bank.

Features are extracted once and cached; all ablations reuse the cache.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image

# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
CLASS_NAMES = {
    "bottle": "bottle", "cable": "cable", "capsule": "capsule", "carpet": "carpet",
    "grid": "grid", "hazelnut": "hazelnut", "leather": "leather",
    "metal_nut": "metal nut", "pill": "pill", "screw": "screw", "tile": "tile",
    "toothbrush": "toothbrush", "transistor": "transistor", "wood": "wood",
    "zipper": "zipper",
}
CATEGORIES = list(CLASS_NAMES)

# Single prompt pair (the "naive" setting from the project spec).
SIMPLE_STATES = (["flawless {}"], ["damaged {}"])
SIMPLE_TEMPLATES = ["a photo of a {}."]

# Compositional prompt ensemble (state words x templates), as in WinCLIP.
NORMAL_STATES = ["{}", "flawless {}", "perfect {}", "unblemished {}",
                 "{} without flaw", "{} without defect", "{} without damage"]
ANOMAL_STATES = ["damaged {}", "broken {}", "{} with flaw", "{} with defect",
                 "{} with damage"]
TEMPLATES = [
    "a cropped photo of the {}.", "a cropped photo of a {}.", "a close-up photo of a {}.",
    "a close-up photo of the {}.", "a bright photo of a {}.", "a bright photo of the {}.",
    "a dark photo of the {}.", "a dark photo of a {}.", "a jpeg corrupted photo of a {}.",
    "a jpeg corrupted photo of the {}.", "a blurry photo of the {}.", "a blurry photo of a {}.",
    "a photo of a {}.", "a photo of the {}.", "a photo of a small {}.", "a photo of the small {}.",
    "a photo of a large {}.", "a photo of the large {}.",
    "a photo of the {} for visual inspection.", "a photo of a {} for visual inspection.",
    "a photo of the {} for anomaly detection.", "a photo of a {} for anomaly detection.",
]


# --------------------------------------------------------------------------- #
# Model wrapper
# --------------------------------------------------------------------------- #
@dataclass
class Scale:
    """Windows of side `win` (fraction of image) moved by `stride`."""
    name: str
    win: float
    stride: float

    def boxes(self, size: int) -> list[tuple[int, int, int, int]]:
        w = round(self.win * size)
        s = round(self.stride * size)
        starts = list(range(0, size - w + 1, s))
        if starts[-1] != size - w:
            starts.append(size - w)
        return [(y, x, y + w, x + w) for y, x in itertools.product(starts, starts)]


DEFAULT_SCALES = [
    Scale("full", 1.0, 1.0),
    Scale("s2", 1 / 2, 1 / 4),   # 3x3 windows
    Scale("s3", 1 / 3, 1 / 6),   # 5x5 windows
    Scale("s4", 1 / 4, 1 / 8),   # 7x7 windows
]


class CLIPAnomaly:
    def __init__(self, arch="ViT-B-16-plus-240", pretrained="laion400m_e32",
                 device=None, token_layers=(6, 9, 12), crop_res=480, half=None, chunk=32):
        self.device = device or ("mps" if torch.backends.mps.is_available()
                                 else "cuda" if torch.cuda.is_available() else "cpu")
        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.half = (self.device != "cpu") if half is None else half
        self.dtype = torch.float16 if self.half else torch.float32
        self.model = model.eval().to(self.device, self.dtype)
        self.chunk = chunk
        self.tokenizer = open_clip.get_tokenizer(arch)
        self.res = self.model.visual.image_size
        self.res = self.res[0] if isinstance(self.res, (tuple, list)) else self.res
        norm = [t for t in preprocess.transforms if t.__class__.__name__ == "Normalize"][0]
        self.mean = torch.tensor(norm.mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(norm.std, device=self.device).view(1, 3, 1, 1)
        self.crop_res = crop_res  # resolution windows are cropped from
        self.token_layers = token_layers
        self._tokens: dict[int, torch.Tensor] = {}
        blocks = self.model.visual.transformer.resblocks
        for li in token_layers:
            blocks[li - 1].register_forward_hook(self._hook(li))

    def _hook(self, li):
        def fn(_m, _i, out):
            self._tokens[li] = out
        return fn

    # ------------------------------------------------------------------ text
    @torch.no_grad()
    def text_embeddings(self, category: str, ensemble=True) -> torch.Tensor:
        """Returns (2, D): row 0 = normal, row 1 = anomalous."""
        name = CLASS_NAMES[category]
        states = (NORMAL_STATES, ANOMAL_STATES) if ensemble else SIMPLE_STATES
        templates = TEMPLATES if ensemble else SIMPLE_TEMPLATES
        out = []
        for state_list in states:
            prompts = [t.format(s.format(name)) for s in state_list for t in templates]
            e = self.model.encode_text(self.tokenizer(prompts).to(self.device))
            e = F.normalize(e.float(), dim=-1).mean(0)
            out.append(F.normalize(e, dim=-1))
        return torch.stack(out)

    # ----------------------------------------------------------------- image
    def load(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("RGB").resize((self.crop_res, self.crop_res),
                                                     Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0
        return x.unsqueeze(0).to(self.device)

    def _norm(self, x):
        return (x - self.mean) / self.std

    @torch.no_grad()
    def extract(self, path: str, scales=DEFAULT_SCALES) -> dict:
        """Window embeddings for every scale + patch tokens of the full image."""
        x = self.load(path)
        crops, owners = [], []
        for sc in scales:
            for (y0, x0, y1, x1) in sc.boxes(self.crop_res):
                c = x[:, :, y0:y1, x0:x1]
                crops.append(F.interpolate(c, size=(self.res, self.res), mode="bicubic",
                                           align_corners=False).clamp(0, 1))
                owners.append(sc.name)
        batch = self._norm(torch.cat(crops)).to(self.dtype)
        # Full image is crop 0 of chunk 0; keep the hooked tokens from that chunk only.
        embs, toks_full = [], None
        for i in range(0, batch.shape[0], self.chunk):
            self._tokens.clear()
            embs.append(self.model.encode_image(batch[i:i + self.chunk]).float())
            if i == 0:
                toks_full = dict(self._tokens)
        emb = F.normalize(torch.cat(embs), dim=-1)
        feats = {"emb": {}}
        for sc in scales:
            idx = [i for i, o in enumerate(owners) if o == sc.name]
            feats["emb"][sc.name] = emb[idx].cpu().half()
        toks = {}
        n0 = min(self.chunk, batch.shape[0])
        for li, t in toks_full.items():
            if t.shape[0] != n0:                  # (seq, batch, dim) layout
                t = t.permute(1, 0, 2)
            toks[li] = F.normalize(t[0, 1:].float(), dim=-1).cpu().half()  # drop CLS
        feats["tokens"] = toks
        return feats


# --------------------------------------------------------------------------- #
# Scoring (pure tensor ops on cached features)
# --------------------------------------------------------------------------- #
def windows_to_map(scores: torch.Tensor, scale: Scale, size: int) -> torch.Tensor:
    """Average window scores onto a size x size pixel grid."""
    acc = torch.zeros(size, size)
    cnt = torch.zeros(size, size)
    for s, (y0, x0, y1, x1) in zip(scores, scale.boxes(size)):
        acc[y0:y1, x0:x1] += s
        cnt[y0:y1, x0:x1] += 1
    return acc / cnt.clamp(min=1)


def zero_shot_window_scores(emb: torch.Tensor, text: torch.Tensor, temp=100.0):
    """emb (N, D), text (2, D) -> P(anomalous) per window, shape (N,)."""
    logits = temp * emb.float() @ text.T
    return logits.softmax(-1)[:, 1]


def memory_scores(query: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """1 - max cosine similarity of each query row to the memory bank."""
    sim = query.float() @ bank.float().T
    return 1.0 - sim.max(dim=1).values
