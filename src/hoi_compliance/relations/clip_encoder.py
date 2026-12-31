"""Frozen CLIP image encoder and crop helpers (optional vision dependency)."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


def clip_crop(image: Image.Image, box: Sequence[float], pad: float = 0.05) -> Image.Image | None:
    """Crop a padded RGB region from an image; return None for degenerate boxes."""
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None
    x1, y1 = max(0.0, x1 - pad * w), max(0.0, y1 - pad * h)
    x2, y2 = min(float(image.width), x2 + pad * w), min(float(image.height), y2 + pad * h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return image.crop((int(x1), int(y1), int(max(x1 + 1, x2)), int(max(y1 + 1, y2)))).convert("RGB")


class ClipEncoder:
    """Thin wrapper around Hugging Face CLIP with L2-normalized outputs."""

    def __init__(
        self,
        model_id: str = DEFAULT_CLIP_MODEL,
        device: str | None = None,
        local_files_only: bool = True,
        use_fp16: bool = False,
    ):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.model_id = model_id
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.use_fp16 = bool(use_fp16 and str(device).startswith("cuda"))
        model = CLIPModel.from_pretrained(model_id, local_files_only=local_files_only).to(device).eval()
        if self.use_fp16:
            model = model.half()
        self.model = model
        self.processor = CLIPProcessor.from_pretrained(model_id, local_files_only=local_files_only)

    def encode(self, images: Sequence[Image.Image], batch_size: int = 64) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch = self.processor(images=list(images[start:start + batch_size]), return_tensors="pt")
                pixel = batch["pixel_values"].to(self.device)
                if self.use_fp16:
                    pixel = pixel.half()
                feats = self.model.get_image_features(pixel_values=pixel).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-9)
                out.append(feats.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 512), dtype=np.float32)

    def encode_text(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = self.processor(
                    text=list(texts[start:start + batch_size]), return_tensors="pt",
                    padding=True, truncation=True,
                )
                feats = self.model.get_text_features(
                    input_ids=batch["input_ids"].to(self.device),
                    attention_mask=batch["attention_mask"].to(self.device),
                )
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-9)
                out.append(feats.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 512), dtype=np.float32)


def open_image(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")
