from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError


MODEL_NAME = "openai/clip-vit-base-patch32"
EMBEDDING_DIMENSION = 512


class ClipInferenceError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _load_clip():
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise ClipInferenceError(
            "CLIP dependencies are missing: install transformers and torch."
        ) from exc

    try:
        processor = CLIPProcessor.from_pretrained(
            MODEL_NAME,
            local_files_only=True,
        )
        model = CLIPModel.from_pretrained(
            MODEL_NAME,
            local_files_only=True,
        )
    except (OSError, ValueError) as exc:
        raise ClipInferenceError(
            f"The local CLIP checkpoint is unavailable: {MODEL_NAME}"
        ) from exc

    model.to(torch.device("cpu"))
    model.eval()
    return processor, model


def extract_clip_embeddings(image_paths: Sequence[Path]) -> np.ndarray:
    if not image_paths:
        raise ClipInferenceError("At least one clothing image is required.")

    images: list[Image.Image] = []
    for image_path in image_paths:
        try:
            with Image.open(image_path) as source:
                images.append(source.convert("RGB"))
        except (OSError, UnidentifiedImageError) as exc:
            raise ClipInferenceError(
                f"Invalid or unreadable clothing image: {image_path}"
            ) from exc

    processor, model = _load_clip()
    try:
        inputs = processor(images=images, return_tensors="pt")
        with torch.no_grad():
            pooled = model.vision_model(
                pixel_values=inputs["pixel_pixels"]
                if "pixel_pixels" in inputs
                else inputs["pixel_values"]
            ).pooler_output
            features = model.visual_projection(pooled)
            features = F.normalize(features, p=2, dim=1)
        embeddings = features.cpu().numpy().astype(np.float32)
    finally:
        for image in images:
            image.close()

    if embeddings.shape != (len(image_paths), EMBEDDING_DIMENSION):
        raise ClipInferenceError(
            f"CLIP returned shape {embeddings.shape}; "
            f"expected ({len(image_paths)}, {EMBEDDING_DIMENSION})."
        )
    if not np.isfinite(embeddings).all():
        raise ClipInferenceError("CLIP returned non-finite embedding values.")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.all(np.abs(norms - 1.0) <= 0.001):
        raise ClipInferenceError("CLIP returned a non-normalized embedding.")
    return embeddings
