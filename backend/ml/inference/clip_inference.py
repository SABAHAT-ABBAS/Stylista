from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps, UnidentifiedImageError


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

    def _from_pretrained(local_only: bool):
        return (
            CLIPProcessor.from_pretrained(MODEL_NAME, local_files_only=local_only),
            CLIPModel.from_pretrained(MODEL_NAME, local_files_only=local_only),
        )

    try:
        processor, model = _from_pretrained(True)
    except (OSError, ValueError):
        # First run on a new machine: download the checkpoint once (~600 MB),
        # after which it is served from the local Hugging Face cache.
        try:
            processor, model = _from_pretrained(False)
        except (OSError, ValueError) as exc:
            raise ClipInferenceError(
                f"The CLIP checkpoint {MODEL_NAME} is not cached and could not "
                "be downloaded. Connect to the internet once and try again."
            ) from exc

    model.to(torch.device("cpu"))
    model.eval()
    return processor, model


def extract_clip_embeddings(
    image_paths: Sequence[Path],
    *,
    preserve_frame: bool = False,
) -> np.ndarray:
    if not image_paths:
        raise ClipInferenceError("At least one clothing image is required.")

    images: list[Image.Image] = []
    for image_path in image_paths:
        try:
            with Image.open(image_path) as source:
                images.append(ImageOps.exif_transpose(source).copy())
        except (OSError, UnidentifiedImageError) as exc:
            raise ClipInferenceError(
                f"Invalid or unreadable clothing image: {image_path}"
            ) from exc

    try:
        return extract_clip_embeddings_from_images(
            images,
            preserve_frame=preserve_frame,
        )
    finally:
        for image in images:
            image.close()


def extract_clip_embeddings_from_images(
    images: Sequence[Image.Image],
    *,
    preserve_frame: bool = False,
    trim_transparent: bool = False,
) -> np.ndarray:
    if not images:
        raise ClipInferenceError("At least one clothing image is required.")

    rgb_images = []
    for image in images:
        rgba = image.convert("RGBA")
        if trim_transparent:
            alpha = rgba.getchannel("A")
            visible = alpha.point(lambda value: 255 if value > 20 else 0)
            box = visible.getbbox()
            visible.close()
            alpha.close()
            if box:
                cropped = rgba.crop(box)
                rgba.close()
                rgba = cropped
        rgb = Image.new("RGB", rgba.size, "white")
        alpha = rgba.getchannel("A")
        try:
            rgb.paste(rgba, mask=alpha)
        finally:
            alpha.close()
            rgba.close()
        if preserve_frame:
            rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)
            side = max(rgb.size)
            square = Image.new("RGB", (side, side), "white")
            square.paste(
                rgb,
                ((side - rgb.width) // 2, (side - rgb.height) // 2),
            )
            rgb.close()
            rgb = square
        rgb_images.append(rgb)
    processor, model = _load_clip()
    try:
        inputs = processor(images=rgb_images, return_tensors="pt")
        with torch.no_grad():
            pooled = model.vision_model(
                pixel_values=inputs["pixel_pixels"]
                if "pixel_pixels" in inputs
                else inputs["pixel_values"]
            ).pooler_output
            features = model.visual_projection(pooled)
            features = F.normalize(features, p=2, dim=1)
        embeddings = features.cpu().numpy().astype(np.float32)
    except MemoryError as exc:
        raise ClipInferenceError(
            "The image set is too large to analyze with the available memory."
        ) from exc
    finally:
        for image in rgb_images:
            image.close()

    if embeddings.shape != (len(images), EMBEDDING_DIMENSION):
        raise ClipInferenceError(
            f"CLIP returned shape {embeddings.shape}; "
            f"expected ({len(images)}, {EMBEDDING_DIMENSION})."
        )
    if not np.isfinite(embeddings).all():
        raise ClipInferenceError("CLIP returned non-finite embedding values.")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.all(np.abs(norms - 1.0) <= 0.001):
        raise ClipInferenceError("CLIP returned a non-normalized embedding.")
    return embeddings


@lru_cache(maxsize=256)
def _text_embedding_cached(text: str) -> tuple[float, ...]:
    processor, model = _load_clip()
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    with torch.no_grad():
        pooled = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        ).pooler_output
        features = model.text_projection(pooled)
        features = F.normalize(features, p=2, dim=1)
    return tuple(float(v) for v in features[0].cpu().numpy())


def extract_text_embeddings(texts: Sequence[str]) -> np.ndarray:
    """L2-normalised CLIP text embeddings, shape (len(texts), 512)."""
    if not texts:
        raise ClipInferenceError("At least one text prompt is required.")
    return np.asarray(
        [_text_embedding_cached(str(text)) for text in texts], dtype=np.float32
    )
