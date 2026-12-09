"""Foreground- and region-aware features for full-look inspiration photos."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from preprocessing.extract_colors import extract_dominant_colors_from_pixels

logger = logging.getLogger(__name__)


class InspirationFeatureError(RuntimeError):
    pass


@dataclass(frozen=True)
class InspirationRegion:
    image: Image.Image
    palette: tuple[str, ...]
    palette_weights: tuple[float, ...] = ()
    palette_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class InspirationFeatures:
    embeddings: Mapping[str, np.ndarray]
    palettes: Mapping[str, tuple[str, ...]]
    silhouette: str
    style: str | None = None
    formality: float | None = None
    palette_weights: Mapping[str, tuple[float, ...]] = field(default_factory=dict)
    palette_names: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def _mask_array(mask: np.ndarray | None, size: tuple[int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    array = np.asarray(mask)
    if array.shape != (size[1], size[0]):
        mask_image = Image.fromarray((array > 0).astype(np.uint8) * 255)
        try:
            array = np.asarray(mask_image.resize(size, Image.Resampling.NEAREST))
        finally:
            mask_image.close()
    return array > 0


def _masked_region(
    rgb: np.ndarray,
    mask: np.ndarray,
) -> InspirationRegion | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < 16:
        return None
    crop = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    crop_mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    masked_pixels = crop[crop_mask]
    if len(masked_pixels) > 50_000:
        indices = np.random.default_rng(42).choice(
            len(masked_pixels), size=50_000, replace=False
        )
        masked_pixels = masked_pixels[indices]
    colors = extract_dominant_colors_from_pixels(masked_pixels, number_of_colors=8)
    white_background = np.full(crop.shape, 255, dtype=np.uint8)
    white_background[crop_mask] = crop[crop_mask]
    weights = np.asarray(
        [max(0.0, float(color.get("percentage", 0.0))) for color in colors],
        dtype=np.float32,
    )
    if float(weights.sum()) <= 0:
        weights.fill(1.0 / len(weights))
    else:
        weights /= weights.sum()
    return InspirationRegion(
        image=Image.fromarray(white_background, "RGB"),
        palette=tuple(color["hex"] for color in colors),
        palette_weights=tuple(float(weight) for weight in weights),
        palette_names=tuple(color["name"] for color in colors),
    )


def regions_from_masks(
    image: Image.Image,
    foreground_mask: np.ndarray,
    *,
    upper_mask: np.ndarray | None = None,
    lower_mask: np.ndarray | None = None,
    full_mask: np.ndarray | None = None,
) -> tuple[dict[str, InspirationRegion], str]:
    """Build CLIP crops and garment-only palettes from already detected masks."""
    source = ImageOps.exif_transpose(image).convert("RGB")
    try:
        rgb = np.asarray(source)
        size = source.size
        foreground = _mask_array(foreground_mask, size)
        if foreground is None:
            foreground = np.ones(rgb.shape[:2], dtype=bool)
        if int(foreground.sum()) < 16:
            foreground = np.ones(rgb.shape[:2], dtype=bool)

        upper = _mask_array(upper_mask, size)
        lower = _mask_array(lower_mask, size)
        full = _mask_array(full_mask, size)

        minimum_detected_area = max(16, int(0.01 * foreground.size))
        edge = max(1, int(0.03 * min(size)))
        border = np.concatenate((
            rgb[:edge].reshape(-1, 3),
            rgb[-edge:].reshape(-1, 3),
            rgb[:, :edge].reshape(-1, 3),
            rgb[:, -edge:].reshape(-1, 3),
        ))
        background_color = np.median(border, axis=0)
        border_spread = np.median(np.linalg.norm(
            border.astype(np.float32) - background_color,
            axis=1,
        ))
        if border_spread <= 20:
            from scipy import ndimage

            foreground_by_color = np.linalg.norm(
                rgb.astype(np.float32) - background_color,
                axis=2,
            ) > 24

            def recover_small_segment(mask: np.ndarray | None) -> np.ndarray | None:
                if mask is None or int(mask.sum()) >= minimum_detected_area:
                    return mask
                seeds = mask & foreground_by_color
                if int(seeds.sum()) < 16:
                    return mask
                grown = ndimage.binary_propagation(
                    seeds,
                    structure=np.ones((3, 3), dtype=bool),
                    mask=foreground_by_color,
                )
                grown_area = int(grown.sum())
                if (
                    grown_area > 2 * int(mask.sum())
                    and grown_area <= 0.35 * foreground.size
                ):
                    return grown
                return mask

            upper = recover_small_segment(upper)
            lower = recover_small_segment(lower)
            full = recover_small_segment(full)

        # A clothing parser can recover pale garments missed by foreground
        # removal, but tiny misclassified patches should not become whole looks.
        accepted_masks = []
        for mask in (upper, lower, full):
            if mask is not None and int(mask.sum()) >= minimum_detected_area:
                accepted_masks.append(mask)
        if accepted_masks:
            foreground = np.logical_or.reduce([foreground, *accepted_masks])

        foreground_area = max(1, int(foreground.sum()))
        minimum_region_area = max(16, int(0.025 * foreground_area))

        def useful(mask: np.ndarray | None) -> np.ndarray | None:
            if mask is None:
                return None
            masked = mask & foreground
            return masked if int(masked.sum()) >= minimum_region_area else None

        upper = useful(upper)
        lower = useful(lower)
        full = useful(full)
        full_area = int(full.sum()) if full is not None else 0
        upper_area = int(upper.sum()) if upper is not None else 0
        lower_area = int(lower.sum()) if lower is not None else 0
        full_body = (
            full is not None
            and full_area >= 0.2 * foreground_area
            and full_area >= 0.35 * max(1, upper_area + lower_area)
        )
        separates = False
        finishing = None

        if full_body:
            finishing_masks = []
            for candidate in (upper, lower):
                if candidate is None:
                    continue
                candidate_area = int(candidate.sum())
                overlap = int(np.logical_and(candidate, full).sum())
                candidate_y, candidate_x = np.nonzero(candidate)
                full_y, full_x = np.nonzero(full)
                candidate_center = np.array(
                    [candidate_y.mean(), candidate_x.mean()]
                )
                full_center = np.array([full_y.mean(), full_x.mean()])
                separated = (
                    candidate_area >= minimum_region_area
                    and overlap <= 0.2 * candidate_area
                    and np.linalg.norm(candidate_center - full_center)
                    >= 0.08 * max(size)
                )
                if separated:
                    finishing_masks.append(candidate & ~full)
            if finishing_masks:
                finishing = np.logical_or.reduce(finishing_masks)
            ys = np.flatnonzero(full.any(axis=1))
            split = int(ys[0] + 0.48 * max(1, ys[-1] - ys[0] + 1))
            rows = np.arange(foreground.shape[0])[:, None]
            upper = full & (rows <= split)
            lower = full & (rows > split)
        else:
            upper_center = (
                float(np.nonzero(upper)[0].mean()) if upper is not None else None
            )
            lower_center = (
                float(np.nonzero(lower)[0].mean()) if lower is not None else None
            )
            ordered_regions = (
                upper is not None
                and lower is not None
                and upper_center is not None
                and lower_center is not None
                and lower_center - upper_center >= 0.08 * foreground.shape[0]
            )
            if not ordered_regions:
                ys = np.flatnonzero(foreground.any(axis=1))
                split = int(ys[0] + 0.5 * max(1, ys[-1] - ys[0] + 1))
                rows = np.arange(foreground.shape[0])[:, None]
                upper = foreground & (rows <= split)
                lower = foreground & (rows > split)
            else:
                separates = True

        region_masks = {
            "whole": foreground,
            "upper": upper,
            "lower": lower,
            "finishing": finishing,
        }
        regions = {}
        for name, mask in region_masks.items():
            region = _masked_region(rgb, mask) if mask is not None else None
            if region:
                regions[name] = region

        if full_body:
            silhouette = "full_body"
        elif separates:
            silhouette = "separates"
        else:
            silhouette = "unknown"
        return regions, silhouette
    finally:
        source.close()


def extract_inspiration_regions(image_path: Path) -> tuple[dict[str, InspirationRegion], str]:
    """Remove photo background, then segment upper/lower/full garment regions."""
    try:
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Could not read inspiration image: {image_path}") from exc

    try:
        from rembg import remove
        from inference.garment_extraction import _session

        isolated = remove(image, session=_session("u2net"), post_process_mask=True)
        try:
            foreground = np.asarray(isolated.convert("RGBA"))[..., 3] >= 128
        finally:
            isolated.close()
        try:
            masks = _session("u2net_cloth_seg").predict(image)
        except (ImportError, OSError, RuntimeError, ValueError, MemoryError) as exc:
            logger.info("Clothing-region segmentation unavailable for inspiration photo: %s", exc)
            return regions_from_masks(image, foreground)

        parsed = []
        for mask in masks:
            try:
                parsed.append(
                    np.asarray(
                        mask.convert("L").resize(image.size, Image.Resampling.NEAREST)
                    ) >= 128
                )
            finally:
                mask.close()
        upper = parsed[0] if len(parsed) > 0 else None
        lower = parsed[1] if len(parsed) > 1 else None
        full = parsed[2] if len(parsed) > 2 else None
        return regions_from_masks(
            image,
            foreground,
            upper_mask=upper,
            lower_mask=lower,
            full_mask=full,
        )
    except (ImportError, OSError, RuntimeError, ValueError, MemoryError) as exc:
        raise InspirationFeatureError(
            "Could not isolate the outfit from its background. Check the image and "
            "foreground-segmentation model, then try again."
        ) from exc
    finally:
        image.close()


def extract_inspiration_features(image_path: Path) -> InspirationFeatures:
    from inference.clip_inference import extract_clip_embeddings_from_images

    regions, silhouette = extract_inspiration_regions(image_path)
    names = list(regions)
    try:
        embeddings = extract_clip_embeddings_from_images(
            [regions[name].image for name in names],
            preserve_frame=True,
        )
    except MemoryError as exc:
        for region in regions.values():
            region.image.close()
        raise InspirationFeatureError(
            "The inspiration photo is too large to analyze. Try a smaller image."
        ) from exc
    try:
        return InspirationFeatures(
            embeddings={name: embedding for name, embedding in zip(names, embeddings)},
            palettes={name: regions[name].palette for name in names},
            silhouette=silhouette,
            palette_weights={
                name: regions[name].palette_weights for name in names
            },
            palette_names={
                name: regions[name].palette_names for name in names
            },
        )
    finally:
        for region in regions.values():
            region.image.close()
