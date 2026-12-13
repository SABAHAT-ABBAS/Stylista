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

LAYERING_TEXT_PROMPTS = (
    (
        "outerwear",
        "a clearly layered outfit with a distinct open-front jacket, coat, blazer, "
        "cardigan, shrug or vest worn over a separately visible inner top",
    ),
    (
        "scarf",
        "a clearly layered outfit with a separate dupatta, scarf, stole or shawl "
        "draped over a separately visible top",
    ),
    (
        "none",
        "a single top or dress worn alone with no separate jacket, coat, vest, "
        "scarf or other garment layered over it",
    ),
)
STRUCTURE_PROMPTS = {
    "one-piece": (
        "a person wearing a one-piece frock dress",
        "a person wearing a one-piece maxi dress or gown",
        "a person wearing a jumpsuit",
        "a person wearing an anarkali dress",
    ),
    "two-piece": (
        "a person wearing a separate dress shirt and pants",
        "a person wearing a separate top and trousers",
        "a person wearing a shirt and jeans",
        "a person wearing a blouse and skirt",
    ),
}
GARMENT_PROMPTS = {
    "one-piece": ("frock", "dress", "maxi dress", "jumpsuit", "anarkali", "gown"),
    "top": (
        "collared dress shirt", "button-down shirt", "formal shirt", "blouse",
        "t-shirt", "striped sweater", "sweater", "cardigan", "kurta", "top",
    ),
    "bottom": ("dress pants", "trousers", "pants", "jeans", "skirt"),
}


def inspiration_text_prompts() -> tuple[str, ...]:
    structure_prompts = tuple(
        prompt for prompts in STRUCTURE_PROMPTS.values() for prompt in prompts
    )
    garment_prompts = tuple(
        f"a photo of a person wearing {garment}"
        for prompts in GARMENT_PROMPTS.values()
        for garment in prompts
    )
    return structure_prompts + garment_prompts


def normalize_color_family(value: str | None) -> tuple[str, ...]:
    aliases = {
        "beige": "brown", "burgundy": "red", "charcoal": "gray",
        "cream": "white", "grey": "gray", "ivory": "white",
        "khaki": "brown", "maroon": "red", "navy": "blue",
        "offwhite": "white", "taupe": "brown", "teal": "blue",
        "turquoise": "blue", "wine": "red", "camel": "brown",
    }
    ignored = {"dark", "light", "deep", "pale", "soft", "bright", "off"}
    tokens = (
        str(value or "").lower().replace("-", " ").replace("/", " ").split()
    )
    return tuple(dict.fromkeys(
        aliases.get(token, token)
        for token in tokens
        if token not in ignored and token
    ))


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
    layering_slots: tuple[str, ...] = ()
    structure: str = "unknown"
    garments: Mapping[str, str] = field(default_factory=dict)
    structure_scores: Mapping[str, float] = field(default_factory=dict)


def detect_layering_slots(
    upper_embedding: np.ndarray,
    prompt_embeddings: np.ndarray,
    *,
    minimum_margin: float = 0.06,
) -> tuple[str, ...]:
    """Compare the upper garment region with layer and unlayered CLIP prompts."""
    prompts = np.asarray(prompt_embeddings, dtype=np.float32)
    image = np.asarray(upper_embedding, dtype=np.float32)
    if prompts.ndim != 2 or prompts.shape[0] != len(LAYERING_TEXT_PROMPTS):
        raise ValueError("Layer prompts must provide one embedding per prompt.")
    if image.ndim != 1 or prompts.shape[1] != image.size:
        raise ValueError("Layer prompt and image embedding dimensions must match.")
    image = image / max(float(np.linalg.norm(image)), 1e-12)
    scores = prompts @ image
    unlayered_score = float(scores[-1])
    detected = []
    for (slot, _), score in zip(LAYERING_TEXT_PROMPTS[:-1], scores[:-1]):
        minimum_score = 0.27 if slot == "outerwear" else 0.24
        if (
            float(score) >= minimum_score
            and float(score) >= unlayered_score + minimum_margin
        ):
            detected.append(slot)
    return tuple(detected)


def detect_inspiration_structure(
    embeddings: Mapping[str, np.ndarray],
    text_embeddings: np.ndarray,
    *,
    fallback_silhouette: str = "unknown",
    palettes: Mapping[str, tuple[str, ...]] | None = None,
    palette_weights: Mapping[str, tuple[float, ...]] | None = None,
    palette_names: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[str, dict[str, str], dict[str, float]]:
    prompts = inspiration_text_prompts()
    text = np.asarray(text_embeddings, dtype=np.float32)
    if text.ndim != 2 or text.shape[0] != len(prompts):
        raise ValueError("Inspiration prompts returned an unexpected embedding shape.")

    prompt_index = 0
    structure_prompt_scores: dict[str, float] = {}
    for structure, values in STRUCTURE_PROMPTS.items():
        indices = list(range(prompt_index, prompt_index + len(values)))
        prompt_index += len(values)
        image = np.asarray(embeddings["whole"], dtype=np.float32)
        image = image / max(float(np.linalg.norm(image)), 1e-12)
        structure_prompt_scores[structure] = float(
            np.mean(text[indices] @ image)
        )

    structure_margin = (
        structure_prompt_scores["one-piece"]
        - structure_prompt_scores["two-piece"]
    )

    def dominant_color(region: str) -> tuple[str | None, str | None]:
        colors = (palettes or {}).get(region, ())
        names = (palette_names or {}).get(region, ())
        weights = (palette_weights or {}).get(region, ())
        if not colors:
            return None, None
        index = (
            int(np.argmax(weights[:len(colors)]))
            if weights and len(weights) >= len(colors)
            else 0
        )
        color = colors[index]
        try:
            red, green, blue = (
                int(color[offset:offset + 2], 16)
                for offset in (1, 3, 5)
            )
        except (ValueError, IndexError):
            return None, names[index] if index < len(names) else None
        return f"{red},{green},{blue}", names[index] if index < len(names) else None

    def lab(color: str) -> tuple[float, float, float]:
        red, green, blue = (int(channel) / 255 for channel in color.split(","))
        rgb = []
        for channel in (red, green, blue):
            rgb.append(
                ((channel + 0.055) / 1.055) ** 2.4
                if channel > 0.04045 else channel / 12.92
            )
        x = (rgb[0] * 0.4124 + rgb[1] * 0.3576 + rgb[2] * 0.1805) / 0.95047
        y = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722
        z = (rgb[0] * 0.0193 + rgb[1] * 0.1192 + rgb[2] * 0.9505) / 1.08883

        def transform(value: float) -> float:
            return value ** (1 / 3) if value > 0.008856 else 7.787 * value + 16 / 116

        fx, fy, fz = transform(x), transform(y), transform(z)
        return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)

    upper_color, upper_name = dominant_color("upper")
    lower_color, lower_name = dominant_color("lower")
    color_distance = (
        float(np.linalg.norm(np.asarray(lab(upper_color)) - np.asarray(lab(lower_color))))
        if upper_color and lower_color else float("inf")
    )
    upper_families = set(normalize_color_family(upper_name))
    lower_families = set(normalize_color_family(lower_name))
    color_continuity = color_distance <= 15 or (
        bool(upper_families & lower_families) and color_distance <= 24
    )
    structure = (
        "one-piece"
        if color_continuity and structure_margin >= 0.05
        else "two-piece"
    )

    garments: dict[str, str] = {}
    score_details = dict(structure_prompt_scores)
    score_details["one_piece_margin"] = structure_margin
    score_details["upper_lower_color_distance"] = (
        color_distance if np.isfinite(color_distance) else -1.0
    )
    score_details["upper_lower_color_continuity"] = float(color_continuity)
    for role, labels in GARMENT_PROMPTS.items():
        indices = list(range(prompt_index, prompt_index + len(labels)))
        prompt_index += len(labels)
        region_name = (
            "whole" if role == "one-piece"
            else "upper" if role == "top"
            else "lower"
        )
        image = np.asarray(embeddings.get(region_name, embeddings["whole"]), dtype=np.float32)
        image = image / max(float(np.linalg.norm(image)), 1e-12)
        scores = text[indices] @ image
        best_index = int(np.argmax(scores))
        garments[role] = labels[best_index]
        score_details[f"{role}_score"] = float(scores[best_index])
    return structure, garments, score_details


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
            upper_center = (
                float(np.nonzero(upper)[0].mean()) if upper is not None else None
            )
            lower_center = (
                float(np.nonzero(lower)[0].mean()) if lower is not None else None
            )
            parser_regions_valid = (
                upper is not None
                and lower is not None
                and upper_center is not None
                and lower_center is not None
                and lower_center - upper_center >= 0.08 * foreground.shape[0]
            )
            if parser_regions_valid:
                if np.logical_and(upper, lower).any():
                    split = int((upper_center + lower_center) / 2)
                    rows = np.arange(foreground.shape[0])[:, None]
                    upper = upper & (rows <= split)
                    lower = lower & (rows > split)
                separates = True
            else:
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
                if np.logical_and(upper, lower).any():
                    split = int((upper_center + lower_center) / 2)
                    rows = np.arange(foreground.shape[0])[:, None]
                    upper = upper & (rows <= split)
                    lower = lower & (rows > split)
                separates = True

        foreground_y, foreground_x = np.nonzero(foreground)
        if foreground_y.size:
            min_x, max_x = int(foreground_x.min()), int(foreground_x.max()) + 1
            min_y, max_y = int(foreground_y.min()), int(foreground_y.max()) + 1
            width, height = max_x - min_x, max_y - min_y
            core_left = min_x + int(0.22 * width)
            core_right = min_x + int(0.78 * width)
            core_top = min_y + int(0.12 * height)
            core_bottom = min_y + int(0.46 * height)
            if core_right > core_left and core_bottom > core_top:
                upper_core = np.zeros_like(foreground)
                upper_core[core_top:core_bottom, core_left:core_right] = (
                    foreground[core_top:core_bottom, core_left:core_right]
                )
                if int(upper_core.sum()) >= minimum_region_area:
                    upper = upper_core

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

        if separates:
            silhouette = "separates"
        elif full_body:
            silhouette = "full_body"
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
    from inference.clip_inference import (
        extract_clip_embeddings_from_images,
        extract_text_embeddings,
    )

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
        upper_name = "upper" if "upper" in names else "whole"
        feature_prompts = inspiration_text_prompts()
        feature_text_embeddings = extract_text_embeddings(feature_prompts)
        structure, garments, structure_scores = detect_inspiration_structure(
            {name: embedding for name, embedding in zip(names, embeddings)},
            feature_text_embeddings,
            fallback_silhouette=silhouette,
            palettes={name: regions[name].palette for name in names},
            palette_weights={
                name: regions[name].palette_weights for name in names
            },
            palette_names={
                name: regions[name].palette_names for name in names
            },
        )
        layering_prompt_embeddings = extract_text_embeddings(
            [prompt for _, prompt in LAYERING_TEXT_PROMPTS]
        )
        layering_slots = detect_layering_slots(
            embeddings[names.index(upper_name)],
            layering_prompt_embeddings,
        )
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
            layering_slots=layering_slots,
            structure=structure,
            garments=garments,
            structure_scores=structure_scores,
        )
    finally:
        for region in regions.values():
            region.image.close()
