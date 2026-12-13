"""Garment-only extraction for the styled-look composer (free, local).

1. Background removal (rembg u2net) gives crisp edges of "everything in front".
2. A clothing-parsing model (rembg u2net_cloth_seg: upper body / lower body /
   full body) keeps only the garment: legs, arms, faces, shoes, hangers, stands
   and stickers are dropped.
3. Thin structures (hanger hooks, wires, dress-form poles) are removed with a
   morphological opening; leftover blobs are dropped.
4. Small holes left inside the garment (where a hand, strap or hanger bar
   covered it) are filled with LaMa, a free AI inpainting model.
"""
from __future__ import annotations

import io
import logging
import os
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

logger = logging.getLogger(__name__)

LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
LAMA_PATH = Path(os.getenv("STYLISTA_MODEL_CACHE", Path.home() / ".cache" / "stylista")) / "big-lama.pt"

UPPER, LOWER, FULL = 0, 1, 2
SLOT_PARTS = {
    "top": (UPPER, FULL), "longTop": (UPPER, FULL), "layer": (UPPER, FULL),
    "bottom": (LOWER,), "body": (FULL, UPPER, LOWER),
}


@lru_cache(maxsize=2)
def _session(name: str):
    from rembg import new_session

    return new_session(name)


def _foreground_alpha(image: Image.Image) -> np.ndarray:
    from rembg import remove

    cut = remove(image, session=_session("u2net"), post_process_mask=True)
    return np.asarray(cut.convert("RGBA"))[..., 3].astype(np.float32) / 255.0


def _clothing_mask(image: Image.Image, slot: str) -> np.ndarray | None:
    parts = SLOT_PARTS.get(slot)
    if not parts:
        return None
    try:
        masks = _session("u2net_cloth_seg").predict(image)
    except Exception:
        logger.info("Clothing segmentation unavailable")
        return None
    arrays = [np.asarray(m.convert("L").resize(image.size)) > 127 for m in masks]
    chosen = np.zeros(arrays[0].shape, dtype=bool)
    for part in parts:
        if part < len(arrays):
            chosen |= arrays[part]
    if chosen.mean() < 0.015:  # model found nothing useful (e.g. odd flat-lay)
        union = np.zeros_like(chosen)
        for array in arrays:
            union |= array
        chosen = union if union.mean() >= 0.015 else None
    return chosen


def _download_lama() -> None:
    if not LAMA_PATH.is_file():
        LAMA_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = LAMA_PATH.with_suffix(".part")
        urllib.request.urlretrieve(LAMA_URL, temporary)  # ~200 MB, once
        temporary.replace(LAMA_PATH)


def download_models() -> None:
    """Fetch the free model files in the background (no memory used)."""
    _download_lama()
    try:
        from rembg.sessions import sessions_class

        for cls in sessions_class:
            if cls.name() == "u2net_cloth_seg":
                cls.download_models()
    except Exception:
        logger.info("Clothing-parser download deferred to first use")


@lru_cache(maxsize=1)
def _lama():
    import torch

    _download_lama()
    model = torch.jit.load(str(LAMA_PATH), map_location="cpu")
    model.eval()
    return model


def inpaint(rgb: np.ndarray, hole: np.ndarray, max_side: int = 512) -> np.ndarray:
    """Fill `hole` (bool HxW) in `rgb` (uint8 HxWx3) with LaMa; returns uint8."""
    import torch

    model = _lama()
    h, w = hole.shape
    scale = min(1.0, max_side / max(h, w))
    small = Image.fromarray(rgb).resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.LANCZOS)
    small_mask = Image.fromarray((hole * 255).astype(np.uint8)).resize(small.size, Image.NEAREST)
    sh, sw = small.size[1], small.size[0]
    ph, pw = (8 - sh % 8) % 8, (8 - sw % 8) % 8
    img = np.pad(np.asarray(small, dtype=np.float32) / 255.0, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
    msk = np.pad((np.asarray(small_mask) > 127).astype(np.float32), ((0, ph), (0, pw)), mode="symmetric")
    with torch.inference_mode():
        out = model(
            torch.from_numpy(img.transpose(2, 0, 1))[None],
            torch.from_numpy(msk)[None, None],
        )[0].permute(1, 2, 0).numpy()
    out = np.clip(out[:sh, :sw] * 255, 0, 255).astype(np.uint8)
    filled = np.asarray(Image.fromarray(out).resize((w, h), Image.LANCZOS))
    result = rgb.copy()
    result[hole] = filled[hole]
    return result


def _skin(rgb: np.ndarray) -> np.ndarray:
    """Rough skin-tone mask in YCrCb (works across light to dark skin)."""
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    cr = 0.5 * r - 0.4187 * g - 0.0813 * b + 128
    cb = -0.1687 * r - 0.3313 * g + 0.5 * b + 128
    return (cr > 135) & (cr < 175) & (cb > 85) & (cb < 130)


def extract_garment(image_bytes: bytes, slot: str, use_ai_fill: bool = True) -> Image.Image:
    """RGBA cut-out of only the garment, cropped tight."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
    image.thumbnail((1000, 1000))
    rgb = np.asarray(image).copy()
    alpha = _foreground_alpha(image)
    if (alpha > 0.35).mean() < 0.02:  # nothing found: treat the whole photo as the garment
        alpha = np.ones_like(alpha)
    original = alpha.copy()

    worn = False
    clothing = _clothing_mask(image, slot)
    if clothing is not None:
        grown = ndimage.binary_dilation(clothing, iterations=max(6, int(0.015 * max(image.size))))
        front = alpha > 0.35
        removed = front & ~grown
        # A plausible clothing mask can restore light fabric omitted by the
        # background remover; on worn photos it also excludes nearby skin.
        skin = _skin(rgb)
        worn = bool(removed.any()) and skin[removed].mean() > 0.25
        parser_area = int(clothing.sum())
        parser_overlap = int((clothing & front).sum()) / max(1, parser_area)
        parser_is_plausible = (
            0.02 * alpha.size <= parser_area <= 0.8 * alpha.size
            and parser_overlap >= 0.30
        )
        if worn or parser_is_plausible:
            # Follow the parser tightly (shoes, hands and legs right next to
            # the garment go too), restoring fabric pixels missed by the
            # background remover with a soft parser edge.
            tight = ndimage.binary_dilation(clothing, iterations=3).astype(np.float32)
            alpha = np.maximum(alpha, ndimage.gaussian_filter(tight, 2))

    solid = alpha > 0.35
    # Remove only thin non-fabric structures: a hanger hook/bar at the top or a
    # stand pole reaching the bottom edge. Fabric edges, fringes, ties and
    # straps elsewhere are left exactly as cut.
    radius = max(3, int(0.03 * max(image.size)))
    opened = ndimage.binary_opening(solid, structure=np.ones((radius, radius)), iterations=1)
    thin = solid & ~ndimage.binary_dilation(opened, iterations=2)
    garment_area = max(1, solid.sum())
    rows = np.flatnonzero(solid.any(axis=1))
    if rows.size and thin.any():
        top_zone = rows[0] + 0.2 * (rows[-1] - rows[0])
        labels, count = ndimage.label(thin)
        for index, region in enumerate(ndimage.find_objects(labels), start=1):
            if region is None:
                continue
            small = (labels[region] == index).sum() < 0.04 * garment_area
            hanger = region[0].start <= rows[0] + 2 and region[0].stop <= top_zone  # the topmost bit
            pole = region[0].stop >= rows[-1] - 2 and region[0].start >= rows[-1] - 0.35 * (rows[-1] - rows[0])
            if small and (hanger or pole):
                alpha = np.where(labels == index, 0.0, alpha)
    # Drop specks and stickers far smaller than the garment (keeps separate
    # pieces like both trouser legs or a detached sleeve).
    labels, count = ndimage.label(alpha > 0.35)
    if count > 1:
        sizes = ndimage.sum(np.ones_like(alpha), labels, range(1, count + 1))
        minimum_component_area = max(16, int(0.0002 * alpha.size))
        keep = np.isin(
            labels,
            1 + np.flatnonzero(sizes >= minimum_component_area),
        )
        alpha = np.where(keep | (alpha <= 0.35), alpha, 0.0)
        alpha = np.where(ndimage.binary_dilation(keep, iterations=2), alpha, 0.0)
    opened = alpha > 0.35

    # Holes inside the garment silhouette (covered by a hand, strap, hanger bar).
    if use_ai_fill and opened.any():
        silhouette = ndimage.binary_fill_holes(opened)
        holes = silhouette & ~(alpha > 0.35)
        labels, count = ndimage.label(holes)
        if count:
            garment_area = silhouette.sum()
            sizes = ndimage.sum(holes, labels, range(1, count + 1))
            # Only small gaps: big holes are real openings (necklines, between legs).
            small = np.isin(labels, 1 + np.flatnonzero((sizes > 20) & (sizes < 0.03 * garment_area)))
            # Keep the hijab face opening and gaps between trouser legs open.
            if small.any():
                try:
                    rgb = inpaint(rgb, ndimage.binary_dilation(small, iterations=2))
                    alpha = np.where(small, 1.0, alpha)
                except Exception:
                    logger.info("AI fill unavailable; leaving small gaps")

    if (alpha > 0.35).sum() < 0.25 * max(1, (original > 0.35).sum()):
        alpha = original  # extraction lost most of the item: keep the plain cut-out
    rgba = np.dstack([rgb, (alpha * 255).astype(np.uint8)])
    out = Image.fromarray(rgba, "RGBA")
    box = out.getchannel("A").point(lambda v: 255 if v > 1 else 0).getbbox()
    return out.crop(box) if box else out
