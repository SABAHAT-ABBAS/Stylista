"""Stage 1: Stratified 500-Image Foreground Colour Extraction Benchmark.

Compares four colour extraction methods on exactly 500 stratified Polyvore items:
  1. raw                   - Raw image colour extraction (baseline color_full_v2 method)
  2. rembg_u2net           - rembg U2Net foreground segmentation + RGBA dominant colours
  3. rembg_u2netp          - rembg U2NetP lightweight segmentation + RGBA dominant colours
  4. border_white_fallback - Border-connected near-white studio background masking with
                             rembg U2NetP fallback for non-white/degenerate masks

Strictly read-only with respect to all existing models, datasets, and feature files.
Saves versioned outputs to backend/ml/evaluation/stage1_color_benchmark_500_v1/.
"""

from __future__ import annotations

import csv
import ctypes
import gc
import io
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from ctypes import wintypes
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import label as ndimage_label
from sklearn.metrics import roc_auc_score

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))

from features.color_compatibility import calculate_color_compatibility
from inference.structural_validation import validate_outfit_structure
from preprocessing.extract_colors import (
    MAX_IMAGE_SIZE,
    extract_dominant_colors,
    extract_dominant_colors_from_pixels,
    extract_dominant_colors_from_rgba,
    rgb_to_hsv,
)

DERIVED_V2 = ML_DIR / "datasets" / "derived_v2"
META_PATH = ML_DIR / "datasets" / "polyvore_item_metadata.json"
IMAGES_DIR = ML_DIR / "datasets" / "required_images"
OUTPUT_DIR = ML_DIR / "evaluation" / "stage1_color_benchmark_500_v1"

TARGET_ITEM_COUNT = 500
FULL_DATASET_IMAGE_COUNT = 152_785
RANDOM_SEED = 42

# Border-connected near-white studio background thresholds
BORDER_WHITE_SAT_MAX = 15.0
BORDER_WHITE_VAL_MIN = 88.0
BORDER_WHITE_FRACTION_MIN = 0.80
BORDER_MASK_FG_RATIO_MIN = 0.05
BORDER_MASK_FG_RATIO_MAX = 0.98

# Near-white background contamination metric (matches Stage 0 / full-dataset audit)
CONTAMINATION_SAT_MAX = 15.0
CONTAMINATION_VAL_MIN = 85.0


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_memory_mb() -> dict[str, float]:
    """Return current and peak working set (RSS) in MB on Windows."""
    try:
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        )
        if ok:
            return {
                "rss_mb": round(counters.WorkingSetSize / (1024 * 1024), 2),
                "peak_rss_mb": round(counters.PeakWorkingSetSize / (1024 * 1024), 2),
            }
    except Exception:
        pass
    return {"rss_mb": -1.0, "peak_rss_mb": -1.0}


def hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert sRGB (0-255) to CIE L*a*b* (D65) for perceptual Delta-E."""
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[0], lin[1], lin[2]
    x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047
    y = (r * 0.2126729 + g * 0.7151522 + b * 0.0721750) / 1.00000
    z = (r * 0.0193339 + g * 0.1191920 + b * 0.9503041) / 1.08883

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > 0.008856 else (7.787 * t + 16.0 / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_val = 200.0 * (fy - fz)
    return (float(L), float(a), float(b_val))


def delta_e_cie76(rgb1: tuple[int, int, int], rgb2: tuple[int, int, int]) -> float:
    l1, a1, b1 = rgb_to_lab(rgb1)
    l2, a2, b2 = rgb_to_lab(rgb2)
    return float(math.sqrt((l1 - l2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2))


def is_near_white_contamination(hsv: dict[str, float]) -> bool:
    return (
        float(hsv["saturation"]) < CONTAMINATION_SAT_MAX
        and float(hsv["value"]) > CONTAMINATION_VAL_MIN
    )


def coarse_color_family(name: str) -> str:
    """Group visually adjacent neutral/chromatic labels for coarse agreement."""
    mapping = {
        "White": "LightNeutral",
        "Gray": "MidNeutral",
        "Dark Gray": "DarkNeutral",
        "Black": "DarkNeutral",
        "Red": "WarmRedPink",
        "Pink": "WarmRedPink",
        "Orange": "WarmOrangeYellow",
        "Yellow": "WarmOrangeYellow",
        "Green": "Green",
        "Cyan": "BlueCyan",
        "Blue": "BlueCyan",
        "Purple": "Purple",
    }
    return mapping.get(name, name)


def select_stratified_500_items(meta: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """Select exactly 500 unique items by sampling complete structurally valid outfits
    from derived_v2/compatibility_valid.txt (balanced positives & negatives,
    stratified across all 11 semantic categories and outfit lengths).
    """
    rng = random.Random(RANDOM_SEED)

    valid_outfits = json.loads((DERIVED_V2 / "valid.json").read_text(encoding="utf-8"))
    set_pos_to_item: dict[str, str] = {}
    all_valid_items: set[str] = set()
    for outfit in valid_outfits:
        sid = str(outfit["set_id"])
        for it in outfit["items"]:
            iid = str(it["item_id"])
            set_pos_to_item[f"{sid}_{it['index']}"] = iid
            if (IMAGES_DIR / f"{iid}.jpg").is_file():
                all_valid_items.add(iid)

    # Parse compatibility_valid.txt and keep structurally valid outfits whose images exist
    candidate_outfits: list[dict] = []
    with (DERIVED_V2 / "compatibility_valid.txt").open("r", encoding="utf-8") as fh:
        for line_idx, raw_line in enumerate(fh):
            parts = raw_line.strip().split()
            if len(parts) < 3:
                continue
            label = int(parts[0])
            tokens = parts[1:]
            item_ids = [set_pos_to_item.get(tok) for tok in tokens]
            if any(iid is None for iid in item_ids):
                continue
            item_ids_clean = [str(iid) for iid in item_ids]
            if not all((IMAGES_DIR / f"{iid}.jpg").is_file() for iid in item_ids_clean):
                continue
            cats = [
                meta.get(iid, {}).get("semantic_category", "unknown")
                for iid in item_ids_clean
            ]
            sv = validate_outfit_structure(cats, cats)
            if not sv["is_valid"]:
                continue
            candidate_outfits.append({
                "outfit_idx": line_idx,
                "label": label,
                "item_ids": item_ids_clean,
                "categories": cats,
                "length": len(item_ids_clean),
            })

    # Partition candidate outfits by (length_bucket, label)
    pos_2 = [o for o in candidate_outfits if o["length"] == 2 and o["label"] == 1]
    neg_2 = [o for o in candidate_outfits if o["length"] == 2 and o["label"] == 0]
    pos_3 = [o for o in candidate_outfits if o["length"] == 3 and o["label"] == 1]
    neg_3 = [o for o in candidate_outfits if o["length"] == 3 and o["label"] == 0]
    pos_4p = [o for o in candidate_outfits if o["length"] >= 4 and o["label"] == 1]
    neg_4p = [o for o in candidate_outfits if o["length"] >= 4 and o["label"] == 0]

    for bucket in (pos_2, neg_2, pos_3, neg_3, pos_4p, neg_4p):
        rng.shuffle(bucket)

    selected_items: list[str] = []
    selected_set: set[str] = set()
    chosen_outfits: list[dict] = []
    chosen_outfit_ids: set[int] = set()

    def try_add_outfit(o: dict, max_items: int) -> bool:
        if o["outfit_idx"] in chosen_outfit_ids:
            return False
        new_items = [iid for iid in o["item_ids"] if iid not in selected_set]
        if len(selected_items) + len(new_items) > max_items:
            return False
        for iid in new_items:
            selected_set.add(iid)
            selected_items.append(iid)
        chosen_outfit_ids.add(o["outfit_idx"])
        chosen_outfits.append(o)
        return True

    # Phase A: Ensure representation of rare categories from 4+ outfits (balanced pos/neg)
    rare_cats = ["hats", "scarves", "sunglasses", "all-body", "outerwear", "jewellery"]
    for rc in rare_cats:
        for pool in (pos_4p, neg_4p):
            added = 0
            for o in pool:
                if rc in o["categories"] and try_add_outfit(o, TARGET_ITEM_COUNT):
                    added += 1
                    if added >= 2:
                        break

    # Phase B: Add balanced 2-item structurally valid outfits (up to ~120 items)
    i_p2 = i_n2 = 0
    while len(selected_items) < 220 and (i_p2 < len(pos_2) or i_n2 < len(neg_2)):
        if i_p2 < len(pos_2):
            try_add_outfit(pos_2[i_p2], TARGET_ITEM_COUNT)
            i_p2 += 1
        if i_n2 < len(neg_2) and len(selected_items) < 220:
            try_add_outfit(neg_2[i_n2], TARGET_ITEM_COUNT)
            i_n2 += 1

    # Phase C: Add balanced 3-item structurally valid outfits (up to ~420 items)
    i_p3 = i_n3 = 0
    while len(selected_items) < 420 and (i_p3 < len(pos_3) or i_n3 < len(neg_3)):
        if i_p3 < len(pos_3):
            try_add_outfit(pos_3[i_p3], TARGET_ITEM_COUNT)
            i_p3 += 1
        if i_n3 < len(neg_3) and len(selected_items) < 420:
            try_add_outfit(neg_3[i_n3], TARGET_ITEM_COUNT)
            i_n3 += 1

    # Phase D: Fill remaining slots up to 500 with balanced 4+ item outfits, then 2/3-item exact fit
    i_p4 = i_n4 = 0
    while len(selected_items) < TARGET_ITEM_COUNT - 3 and (
        i_p4 < len(pos_4p) or i_n4 < len(neg_4p)
    ):
        if i_p4 < len(pos_4p):
            try_add_outfit(pos_4p[i_p4], TARGET_ITEM_COUNT)
            i_p4 += 1
        if i_n4 < len(neg_4p) and len(selected_items) < TARGET_ITEM_COUNT - 3:
            try_add_outfit(neg_4p[i_n4], TARGET_ITEM_COUNT)
            i_n4 += 1

    # Exact top-up to 500 using 2-item / 3-item outfits or stratified single items
    for pool in (pos_2, neg_2, pos_3, neg_3):
        if len(selected_items) >= TARGET_ITEM_COUNT:
            break
        for o in pool:
            if len(selected_items) >= TARGET_ITEM_COUNT:
                break
            try_add_outfit(o, TARGET_ITEM_COUNT)

    if len(selected_items) < TARGET_ITEM_COUNT:
        cat_counts = Counter(
            meta.get(iid, {}).get("semantic_category", "unknown")
            for iid in selected_items
        )
        remaining = sorted(all_valid_items - selected_set)
        rng.shuffle(remaining)
        remaining.sort(
            key=lambda iid: cat_counts[meta.get(iid, {}).get("semantic_category", "unknown")]
        )
        for iid in remaining:
            if len(selected_items) >= TARGET_ITEM_COUNT:
                break
            selected_set.add(iid)
            selected_items.append(iid)
            cat_counts[meta.get(iid, {}).get("semantic_category", "unknown")] += 1

    assert len(selected_items) == TARGET_ITEM_COUNT, (
        f"Expected {TARGET_ITEM_COUNT} items, got {len(selected_items)}"
    )
    assert len(set(selected_items)) == TARGET_ITEM_COUNT, "Duplicate items selected!"

    # Also collect ANY additional candidate structurally valid outfits whose items are ALL in selected_set
    all_covered_outfits: list[dict] = []
    seen_oids: set[int] = set()
    for o in candidate_outfits:
        if o["outfit_idx"] in seen_oids:
            continue
        if all(iid in selected_set for iid in o["item_ids"]):
            all_covered_outfits.append(o)
            seen_oids.add(o["outfit_idx"])

    item_records = [
        {
            "item_id": iid,
            "semantic_category": meta.get(iid, {}).get("semantic_category", "unknown"),
            "title": str(meta.get(iid, {}).get("title", ""))[:80],
            "image_path": str(IMAGES_DIR / f"{iid}.jpg"),
        }
        for iid in selected_items
    ]
    return item_records, all_covered_outfits


def _extract_rgba_with_fg_ratio(rgba_image: Image.Image) -> tuple[list[dict], float]:
    """Run production extract_dominant_colors_from_rgba AND measure foreground ratio."""
    resized = rgba_image.convert("RGBA")
    try:
        resized.thumbnail(MAX_IMAGE_SIZE)
        alpha = np.asarray(resized, dtype=np.uint8)[:, :, 3]
        fg_ratio = float((alpha >= 128).mean()) if alpha.size > 0 else 0.0
    finally:
        resized.close()

    colors = extract_dominant_colors_from_rgba(rgba_image, number_of_colors=5)
    return colors, fg_ratio


def run_method_raw(image_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    colors = extract_dominant_colors(str(image_path), number_of_colors=5)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "colors": colors,
        "source": "raw_image",
        "foreground_segmented": False,
        "fallback_used": False,
        "segmentation_failed": False,
        "fg_ratio": 1.0,
        "elapsed_ms": elapsed_ms,
        "error": None,
        "rgba_thumb": None,
    }


def run_method_rembg(
    image_path: Path,
    session: Any,
    method_tag: str,
    keep_rgba_thumb: bool = False,
) -> dict[str, Any]:
    from rembg import remove

    t0 = time.perf_counter()
    rgba_thumb: Image.Image | None = None
    try:
        raw_bytes = image_path.read_bytes()
        isolated_bytes = remove(
            raw_bytes,
            session=session,
            post_process_mask=True,
        )
        if not isolated_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("rembg did not return PNG bytes")
        with Image.open(io.BytesIO(isolated_bytes)) as isolated_img:
            colors, fg_ratio = _extract_rgba_with_fg_ratio(isolated_img)
            if keep_rgba_thumb:
                rgba_thumb = isolated_img.convert("RGBA").copy()
                rgba_thumb.thumbnail((96, 96))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "colors": colors,
            "source": method_tag,
            "foreground_segmented": True,
            "fallback_used": False,
            "segmentation_failed": False,
            "fg_ratio": fg_ratio,
            "elapsed_ms": elapsed_ms,
            "error": None,
            "rgba_thumb": rgba_thumb,
        }
    except Exception as exc:
        colors = extract_dominant_colors(str(image_path), number_of_colors=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "colors": colors,
            "source": f"{method_tag}_failed_raw_fallback",
            "foreground_segmented": False,
            "fallback_used": True,
            "segmentation_failed": True,
            "fg_ratio": 0.0,
            "elapsed_ms": elapsed_ms,
            "error": str(exc),
            "rgba_thumb": None,
        }


def run_method_border_white_fallback(
    image_path: Path,
    u2netp_session: Any,
    keep_rgba_thumb: bool = False,
) -> dict[str, Any]:
    """Mask border-connected near-white studio background; fall back to rembg U2NetP
    when the border is not near-white or the resulting foreground ratio is unreliable.
    """
    t0 = time.perf_counter()
    with Image.open(image_path) as src:
        img = src.convert("RGB")
    try:
        img.thumbnail(MAX_IMAGE_SIZE)
        rgb = np.asarray(img, dtype=np.uint8)
    finally:
        img.close()

    h, w, _ = rgb.shape
    rgb_f = rgb.astype(np.float32)
    max_c = rgb_f.max(axis=2)
    min_c = rgb_f.min(axis=2)
    delta = max_c - min_c
    sat = np.where(max_c > 0.0, (delta / np.maximum(max_c, 1e-6)) * 100.0, 0.0)
    val = (max_c / 255.0) * 100.0

    near_white = (sat < BORDER_WHITE_SAT_MAX) & (val > BORDER_WHITE_VAL_MIN)

    # Check 1-pixel outer border uniformity
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[0, :] = True
    border_mask[-1, :] = True
    border_mask[:, 0] = True
    border_mask[:, -1] = True
    border_white_fraction = float(near_white[border_mask].mean())

    use_direct_mask = False
    fg_mask: np.ndarray | None = None
    fg_ratio = 0.0
    fallback_reason: str | None = None

    if border_white_fraction >= BORDER_WHITE_FRACTION_MIN:
        # 4-connected components of near-white pixels
        labeled, _ = ndimage_label(near_white)
        border_labels = np.unique(labeled[border_mask])
        border_labels = border_labels[border_labels > 0]
        if len(border_labels) > 0:
            exterior_bg = np.isin(labeled, border_labels)
            fg_mask = ~exterior_bg
            fg_ratio = float(fg_mask.mean())
            if BORDER_MASK_FG_RATIO_MIN <= fg_ratio <= BORDER_MASK_FG_RATIO_MAX:
                use_direct_mask = True
            else:
                fallback_reason = f"fg_ratio_out_of_bounds:{fg_ratio:.3f}"
        else:
            fallback_reason = "no_border_white_component"
    else:
        fallback_reason = f"non_white_border:{border_white_fraction:.3f}"

    if use_direct_mask and fg_mask is not None:
        fg_pixels = rgb[fg_mask]
        colors = extract_dominant_colors_from_pixels(fg_pixels, number_of_colors=5)
        rgba_thumb: Image.Image | None = None
        if keep_rgba_thumb:
            rgba_arr = np.dstack([rgb, np.where(fg_mask, 255, 0).astype(np.uint8)])
            rgba_thumb = Image.fromarray(rgba_arr, mode="RGBA")
            rgba_thumb.thumbnail((96, 96))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "colors": colors,
            "source": "border_white_mask",
            "foreground_segmented": True,
            "fallback_used": False,
            "segmentation_failed": False,
            "fg_ratio": fg_ratio,
            "border_white_fraction": border_white_fraction,
            "fallback_reason": None,
            "elapsed_ms": elapsed_ms,
            "error": None,
            "rgba_thumb": rgba_thumb,
        }

    # Fallback to rembg U2NetP
    fb = run_method_rembg(
        image_path,
        session=u2netp_session,
        method_tag="rembg_u2netp_fallback",
        keep_rgba_thumb=keep_rgba_thumb,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    fb["elapsed_ms"] = elapsed_ms
    fb["fallback_used"] = True
    fb["border_white_fraction"] = border_white_fraction
    fb["fallback_reason"] = fallback_reason
    return fb


def compute_outfit_color_signal(
    outfits: list[dict],
    item_color_map: dict[str, dict],
) -> dict[str, Any]:
    """Compute univariate ROC-AUC & class separation of colour features on
    structurally valid validation outfits.
    """
    y_true: list[int] = []
    compat_means: list[float] = []
    dist_means: list[float] = []
    both_white_pairs = 0
    total_pairs = 0

    for o in outfits:
        iids = o["item_ids"]
        compat_vals: list[float] = []
        dist_vals: list[float] = []
        for first_id, second_id in combinations(iids, 2):
            c1 = item_color_map[first_id]
            c2 = item_color_map[second_id]
            hex1, hex2 = c1["color_1_hex"], c2["color_1_hex"]
            compat_vals.append(
                float(calculate_color_compatibility(hex1, hex2)["compatibility_score"])
            )
            rgb1 = np.asarray(hex_to_rgb(hex1), dtype=np.float64)
            rgb2 = np.asarray(hex_to_rgb(hex2), dtype=np.float64)
            dist_vals.append(
                float(np.linalg.norm(rgb1 - rgb2) / math.sqrt(3.0 * 255.0**2))
            )
            total_pairs += 1
            if c1["near_white_contaminated"] and c2["near_white_contaminated"]:
                both_white_pairs += 1
        if compat_vals:
            y_true.append(o["label"])
            compat_means.append(float(np.mean(compat_vals)))
            dist_means.append(float(np.mean(dist_vals)))

    y_arr = np.asarray(y_true, dtype=int)
    c_arr = np.asarray(compat_means, dtype=np.float64)
    d_arr = np.asarray(dist_means, dtype=np.float64)

    def _feature_stats(vals: np.ndarray) -> dict[str, Any]:
        pos = vals[y_arr == 1]
        neg = vals[y_arr == 0]
        pooled_std = float(
            math.sqrt(
                (
                    (len(pos) - 1) * float(np.var(pos, ddof=1))
                    + (len(neg) - 1) * float(np.var(neg, ddof=1))
                )
                / max(len(pos) + len(neg) - 2, 1)
            )
        ) if len(pos) > 1 and len(neg) > 1 else 0.0
        cohen_d = (
            float((pos.mean() - neg.mean()) / pooled_std) if pooled_std > 1e-12 else 0.0
        )
        auc = float(roc_auc_score(y_arr, vals)) if len(set(y_true)) == 2 else None
        return {
            "roc_auc": round(auc, 6) if auc is not None else None,
            "pos_mean": round(float(pos.mean()), 6) if len(pos) else None,
            "neg_mean": round(float(neg.mean()), 6) if len(neg) else None,
            "pos_minus_neg": (
                round(float(pos.mean() - neg.mean()), 6)
                if len(pos) and len(neg)
                else None
            ),
            "pos_std": round(float(pos.std()), 6) if len(pos) else None,
            "neg_std": round(float(neg.std()), 6) if len(neg) else None,
            "cohen_d": round(cohen_d, 6),
        }

    return {
        "outfit_count": len(y_true),
        "positives": int((y_arr == 1).sum()),
        "negatives": int((y_arr == 0).sum()),
        "total_item_pairs": total_pairs,
        "both_near_white_pair_rate": round(
            both_white_pairs / max(total_pairs, 1), 6
        ),
        "color_compatibility_mean": _feature_stats(c_arr),
        "color_distance_mean": _feature_stats(d_arr),
    }


def composite_on_checkerboard(rgba: Image.Image | None, size: tuple[int, int] = (84, 84)) -> Image.Image:
    """Render an RGBA cutout on a subtle gray/white checkerboard so transparency is clear."""
    w, h = size
    bg = Image.new("RGB", (w, h), (235, 235, 235))
    draw = ImageDraw.Draw(bg)
    cell = 7
    for y in range(0, h, cell):
        for x in range(0, w, cell):
            if ((x // cell) + (y // cell)) % 2 == 0:
                draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(210, 210, 210))
    if rgba is None:
        draw.text((8, h // 2 - 6), "FAILED", fill=(200, 30, 30))
        return bg
    thumb = rgba.convert("RGBA").copy()
    thumb.thumbnail((w - 4, h - 4))
    ox = (w - thumb.width) // 2
    oy = (h - thumb.height) // 2
    bg.paste(thumb, (ox, oy), thumb)
    return bg


def render_comparison_grid(
    sample_rows: list[dict],
    out_path: Path,
    title: str,
) -> None:
    """Render a crisp visual comparison sheet of garments and 4 colour extraction methods."""
    row_h = 104
    header_h = 54
    col_x = {
        "meta": 10,
        "orig": 185,
        "u2net_cut": 285,
        "bw_cut": 385,
        "raw": 495,
        "rembg_u2net": 660,
        "rembg_u2netp": 825,
        "border_white_fallback": 990,
    }
    width = 1175
    height = header_h + len(sample_rows) * row_h + 12

    canvas = Image.new("RGB", (width, height), (250, 250, 252))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Header bar
    draw.rectangle([0, 0, width, header_h], fill=(28, 34, 46))
    draw.text((12, 8), title, fill=(255, 255, 255), font=font)
    headers = [
        ("meta", "Item / Category / Tag"),
        ("orig", "Original"),
        ("u2net_cut", "U2Net Mask"),
        ("bw_cut", "BW+FB Mask"),
        ("raw", "1. Raw"),
        ("rembg_u2net", "2. rembg U2Net"),
        ("rembg_u2netp", "3. rembg U2NetP"),
        ("border_white_fallback", "4. BorderWhite+FB"),
    ]
    for key, label in headers:
        draw.text((col_x[key], 32), label, fill=(210, 222, 240), font=font)

    for idx, row in enumerate(sample_rows):
        y0 = header_h + idx * row_h
        bg_row = (255, 255, 255) if idx % 2 == 0 else (244, 246, 250)
        draw.rectangle([0, y0, width, y0 + row_h - 1], fill=bg_row)
        draw.line([0, y0 + row_h - 1, width, y0 + row_h - 1], fill=(220, 224, 232))

        # Meta column
        draw.text((col_x["meta"], y0 + 10), f"#{row['sample_idx']:02d}  {row['item_id']}", fill=(20, 25, 35), font=font)
        draw.text((col_x["meta"], y0 + 28), f"Cat: {row['semantic_category']}", fill=(60, 70, 90), font=font)
        draw.text((col_x["meta"], y0 + 46), f"Case: {row['case_tag']}", fill=(30, 95, 160), font=font)
        bw_src = row["methods"]["border_white_fallback"]["source"]
        src_short = "Direct BW" if bw_src == "border_white_mask" else "FB->U2NetP"
        draw.text((col_x["meta"], y0 + 64), f"M4: {src_short}", fill=(120, 65, 20), font=font)
        title_txt = row["title"][:24]
        draw.text((col_x["meta"], y0 + 82), title_txt, fill=(100, 105, 115), font=font)

        # Original thumbnail
        with Image.open(row["image_path"]) as orig_im:
            orig_rgb = orig_im.convert("RGB")
            orig_rgb.thumbnail((84, 84))
            box = Image.new("RGB", (84, 84), (245, 245, 245))
            ox = (84 - orig_rgb.width) // 2
            oy = (84 - orig_rgb.height) // 2
            box.paste(orig_rgb, (ox, oy))
            canvas.paste(box, (col_x["orig"], y0 + 10))
            draw.rectangle(
                [col_x["orig"], y0 + 10, col_x["orig"] + 83, y0 + 93],
                outline=(180, 185, 195),
            )

        # U2Net cutout thumbnail
        u2_box = composite_on_checkerboard(row["u2net_thumb"], (84, 84))
        canvas.paste(u2_box, (col_x["u2net_cut"], y0 + 10))
        draw.rectangle(
            [col_x["u2net_cut"], y0 + 10, col_x["u2net_cut"] + 83, y0 + 93],
            outline=(180, 185, 195),
        )

        # BW+FB cutout thumbnail
        bw_box = composite_on_checkerboard(row["bw_thumb"], (84, 84))
        canvas.paste(bw_box, (col_x["bw_cut"], y0 + 10))
        draw.rectangle(
            [col_x["bw_cut"], y0 + 10, col_x["bw_cut"] + 83, y0 + 93],
            outline=(180, 185, 195),
        )

        # 4 method swatches + metadata
        for method_key in ("raw", "rembg_u2net", "rembg_u2netp", "border_white_fallback"):
            mx = col_x[method_key]
            m = row["methods"][method_key]
            c1_rgb = hex_to_rgb(m["color_1_hex"])
            # Primary swatch
            draw.rectangle([mx, y0 + 10, mx + 44, y0 + 54], fill=c1_rgb, outline=(60, 60, 60))
            # Secondary mini-swatches (colors 2..5)
            for s_i, hex_c in enumerate(m["top5_hex"][1:5]):
                sx = mx + 48 + (s_i % 2) * 20
                sy = y0 + 10 + (s_i // 2) * 22
                draw.rectangle([sx, sy, sx + 17, sy + 19], fill=hex_to_rgb(hex_c), outline=(120, 120, 120))
            # Labels
            draw.text((mx, y0 + 59), f"{m['color_1_name']} ({m['color_1_pct']:.0f}%)", fill=(20, 20, 25), font=font)
            draw.text((mx, y0 + 73), f"{m['color_1_hex']}", fill=(70, 75, 85), font=font)
            contam_txt = "NW-BG!" if m["near_white_contaminated"] else "clean"
            contam_col = (185, 45, 45) if m["near_white_contaminated"] else (25, 125, 60)
            fg_txt = f"fg:{m['fg_ratio']*100:.0f}%" if method_key != "raw" else "raw"
            draw.text((mx, y0 + 87), f"{contam_txt} | {fg_txt}", fill=contam_col, font=font)

    canvas.save(out_path)


def select_24_inspection_samples(
    items: list[dict],
    per_method_results: dict[str, dict[str, dict]],
) -> list[tuple[dict, str]]:
    """Select 24 diverse, informative samples for visual inspection:
    - Colourful garments across major categories
    - Dark/black garments
    - Genuinely white/light garments (where u2net says White)
    - Non-white background / fallback cases for Method 4
    - Disagreement cases between Method 2 (u2net) and Method 4 (border_white_fallback)
    """
    chosen: list[tuple[dict, str]] = []
    chosen_ids: set[str] = set()

    def _add(item: dict, tag: str) -> bool:
        if item["item_id"] in chosen_ids:
            return False
        chosen_ids.add(item["item_id"])
        chosen.append((item, tag))
        return True

    # 1. Up to 4 disagreement cases (u2net vs border_white_fallback different color_1_name)
    for it in items:
        if len(chosen) >= 4:
            break
        iid = it["item_id"]
        u2 = per_method_results["rembg_u2net"][iid]
        bw = per_method_results["border_white_fallback"][iid]
        if u2["color_1_name"] != bw["color_1_name"]:
            _add(it, "disagree_u2_bw")

    # 2. Up to 4 Method 4 rembg-fallback cases (non-white background or edge case)
    fb_added = 0
    for it in items:
        if fb_added >= 4:
            break
        iid = it["item_id"]
        bw = per_method_results["border_white_fallback"][iid]
        if bw["fallback_used"] and _add(it, "bw_fallback"):
            fb_added += 1

    # 3. Up to 4 genuinely white/light garments (where u2net says White)
    white_added = 0
    for it in items:
        if white_added >= 4:
            break
        iid = it["item_id"]
        u2 = per_method_results["rembg_u2net"][iid]
        if u2["color_1_name"] == "White" and _add(it, "white_garment"):
            white_added += 1

    # 4. Up to 4 dark/black garments where raw was contaminated by white studio BG
    dark_added = 0
    for it in items:
        if dark_added >= 4:
            break
        iid = it["item_id"]
        raw = per_method_results["raw"][iid]
        u2 = per_method_results["rembg_u2net"][iid]
        if (
            raw["near_white_contaminated"]
            and u2["color_1_name"] in ("Black", "Dark Gray")
            and _add(it, "dark_on_white")
        ):
            dark_added += 1

    # 5. Fill remaining up to 24 with colourful garments covering distinct categories
    target_cats = [
        "tops",
        "bottoms",
        "shoes",
        "bags",
        "outerwear",
        "all-body",
        "accessories",
        "jewellery",
        "hats",
        "scarves",
        "sunglasses",
    ]
    for cat in target_cats:
        if len(chosen) >= 24:
            break
        for it in items:
            if it["semantic_category"] != cat:
                continue
            iid = it["item_id"]
            u2 = per_method_results["rembg_u2net"][iid]
            if u2["color_1_name"] not in ("White", "Gray", "Dark Gray", "Black"):
                if _add(it, f"color_{cat}"):
                    break

    # Final fill if < 24
    for it in items:
        if len(chosen) >= 24:
            break
        _add(it, f"strat_{it['semantic_category']}")

    return chosen[:24]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    overall_t0 = time.perf_counter()

    print("Loading Polyvore metadata and selecting stratified 500-image benchmark set...", flush=True)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    items, covered_outfits = select_stratified_500_items(meta)

    cat_dist = Counter(it["semantic_category"] for it in items)
    outfit_len_dist = Counter(o["length"] for o in covered_outfits)
    outfit_label_dist = Counter(o["label"] for o in covered_outfits)
    print(
        f"Selected {len(items)} unique items covering {len(covered_outfits)} complete "
        f"structurally valid validation outfits (pos={outfit_label_dist[1]}, neg={outfit_label_dist[0]}).",
        flush=True,
    )
    print(f"Category distribution: {dict(sorted(cat_dist.items()))}", flush=True)
    print(f"Covered outfit lengths: {dict(sorted(outfit_len_dist.items()))}", flush=True)

    from rembg import new_session

    mem_baseline = get_process_memory_mb()
    print(f"Baseline process memory: {mem_baseline}", flush=True)

    # Pre-load sessions and measure session load times + memory
    t_s = time.perf_counter()
    u2netp_session = new_session("u2netp")
    u2netp_load_s = time.perf_counter() - t_s
    mem_after_u2netp_load = get_process_memory_mb()
    print(f"Loaded u2netp session in {u2netp_load_s:.2f}s | mem={mem_after_u2netp_load}", flush=True)

    t_s = time.perf_counter()
    u2net_session = new_session("u2net")
    u2net_load_s = time.perf_counter() - t_s
    mem_after_u2net_load = get_process_memory_mb()
    print(f"Loaded u2net session in {u2net_load_s:.2f}s | mem={mem_after_u2net_load}", flush=True)

    methods = ("raw", "rembg_u2netp", "border_white_fallback", "rembg_u2net")
    per_method_results: dict[str, dict[str, dict]] = {m: {} for m in methods}
    method_runtime_meta: dict[str, dict[str, Any]] = {}

    def _summarize_record(res: dict[str, Any]) -> dict[str, Any]:
        colors = res["colors"]
        c1 = colors[0]
        return {
            "color_1_hex": c1["hex"],
            "color_1_name": c1["name"],
            "color_1_rgb": c1["rgb"],
            "color_1_hsv": c1["hsv"],
            "color_1_pct": round(float(c1["percentage"]), 2),
            "top5_hex": [c["hex"] for c in colors],
            "top5_names": [c["name"] for c in colors],
            "near_white_contaminated": is_near_white_contamination(c1["hsv"]),
            "source": res["source"],
            "foreground_segmented": bool(res["foreground_segmented"]),
            "fallback_used": bool(res["fallback_used"]),
            "segmentation_failed": bool(res["segmentation_failed"]),
            "fg_ratio": round(float(res["fg_ratio"]), 4),
            "border_white_fraction": (
                round(float(res["border_white_fraction"]), 4)
                if "border_white_fraction" in res and res["border_white_fraction"] is not None
                else None
            ),
            "fallback_reason": res.get("fallback_reason"),
            "elapsed_ms": round(float(res["elapsed_ms"]), 3),
            "error": res.get("error"),
        }

    # Run each method cleanly in sequence so timing & memory per method are accurately isolated
    for method in methods:
        gc.collect()
        mem_before = get_process_memory_mb()
        t_m0 = time.perf_counter()
        print(f"\n--- Running method: {method} on {len(items)} images ---", flush=True)

        for idx, it in enumerate(items, start=1):
            p = Path(it["image_path"])
            if method == "raw":
                res = run_method_raw(p)
            elif method == "rembg_u2net":
                res = run_method_rembg(p, session=u2net_session, method_tag="rembg_u2net")
            elif method == "rembg_u2netp":
                res = run_method_rembg(p, session=u2netp_session, method_tag="rembg_u2netp")
            elif method == "border_white_fallback":
                res = run_method_border_white_fallback(p, u2netp_session=u2netp_session)
            else:
                raise ValueError(method)

            per_method_results[method][it["item_id"]] = _summarize_record(res)

            if idx % 100 == 0 or idx == len(items):
                elapsed_so_far = time.perf_counter() - t_m0
                avg_ms = (elapsed_so_far / idx) * 1000.0
                print(
                    f"  [{method}] {idx}/{len(items)} done | elapsed={elapsed_so_far:.1f}s | avg={avg_ms:.1f}ms/img",
                    flush=True,
                )

        total_s = time.perf_counter() - t_m0
        mem_after = get_process_memory_mb()
        times_ms = [per_method_results[method][it["item_id"]]["elapsed_ms"] for it in items]
        method_runtime_meta[method] = {
            "total_seconds_500": round(total_s, 3),
            "mean_ms_per_image": round(float(np.mean(times_ms)), 3),
            "median_ms_per_image": round(float(np.median(times_ms)), 3),
            "p95_ms_per_image": round(float(np.percentile(times_ms, 95)), 3),
            "projected_full_152785_hours_1cpu": round(
                (float(np.mean(times_ms)) / 1000.0) * FULL_DATASET_IMAGE_COUNT / 3600.0, 2
            ),
            "projected_full_152785_hours_4workers": round(
                (float(np.mean(times_ms)) / 1000.0) * FULL_DATASET_IMAGE_COUNT / 3600.0 / 3.2, 2
            ),
            "mem_before_mb": mem_before,
            "mem_after_mb": mem_after,
        }

    # Build comprehensive comparison metrics for each method
    ref_method = "rembg_u2net"
    method_summaries: dict[str, Any] = {}
    outfits_2_3 = [o for o in covered_outfits if o["length"] in (2, 3)]

    for method in ("raw", "rembg_u2net", "rembg_u2netp", "border_white_fallback"):
        recs = [per_method_results[method][it["item_id"]] for it in items]
        n = len(recs)
        fg_success = sum(1 for r in recs if r["foreground_segmented"])
        seg_failed = sum(1 for r in recs if r["segmentation_failed"])
        fallback_used = sum(1 for r in recs if r["fallback_used"])
        near_white_cnt = sum(1 for r in recs if r["near_white_contaminated"])
        white_name_cnt = sum(1 for r in recs if r["color_1_name"] == "White")
        fg_ratios = [r["fg_ratio"] for r in recs if r["foreground_segmented"]]

        # Compare vs raw and vs rembg_u2net reference
        hex_changed_vs_raw = 0
        name_changed_vs_raw = 0
        exact_name_vs_u2 = 0
        coarse_family_vs_u2 = 0
        top2_overlap_vs_u2 = 0
        rgb_dists_vs_u2: list[float] = []
        delta_e_vs_u2: list[float] = []
        u2_valid_count = 0

        for it in items:
            iid = it["item_id"]
            r = per_method_results[method][iid]
            r_raw = per_method_results["raw"][iid]
            r_u2 = per_method_results[ref_method][iid]

            if r["color_1_hex"] != r_raw["color_1_hex"]:
                hex_changed_vs_raw += 1
            if r["color_1_name"] != r_raw["color_1_name"]:
                name_changed_vs_raw += 1

            if r_u2["foreground_segmented"]:
                u2_valid_count += 1
                if r["color_1_name"] == r_u2["color_1_name"]:
                    exact_name_vs_u2 += 1
                if coarse_color_family(r["color_1_name"]) == coarse_color_family(r_u2["color_1_name"]):
                    coarse_family_vs_u2 += 1
                if r["color_1_name"] in r_u2["top5_names"][:2]:
                    top2_overlap_vs_u2 += 1
                rgb1 = tuple(r["color_1_rgb"])
                rgb2 = tuple(r_u2["color_1_rgb"])
                rgb_dists_vs_u2.append(
                    float(
                        math.sqrt(
                            sum((int(a) - int(b)) ** 2 for a, b in zip(rgb1, rgb2))
                        )
                    )
                )
                delta_e_vs_u2.append(delta_e_cie76(rgb1, rgb2))

        source_counts = dict(Counter(r["source"] for r in recs))
        fallback_reason_counts = dict(
            Counter(r["fallback_reason"] for r in recs if r.get("fallback_reason"))
        )

        # Predictive signal on structurally valid validation outfits
        signal_all = compute_outfit_color_signal(covered_outfits, per_method_results[method])
        signal_2_3 = compute_outfit_color_signal(outfits_2_3, per_method_results[method])

        method_summaries[method] = {
            "items_evaluated": n,
            "foreground_success_count": fg_success,
            "foreground_success_rate": round(fg_success / n, 6),
            "segmentation_failed_count": seg_failed,
            "fallback_used_count": fallback_used,
            "source_breakdown": source_counts,
            "fallback_reason_breakdown": fallback_reason_counts,
            "fg_ratio_stats": (
                {
                    "mean": round(float(np.mean(fg_ratios)), 4),
                    "p10": round(float(np.percentile(fg_ratios, 10)), 4),
                    "median": round(float(np.median(fg_ratios)), 4),
                    "p90": round(float(np.percentile(fg_ratios, 90)), 4),
                }
                if fg_ratios
                else None
            ),
            "near_white_contamination_count": near_white_cnt,
            "near_white_contamination_rate": round(near_white_cnt / n, 6),
            "white_name_count": white_name_cnt,
            "white_name_rate": round(white_name_cnt / n, 6),
            "mean_color_1_pct": round(float(np.mean([r["color_1_pct"] for r in recs])), 2),
            "hex_changed_vs_raw_rate": round(hex_changed_vs_raw / n, 6),
            "name_changed_vs_raw_rate": round(name_changed_vs_raw / n, 6),
            "agreement_vs_u2net_reference": {
                "reference_valid_items": u2_valid_count,
                "exact_color_name_match_rate": round(exact_name_vs_u2 / max(u2_valid_count, 1), 6),
                "coarse_color_family_match_rate": round(coarse_family_vs_u2 / max(u2_valid_count, 1), 6),
                "in_u2net_top2_name_rate": round(top2_overlap_vs_u2 / max(u2_valid_count, 1), 6),
                "mean_rgb_distance": round(float(np.mean(rgb_dists_vs_u2)), 3),
                "median_rgb_distance": round(float(np.median(rgb_dists_vs_u2)), 3),
                "mean_delta_e_cie76": round(float(np.mean(delta_e_vs_u2)), 3),
                "median_delta_e_cie76": round(float(np.median(delta_e_vs_u2)), 3),
            },
            "runtime_and_memory": method_runtime_meta[method],
            "predictive_signal_valid_outfits_all": signal_all,
            "predictive_signal_valid_outfits_2_3_items": signal_2_3,
        }

    # Save per-item CSV for full auditability
    csv_path = OUTPUT_DIR / "benchmark_500_per_item.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        header = ["item_id", "semantic_category", "title"]
        for m in ("raw", "rembg_u2net", "rembg_u2netp", "border_white_fallback"):
            header.extend([
                f"{m}_hex",
                f"{m}_name",
                f"{m}_pct",
                f"{m}_near_white",
                f"{m}_source",
                f"{m}_fg_ratio",
                f"{m}_ms",
            ])
        writer.writerow(header)
        for it in items:
            iid = it["item_id"]
            row = [iid, it["semantic_category"], it["title"]]
            for m in ("raw", "rembg_u2net", "rembg_u2netp", "border_white_fallback"):
                r = per_method_results[m][iid]
                row.extend([
                    r["color_1_hex"],
                    r["color_1_name"],
                    r["color_1_pct"],
                    r["near_white_contaminated"],
                    r["source"],
                    r["fg_ratio"],
                    r["elapsed_ms"],
                ])
            writer.writerow(row)

    # Select 24 stratified garments & generate high-res visual comparison grids
    print("\nGenerating 24-garment visual comparison grids...", flush=True)
    selected_24 = select_24_inspection_samples(items, per_method_results)
    sample_rows: list[dict] = []
    sample_meta_export: list[dict] = []

    for s_idx, (it, case_tag) in enumerate(selected_24, start=1):
        iid = it["item_id"]
        p = Path(it["image_path"])
        u2_vis = run_method_rembg(p, session=u2net_session, method_tag="rembg_u2net", keep_rgba_thumb=True)
        bw_vis = run_method_border_white_fallback(p, u2netp_session=u2netp_session, keep_rgba_thumb=True)
        sample_rows.append({
            "sample_idx": s_idx,
            "item_id": iid,
            "semantic_category": it["semantic_category"],
            "title": it["title"],
            "image_path": it["image_path"],
            "case_tag": case_tag,
            "u2net_thumb": u2_vis["rgba_thumb"],
            "bw_thumb": bw_vis["rgba_thumb"],
            "methods": {
                m: per_method_results[m][iid]
                for m in ("raw", "rembg_u2net", "rembg_u2netp", "border_white_fallback")
            },
        })
        sample_meta_export.append({
            "sample_idx": s_idx,
            "item_id": iid,
            "semantic_category": it["semantic_category"],
            "title": it["title"],
            "case_tag": case_tag,
            "methods": {
                m: {
                    "color_1_hex": per_method_results[m][iid]["color_1_hex"],
                    "color_1_name": per_method_results[m][iid]["color_1_name"],
                    "color_1_pct": per_method_results[m][iid]["color_1_pct"],
                    "top5_names": per_method_results[m][iid]["top5_names"],
                    "near_white_contaminated": per_method_results[m][iid]["near_white_contaminated"],
                    "source": per_method_results[m][iid]["source"],
                    "fg_ratio": per_method_results[m][iid]["fg_ratio"],
                }
                for m in ("raw", "rembg_u2net", "rembg_u2netp", "border_white_fallback")
            },
        })

    render_comparison_grid(
        sample_rows[:12],
        OUTPUT_DIR / "sample_grid_1_of_2.png",
        "Stage 1 Colour Benchmark — Visual Inspection Samples #01-#12 (Raw vs U2Net vs U2NetP vs BorderWhite+FB)",
    )
    render_comparison_grid(
        sample_rows[12:24],
        OUTPUT_DIR / "sample_grid_2_of_2.png",
        "Stage 1 Colour Benchmark — Visual Inspection Samples #13-#24 (Raw vs U2Net vs U2NetP vs BorderWhite+FB)",
    )
    render_comparison_grid(
        sample_rows,
        OUTPUT_DIR / "sample_comparison_grid.png",
        "Stage 1 Colour Benchmark — All 24 Stratified Samples",
    )

    (OUTPUT_DIR / "sample_24_metadata.json").write_text(
        json.dumps(sample_meta_export, indent=2), encoding="utf-8"
    )

    # Save full summary JSON
    summary = {
        "benchmark_config": {
            "target_item_count": TARGET_ITEM_COUNT,
            "actual_item_count": len(items),
            "unique_item_count": len({it["item_id"] for it in items}),
            "random_seed": RANDOM_SEED,
            "full_dataset_image_count": FULL_DATASET_IMAGE_COUNT,
            "border_white_thresholds": {
                "sat_max": BORDER_WHITE_SAT_MAX,
                "val_min": BORDER_WHITE_VAL_MIN,
                "border_fraction_min": BORDER_WHITE_FRACTION_MIN,
                "fg_ratio_min": BORDER_MASK_FG_RATIO_MIN,
                "fg_ratio_max": BORDER_MASK_FG_RATIO_MAX,
            },
            "contamination_thresholds": {
                "sat_max": CONTAMINATION_SAT_MAX,
                "val_min": CONTAMINATION_VAL_MIN,
            },
            "session_load_seconds": {
                "u2netp": round(u2netp_load_s, 3),
                "u2net": round(u2net_load_s, 3),
            },
            "memory_snapshots_mb": {
                "baseline": mem_baseline,
                "after_u2netp_load": mem_after_u2netp_load,
                "after_u2net_load": mem_after_u2net_load,
            },
            "total_script_elapsed_seconds": round(time.perf_counter() - overall_t0, 2),
        },
        "sample_stratification": {
            "category_distribution": dict(sorted(cat_dist.items())),
            "covered_structurally_valid_outfits_count": len(covered_outfits),
            "covered_outfits_label_distribution": dict(outfit_label_dist),
            "covered_outfits_length_distribution": dict(sorted(outfit_len_dist.items())),
        },
        "methods": method_summaries,
        "outputs": {
            "summary_json": str(OUTPUT_DIR / "benchmark_500_summary.json"),
            "per_item_csv": str(csv_path),
            "sample_24_metadata": str(OUTPUT_DIR / "sample_24_metadata.json"),
            "sample_grid_1_of_2": str(OUTPUT_DIR / "sample_grid_1_of_2.png"),
            "sample_grid_2_of_2": str(OUTPUT_DIR / "sample_grid_2_of_2.png"),
            "sample_comparison_grid": str(OUTPUT_DIR / "sample_comparison_grid.png"),
        },
    }

    summary_path = OUTPUT_DIR / "benchmark_500_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nBenchmark complete in {summary['benchmark_config']['total_script_elapsed_seconds']}s!", flush=True)
    print(f"Summary written to: {summary_path}", flush=True)

    # Print compact console table
    print("\n=== STAGE 1 SUMMARY TABLE (N=500) ===", flush=True)
    for m in ("raw", "rembg_u2net", "rembg_u2netp", "border_white_fallback"):
        ms = method_summaries[m]
        rt = ms["runtime_and_memory"]
        ag = ms["agreement_vs_u2net_reference"]
        sig = ms["predictive_signal_valid_outfits_all"]
        print(
            f"{m:22s} | fg_ok={ms['foreground_success_rate']*100:5.1f}% "
            f"| nw_contam={ms['near_white_contamination_rate']*100:5.1f}% "
            f"| exact_u2={ag['exact_color_name_match_rate']*100:5.1f}% "
            f"| coarse_u2={ag['coarse_color_family_match_rate']*100:5.1f}% "
            f"| dE={ag['mean_delta_e_cie76']:5.1f} "
            f"| ms/img={rt['mean_ms_per_image']:7.1f} "
            f"| full_1cpu={rt['projected_full_152785_hours_1cpu']:5.2f}h "
            f"| compat_auc={sig['color_compatibility_mean']['roc_auc']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
