"""Stylista Experimental Prototype — Stage 3: Lower-Body Integration & Accessory Testing.

Isolated Kaggle T4 experiment using Apache-2.0 FASHN VTON v1.5 in explicit
torch.float16 (30 inference steps, guidance_scale=1.5, seed=42).

Reuse-optimized 6-pass plan (ZERO duplicate VTON inference):
  Reused from Stage 1 (0 GPU passes):
    - R1: 02b_shirt_fp16_30steps.png (Original fixed female mannequin + Pink Shirt 3042)
    - R2: 04c_combined_tops_then_bottoms.png (Shirt 3042 -> Blue Wide-Leg Jeans 3041)
          NOTE: R2 was generated on Stage 1's pixel-exact leggings-basewear variant of the
          same fixed female mannequin (identical pose, proportions, feet, and background;
          leggings fully covered by the full-length blue jeans).

  Exactly 6 new FASHN VTON v1.5 passes (Genuine VTON track):
    - P1: R1 -> Open Denim Jacket (3076) [category="tops"]
    - P2: P1 -> Blue Wide-Leg Jeans (3041) [category="bottoms"]  (Test 1B: Tops-stack -> Bottoms)
    - P3: R2 -> Open Denim Jacket (3076) [category="tops"]       (Test 1C: Interleaved order)
    - P4: P2 -> Maroon Scarf (3065) [category="tops"]            (Test 2A: Pure VTON scarf probe)
    - P5: R2 -> Burgundy Sneakers (3066) [category="bottoms"]    (Test 3A: Pure VTON shoes probe)
    - P6: P4 -> Burgundy Sneakers (3066) [category="bottoms"]    (Test 4A: Pure VTON-only 5-item chain)

  Explicit Coordinate-Based Accessory track (0 extra VTON GPU passes; strictly separated):
    - C1a / C1b: Maroon Scarf (3065) neck/shoulder anchored via DWPose + parser head mask on P2 & P3
    - C2: Burgundy Sneakers (3066) ankle/feet anchored via DWPose + parser feet/pants mask on R2
    - C3a / C3b: HYBRID complete outfit (Genuine VTON Shirt+Jacket+Trousers + Coordinate Scarf & Shoes)

Strict safeguards:
  - Repo and model weights are stored strictly in /tmp (never exported, never downloaded locally).
  - Genuine VTON, coordinate placement, and hybrid outputs are strictly separated and labelled.
  - Failed passes are logged and preserved (never silently replaced with composites).
  - Zero changes to Stylista production frontend/backend, LightGBM, Stage 1, or Stage 2.
"""
from __future__ import annotations

import gc
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
import traceback
import warnings
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

WORK_DIR = Path("/kaggle/working")
OUT_DIR = WORK_DIR / "stage3_outputs"
REPO_DIR = Path("/tmp/fashn-vton-1.5")
WEIGHTS_DIR = Path("/tmp/fashn_weights")

EXPECTED_INPUT_FILES = {
    "mannequin": "female_mannequin.png",
    "shirt": "shirt_pink_buttondown.jpg",
    "jacket": "jacket_denim_open.jpg",
    "trousers": "trousers_blue_wideleg.jpg",
    "scarf": "scarf_maroon_fringed.jpg",
    "shoes": "shoes_burgundy_sneakers.jpg",
    "reused_R1": "reused_R1_shirt_only.png",
    "reused_R2": "reused_R2_shirt_then_trousers.png",
}

OPENPOSE18_NAMES = [
    "nose", "neck", "r_shoulder", "r_elbow", "r_wrist",
    "l_shoulder", "l_elbow", "l_wrist", "r_hip", "r_knee",
    "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye",
    "l_eye", "r_ear", "l_ear",
]
OPENPOSE18_LIMBS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (2, 5), (8, 11),
]

# Standard FASHN Human Parser (18-class ATR/FASHN convention) fallback label names
DEFAULT_PARSER_LABELS = {
    0: "background",
    1: "face",
    2: "hair",
    3: "top",
    4: "dress",
    5: "bottoms",
    6: "torso_skin",
    7: "arms",
    8: "hands",
    9: "legs",
    10: "feet",
    11: "footwear",
    12: "bag",
    13: "hat",
    14: "scarf",
    15: "glasses",
    16: "jewelry",
    17: "belt",
}


def find_input_dir() -> Path:
    candidates = [
        Path("/kaggle/input/stylista-vton-stage3-lowerbody-inputs"),
        Path("/kaggle/input/datasets/rohanmunir16/stylista-vton-stage3-lowerbody-inputs"),
    ]
    for path in candidates:
        if path.is_dir():
            return path
    for root, _, files in os.walk("/kaggle/input"):
        if "female_mannequin.png" in files and "scarf_maroon_fringed.jpg" in files:
            return Path(root)
    raise FileNotFoundError(
        f"Could not find Stage 3 inputs under /kaggle/input: {list(Path('/kaggle/input').glob('*'))}"
    )


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def gpu_mem_mb() -> dict[str, float]:
    import torch

    if not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0, "max_reserved_mb": 0.0}
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024 ** 2), 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024 ** 2), 1),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
        "max_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
    }


def install_fashn_without_overwriting_torch(repo_dir: Path) -> list[str]:
    pyproject = repo_dir / "pyproject.toml"
    installed_deps: list[str] = []
    if pyproject.is_file():
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        deps = data.get("project", {}).get("dependencies", [])
        filtered = [
            dep for dep in deps
            if not dep.lower().lstrip().startswith(("torch==", "torch>", "torch<", "torch~", "torch ", "torchvision"))
            and dep.lower().strip() not in ("torch", "torchvision")
        ]
        if filtered:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", *filtered])
            installed_deps = filtered
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo_dir)])
    return installed_deps


def make_grid(panels: list[tuple[str, Image.Image | None]], cols: int, out_path: Path) -> None:
    tile_w, tile_h, label_h = 420, 560, 48
    rows = (len(panels) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), (248, 246, 242))
    gdraw = ImageDraw.Draw(grid)
    for idx, (title, img) in enumerate(panels):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, r * (tile_h + label_h)
        if img is not None:
            fitted = img.convert("RGB").copy()
            fitted.thumbnail((tile_w - 18, tile_h - 14), Image.LANCZOS)
            px = x0 + (tile_w - fitted.width) // 2
            py = y0 + label_h + (tile_h - fitted.height) // 2
            grid.paste(fitted, (px, py))
        else:
            gdraw.rectangle([x0 + 14, y0 + label_h + 14, x0 + tile_w - 14, y0 + label_h + tile_h - 14], outline=(180, 40, 40), width=3)
            gdraw.text((x0 + 36, y0 + label_h + tile_h // 2 - 10), "FAILED / UNAVAILABLE", fill=(180, 40, 40))

        # Color-code header bar so VTON vs COORD vs HYBRID is visually unmistakable
        t_upper = title.upper()
        if "[COORD" in t_upper:
            bar_color = (34, 86, 134)  # steel blue for coordinate placement
        elif "[HYBRID" in t_upper:
            bar_color = (118, 56, 128)  # plum for hybrid VTON + coordinate
        elif "[GENUINE VTON" in t_upper or "[PURE VTON" in t_upper:
            bar_color = (32, 92, 58)  # forest green for genuine VTON
        else:
            bar_color = (42, 40, 38)  # neutral dark charcoal for inputs/reused/debug
        gdraw.rectangle([x0, y0, x0 + tile_w, y0 + label_h], fill=bar_color)
        gdraw.text((x0 + 10, y0 + 15), title[:54], fill=(255, 255, 255))
    grid.save(out_path)


# =========================================================================
# DWPOSE & FASHN HUMAN PARSER HELPERS (Stage 1 verified NumPy convention)
# =========================================================================

def run_dwpose_keypoints(
    pose_model: Any,
    pil_img: Image.Image,
    overlay_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, tuple[float, float]]]:
    rgb = np.asarray(pil_img.convert("RGB"))
    src_note = ""
    try:
        src_note = inspect.getsource(pose_model.__call__)[:400]
    except Exception:
        pass

    arr_input = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if "bgr" in src_note.lower() else rgb
    t0 = time.perf_counter()
    pose_out = pose_model(arr_input)
    pose_sec = round(time.perf_counter() - t0, 3)

    w, h = pil_img.size
    coords = None
    scores = None
    if isinstance(pose_out, dict) and isinstance(pose_out.get("bodies"), dict):
        cand = np.asarray(pose_out["bodies"].get("candidate", []))
        subset = np.asarray(pose_out["bodies"].get("subset", []))
        if cand.ndim == 2 and cand.shape[1] >= 2:
            if subset.ndim == 2 and subset.shape[0] > 0 and subset.shape[1] >= 18:
                mapped = np.full((18, 3), -1.0, dtype=np.float32)
                for k in range(18):
                    ci = int(subset[0, k])
                    if 0 <= ci < len(cand):
                        mapped[k, 0] = cand[ci, 0]
                        mapped[k, 1] = cand[ci, 1]
                        mapped[k, 2] = 1.0
                coords = mapped
            else:
                coords = cand[:18]
    elif isinstance(pose_out, dict) and "keypoints" in pose_out:
        arr = np.asarray(pose_out["keypoints"])
        coords = arr[0] if arr.ndim == 3 else arr
        if "scores" in pose_out:
            sc = np.asarray(pose_out["scores"])
            scores = sc[0] if sc.ndim >= 2 else sc
    elif isinstance(pose_out, np.ndarray):
        coords = pose_out[0] if pose_out.ndim == 3 else pose_out

    pixel_pts: dict[int, tuple[float, float]] = {}
    named_pts: dict[str, tuple[float, float]] = {}
    kp_records: list[dict[str, Any]] = []

    if coords is not None and len(coords) >= 14:
        valid_xy = coords[:, :2][np.isfinite(coords[:, :2])]
        max_val = float(np.max(valid_xy)) if valid_xy.size else 0.0
        is_norm = 0.0 < max_val <= 1.5
        for idx in range(min(18, len(coords))):
            x_raw, y_raw = float(coords[idx, 0]), float(coords[idx, 1])
            conf = float(coords[idx, 2]) if coords.shape[1] >= 3 else (
                float(scores[idx]) if (scores is not None and np.ndim(scores) == 1 and idx < len(scores)) else 1.0
            )
            if x_raw >= 0 and y_raw >= 0 and (x_raw > 0 or y_raw > 0) and conf > 0:
                px = x_raw * w if is_norm else x_raw
                py = y_raw * h if is_norm else y_raw
                name = OPENPOSE18_NAMES[idx] if idx < len(OPENPOSE18_NAMES) else f"kp_{idx}"
                pixel_pts[idx] = (px, py)
                named_pts[name] = (px, py)
                kp_records.append({"index": idx, "name": name, "x": round(px, 1), "y": round(py, 1), "score": round(conf, 3)})

    if overlay_path is not None:
        overlay = pil_img.convert("RGB").copy()
        draw = ImageDraw.Draw(overlay)
        for a, b in OPENPOSE18_LIMBS:
            if a in pixel_pts and b in pixel_pts:
                draw.line([pixel_pts[a], pixel_pts[b]], fill=(0, 210, 120), width=3)
        for idx, (px, py) in pixel_pts.items():
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(235, 50, 50), outline=(255, 255, 255))
            if idx < len(OPENPOSE18_NAMES):
                draw.text((px + 5, py - 5), OPENPOSE18_NAMES[idx], fill=(20, 20, 20))
        overlay.save(overlay_path)

    info = {
        "duration_sec": pose_sec,
        "detected_count": len(kp_records),
        "keypoints": kp_records,
    }
    return info, named_pts


def run_human_parser(
    hp_model: Any,
    pil_img: Image.Image,
    vis_path: Path | None = None,
) -> tuple[np.ndarray, dict[int, str], dict[str, Any]]:
    """Run FASHN human parser and return (seg_map HxW uint8, label_map, summary)."""
    rgb = np.asarray(pil_img.convert("RGB"))
    t0 = time.perf_counter()
    raw = hp_model.predict(rgb) if hasattr(hp_model, "predict") else hp_model(rgb)
    dur = round(time.perf_counter() - t0, 3)

    seg = np.asarray(raw)
    if seg.ndim == 3:
        seg = seg[0] if seg.shape[0] < seg.shape[-1] else np.argmax(seg, axis=-1)
    seg = seg.astype(np.uint8)
    if seg.shape != (rgb.shape[0], rgb.shape[1]):
        seg = cv2.resize(seg, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    label_map: dict[int, str] = dict(DEFAULT_PARSER_LABELS)
    try:
        from fashn_human_parser import LABELS_TO_IDS  # type: ignore

        if isinstance(LABELS_TO_IDS, dict):
            label_map = {int(v): str(k) for k, v in LABELS_TO_IDS.items()}
    except Exception:
        pass
    try:
        if hasattr(hp_model, "id2label") and isinstance(hp_model.id2label, dict):
            label_map = {int(k): str(v) for k, v in hp_model.id2label.items()}
    except Exception:
        pass

    vals, counts = np.unique(seg, return_counts=True)
    total_px = max(int(seg.size), 1)
    class_breakdown = {
        label_map.get(int(v), f"class_{int(v)}"): {
            "id": int(v),
            "pixels": int(c),
            "pct": round(100.0 * int(c) / total_px, 2),
        }
        for v, c in zip(vals, counts)
    }

    if vis_path is not None:
        rng = np.random.default_rng(42)
        palette = rng.integers(50, 235, size=(64, 3), dtype=np.uint8)
        palette[0] = [245, 245, 242]
        colored = palette[seg % 64]
        blended = (0.55 * rgb.astype(np.float32) + 0.45 * colored.astype(np.float32)).astype(np.uint8)
        vis_img = Image.fromarray(blended)
        draw = ImageDraw.Draw(vis_img)
        y_txt = 8
        for name, info in sorted(class_breakdown.items(), key=lambda kv: -kv[1]["pixels"])[:10]:
            cid = info["id"]
            col = tuple(int(x) for x in palette[cid % 64])
            draw.rectangle([8, y_txt, 22, y_txt + 12], fill=col, outline=(30, 30, 30))
            draw.text((28, y_txt), f"{cid}:{name} ({info['pct']}%)", fill=(20, 20, 20))
            y_txt += 16
        vis_img.save(vis_path)

    summary = {"duration_sec": dur, "classes": class_breakdown}
    return seg, label_map, summary


def mask_for_label_keywords(seg: np.ndarray, label_map: dict[int, str], keywords: tuple[str, ...]) -> np.ndarray:
    mask = np.zeros(seg.shape, dtype=bool)
    for cid, name in label_map.items():
        low = name.lower()
        if any(k in low for k in keywords):
            mask |= (seg == cid)
    return mask


# =========================================================================
# COORDINATE-BASED ACCESSORY SEGMENTATION & PLACEMENT (Explicitly Labelled)
# =========================================================================

def segment_maroon_scarf_rgba(scarf_img: Image.Image) -> tuple[Image.Image, dict[str, Any]]:
    """Segment maroon fringed scarf (Item 3065) into RGBA with transparent exterior AND inner neck loop.

    Why both exterior and inner loop: Item 3065 is photographed on a light warm-grey studio
    backdrop (~RGB 225,222,215), and the center loop hole reveals a slightly shadowed version
    of the same neutral grey backdrop. Removing neutral bright low-saturation background pixels
    cleanly clears both the exterior and the neck hole while preserving deep maroon fabric & fringe.
    """
    rgb = np.asarray(scarf_img.convert("RGB"))
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Estimate studio background Lab from image corners
    corners = np.concatenate([
        lab[:20, :20].reshape(-1, 3),
        lab[:20, -20:].reshape(-1, 3),
        lab[-20:, :20].reshape(-1, 3),
        lab[-20:, -20:].reshape(-1, 3),
    ], axis=0)
    bg_lab = np.median(corners, axis=0)
    dist_bg = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

    # Foreground is vivid/dark maroon fabric; BOTH the bright studio backdrop (~RGB 224,221,216)
    # and the deeply shadowed inner neck loop (~RGB 80,68,64) are low-chroma neutral grey.
    sat = hsv[:, :, 1].astype(np.float32)
    r_minus_g = rgb[:, :, 0].astype(np.float32) - rgb[:, :, 1].astype(np.float32)
    is_neutral_bg = (sat < 68.0) & (r_minus_g < 18.0)
    fg = (~is_neutral_bg) & ((dist_bg > 18.0) | (sat >= 72.0) | (r_minus_g >= 18.0))

    # Clean tiny isolated noise while preserving thin fringe strands
    fg_u8 = (fg.astype(np.uint8) * 255)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    cleaned = np.zeros_like(fg_u8)
    for lbl in range(1, num_lbl):
        if stats[lbl, cv2.CC_STAT_AREA] >= 60:
            cleaned[labels == lbl] = 255

    # Soften alpha edges by 1px for cleaner anti-aliased compositing
    alpha = cv2.GaussianBlur(cleaned, (3, 3), 0.7)
    ys, xs = np.where(alpha > 20)
    if ys.size == 0:
        raise RuntimeError("Scarf segmentation produced empty foreground mask.")

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    rgba = np.dstack([rgb[y0:y1, x0:x1], alpha[y0:y1, x0:x1]])

    # Locate the inner neck-loop opening centroid (within upper 40% of cropped scarf)
    crop_alpha = alpha[y0:y1, x0:x1]
    ch, cw = crop_alpha.shape
    upper_hole = (crop_alpha[: int(ch * 0.40), int(cw * 0.25): int(cw * 0.75)] < 25)
    hole_ys, hole_xs = np.where(upper_hole)
    if hole_ys.size > 50:
        loop_cx_frac = round((float(hole_xs.mean()) + int(cw * 0.25)) / cw, 3)
        loop_cy_frac = round(float(hole_ys.mean()) / ch, 3)
    else:
        loop_cx_frac, loop_cy_frac = 0.50, 0.16

    meta = {
        "bbox_xyxy": [x0, y0, x1, y1],
        "crop_size": [x1 - x0, y1 - y0],
        "foreground_px": int((crop_alpha > 127).sum()),
        "loop_anchor_frac": [loop_cx_frac, loop_cy_frac],
    }
    return Image.fromarray(rgba, mode="RGBA"), meta


def segment_sneakers_pair_rgba(shoes_img: Image.Image) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    """Segment foreground burgundy sneaker (Item 3066) into left/right RGBA cutouts.

    Honest documentation of catalog geometry:
      Item 3066 is a 3/4 side-angle pair where the front-left sneaker overlaps the rear-right
      sneaker's lower vamp. Exterior flood-fill removes the pure-white background without touching
      the sneaker's white stripes/tongue. We then isolate the unoccluded foreground sneaker using
      the clean diagonal separation between the two overlapping shoes and mirror it symmetrically
      for left/right foot placement. Camera perspective remains 3/4 vs front-facing mannequin.
    """
    rgb = np.asarray(shoes_img.convert("RGB"))
    h, w = rgb.shape[:2]

    # Step 1: Exterior flood-fill from image corners to remove studio white backdrop while
    # preserving interior white Adidas stripes, heel tab, and tongue.
    near_white = (rgb[:, :, 0] > 236) & (rgb[:, :, 1] > 236) & (rgb[:, :, 2] > 236)
    flood = np.zeros((h + 2, w + 2), dtype=np.uint8)
    work = (near_white.astype(np.uint8) * 255).copy()
    for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if work[sy, sx] == 255:
            cv2.floodFill(work, flood, (sx, sy), 128)
    exterior_bg = (work == 128)

    # Also remove subtle soft grey floor shadow directly under soles (very low saturation, high value)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    soft_shadow = (hsv[:, :, 1] < 22) & (hsv[:, :, 2] > 185) & (~exterior_bg)
    # Only strip shadow pixels that touch the exterior background (never interior white stripes)
    dilated_ext = cv2.dilate(exterior_bg.astype(np.uint8), np.ones((11, 11), np.uint8), iterations=2) > 0
    bg_mask = exterior_bg | (soft_shadow & dilated_ext)
    pair_fg = (~bg_mask).astype(np.uint8) * 255

    # Keep main shoe pair component
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(pair_fg, connectivity=8)
    if num_lbl <= 1:
        raise RuntimeError("Sneaker segmentation produced empty foreground.")
    main_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pair_mask = (labels == main_lbl).astype(np.uint8) * 255

    # Step 2: Isolate the completely unoccluded front-left sneaker from the overlapping rear shoe.
    # For Item 3066 (736x874), the front sneaker spans x in ~[6%..74%], y in ~[43%..83%] and lies
    # strictly below the rear sneaker's upper-right body. Use GrabCut initialized with explicit
    # foreground/background regions tailored to the pair bbox so the boundary snaps cleanly to
    # the front sneaker's burgundy/white contour.
    ys, xs = np.where(pair_mask > 0)
    px0, py0, px1, py1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    pw, ph = max(px1 - px0, 1), max(py1 - py0, 1)

    gc_mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[pair_mask == 0] = cv2.GC_BGD

    # Diagonal separator across the pair bounding box: front shoe is lower-left, rear shoe is upper-right.
    # Verified directly on Item 3066 (736x874) so the front heel and white tongue stay 100% foreground.
    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx - px0) / float(pw)
    ny = (yy - py0) / float(ph)
    rear_region = (ny < 0.78 * nx - 0.03) & (nx > 0.24)
    front_core = (pair_mask > 0) & (ny > 0.80 * nx + 0.16) & (nx < 0.77)
    rear_core = (pair_mask > 0) & (ny < 0.72 * nx - 0.08) & (nx > 0.30)

    gc_mask[(pair_mask > 0) & (~rear_region)] = cv2.GC_PR_FGD
    gc_mask[front_core] = cv2.GC_FGD
    gc_mask[rear_core] = cv2.GC_BGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(rgb, gc_mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
        front_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except Exception:
        front_mask = np.where((pair_mask > 0) & (~rear_region), 255, 0).astype(np.uint8)

    # Intersect with original non-background mask & keep largest connected component
    front_mask = cv2.bitwise_and(front_mask, pair_mask)
    n2, l2, s2, _ = cv2.connectedComponentsWithStats(front_mask, connectivity=8)
    if n2 > 1:
        best_c = 1 + int(np.argmax(s2[1:, cv2.CC_STAT_AREA]))
        front_mask = (l2 == best_c).astype(np.uint8) * 255

    # Close tiny interior gaps and anti-alias edge
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    front_mask = cv2.morphologyEx(front_mask, cv2.MORPH_CLOSE, kernel)
    front_mask = cv2.bitwise_and(front_mask, pair_mask)
    alpha = cv2.GaussianBlur(front_mask, (3, 3), 0.7)

    fys, fxs = np.where(alpha > 20)
    if fys.size == 0:
        raise RuntimeError("Front sneaker isolation produced empty mask.")
    fx0, fy0, fx1, fy1 = int(fxs.min()), int(fys.min()), int(fxs.max()) + 1, int(fys.max()) + 1
    shoe_right_pointing = Image.fromarray(np.dstack([rgb[fy0:fy1, fx0:fx1], alpha[fy0:fy1, fx0:fx1]]), mode="RGBA")
    shoe_left_pointing = shoe_right_pointing.transpose(Image.FLIP_LEFT_RIGHT)

    meta = {
        "pair_bbox_xyxy": [px0, py0, px1, py1],
        "isolated_front_shoe_bbox_xyxy": [fx0, fy0, fx1, fy1],
        "single_shoe_size": [fx1 - fx0, fy1 - fy0],
        "camera_angle_limitation": "3/4 side-angle catalog photo placed on straight-on front-facing mannequin; mirrored from unoccluded foreground shoe.",
    }
    return shoe_left_pointing, shoe_right_pointing, meta


def place_scarf_coordinate(
    base_img: Image.Image,
    scarf_rgba: Image.Image,
    scarf_meta: dict[str, Any],
    keypoints: dict[str, tuple[float, float]],
    seg: np.ndarray,
    label_map: dict[int, str],
) -> tuple[Image.Image, dict[str, Any]]:
    """Place maroon scarf around mannequin neck using DWPose neck/shoulders + parser head mask."""
    canvas = base_img.convert("RGBA")
    w, h = canvas.size

    neck = keypoints.get("neck", (w * 0.50, h * 0.235))
    r_sh = keypoints.get("r_shoulder", (w * 0.40, h * 0.24))
    l_sh = keypoints.get("l_shoulder", (w * 0.60, h * 0.24))
    shoulder_span = max(abs(l_sh[0] - r_sh[0]), w * 0.16)

    # Scale scarf width to ~0.92x shoulder span so it drapes naturally across the collar/chest
    # without swallowing the jacket lapels or shoulders.
    target_w = int(round(shoulder_span * 0.92))
    scale = target_w / float(scarf_rgba.width)
    target_h = int(round(scarf_rgba.height * scale))
    resized = scarf_rgba.resize((target_w, target_h), Image.LANCZOS)

    anchor_fx, anchor_fy = scarf_meta["loop_anchor_frac"]
    # Position loop slightly below neck keypoint so chin & upper neck remain unobstructed
    paste_x = int(round(neck[0] - target_w * anchor_fx))
    paste_y = int(round(neck[1] - target_h * anchor_fy + shoulder_span * 0.03))

    # Build full-canvas scarf overlay and protect mannequin head/face/chin in front of scarf
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    layer.paste(resized, (paste_x, paste_y), resized)

    head_mask = mask_for_label_keywords(seg, label_map, ("face", "head", "hair"))
    if head_mask.any():
        layer_arr = np.asarray(layer).copy()
        # Soften head occlusion boundary by 1px
        head_u8 = cv2.GaussianBlur((head_mask.astype(np.uint8) * 255), (3, 3), 0.7)
        keep_factor = 1.0 - (head_u8.astype(np.float32) / 255.0)
        layer_arr[:, :, 3] = np.clip(layer_arr[:, :, 3].astype(np.float32) * keep_factor, 0, 255).astype(np.uint8)
        layer = Image.fromarray(layer_arr, mode="RGBA")

    composed = Image.alpha_composite(canvas, layer).convert("RGB")
    info = {
        "method": "coordinate_based_dwpose_neck_shoulder_with_head_mask",
        "neck_xy": [round(neck[0], 1), round(neck[1], 1)],
        "shoulder_span_px": round(shoulder_span, 1),
        "placed_bbox_xyxy": [paste_x, paste_y, paste_x + target_w, paste_y + target_h],
        "head_protection_pixels": int(head_mask.sum()),
    }
    return composed, info


def place_shoes_coordinate(
    base_img: Image.Image,
    shoe_left_pointing: Image.Image,
    shoe_right_pointing: Image.Image,
    keypoints: dict[str, tuple[float, float]],
    seg: np.ndarray,
    label_map: dict[int, str],
) -> tuple[Image.Image, dict[str, Any]]:
    """Place burgundy sneakers on mannequin feet using DWPose ankles + parser feet & pants masks."""
    canvas = base_img.convert("RGBA")
    w, h = canvas.size

    # Note: In OpenPose/DWPose, r_ankle is viewer's LEFT foot; l_ankle is viewer's RIGHT foot.
    r_ankle = keypoints.get("r_ankle", (w * 0.455, h * 0.885))
    l_ankle = keypoints.get("l_ankle", (w * 0.545, h * 0.885))
    r_knee = keypoints.get("r_knee", (w * 0.45, h * 0.675))
    l_knee = keypoints.get("l_knee", (w * 0.55, h * 0.675))
    shin_len = max(0.5 * ((r_ankle[1] - r_knee[1]) + (l_ankle[1] - l_knee[1])), h * 0.16)

    feet_mask = mask_for_label_keywords(seg, label_map, ("feet", "foot", "shoe", "footwear"))
    pants_mask = mask_for_label_keywords(seg, label_map, ("bottom", "pant", "jean", "trouser", "skirt"))

    # Determine actual ground/toe line from feet mask if detected, else estimate below ankles
    if feet_mask.any():
        fy_all, _ = np.where(feet_mask)
        ground_y = int(fy_all.max()) + 2
    else:
        ground_y = int(round(max(r_ankle[1], l_ankle[1]) + shin_len * 0.34))

    # Target each sneaker's height/width proportionally to mannequin feet/shin
    # Because sneakers are 3/4 side-angle, slightly compress width (~0.80 aspect squeeze)
    # so they don't collide across the center gap between feet.
    ankle_gap = max(abs(l_ankle[0] - r_ankle[0]), w * 0.06)
    target_shoe_h = int(round(max(ground_y - min(r_ankle[1], l_ankle[1]) + shin_len * 0.06, shin_len * 0.28)))
    raw_aspect = shoe_left_pointing.width / float(max(shoe_left_pointing.height, 1))
    target_shoe_w = int(round(min(target_shoe_h * raw_aspect * 0.78, ankle_gap * 1.18)))

    left_viewer_shoe = shoe_left_pointing.resize((target_shoe_w, target_shoe_h), Image.LANCZOS)
    right_viewer_shoe = shoe_right_pointing.resize((target_shoe_w, target_shoe_h), Image.LANCZOS)

    # Viewer-left foot (mannequin right foot, r_ankle) points slightly left;
    # Viewer-right foot (mannequin left foot, l_ankle) points slightly right.
    lv_x = int(round(r_ankle[0] - target_shoe_w * 0.60))
    lv_y = int(round(ground_y - target_shoe_h + 2))

    rv_x = int(round(l_ankle[0] - target_shoe_w * 0.40))
    rv_y = int(round(ground_y - target_shoe_h + 2))

    # Avoid center collision if shoes are very close
    if lv_x + target_shoe_w > rv_x + 2:
        overlap = (lv_x + target_shoe_w) - rv_x
        lv_x -= overlap // 2 + 1
        rv_x += overlap // 2 + 1

    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    layer.paste(left_viewer_shoe, (lv_x, lv_y), left_viewer_shoe)
    layer.paste(right_viewer_shoe, (rv_x, rv_y), right_viewer_shoe)

    # Trouser-hem occlusion: keep detected trouser cuffs slightly in front of shoe collars
    if pants_mask.any():
        layer_arr = np.asarray(layer).copy()
        pants_u8 = cv2.GaussianBlur((pants_mask.astype(np.uint8) * 255), (3, 3), 0.7)
        keep_factor = 1.0 - (pants_u8.astype(np.float32) / 255.0)
        layer_arr[:, :, 3] = np.clip(layer_arr[:, :, 3].astype(np.float32) * keep_factor, 0, 255).astype(np.uint8)
        layer = Image.fromarray(layer_arr, mode="RGBA")

    composed = Image.alpha_composite(canvas, layer).convert("RGB")
    info = {
        "method": "coordinate_based_dwpose_ankles_with_feet_and_trouser_hem_mask",
        "r_ankle_viewer_left_xy": [round(r_ankle[0], 1), round(r_ankle[1], 1)],
        "l_ankle_viewer_right_xy": [round(l_ankle[0], 1), round(l_ankle[1], 1)],
        "ground_y": int(ground_y),
        "shoe_rendered_size": [target_shoe_w, target_shoe_h],
        "viewer_left_bbox_xyxy": [lv_x, lv_y, lv_x + target_shoe_w, lv_y + target_shoe_h],
        "viewer_right_bbox_xyxy": [rv_x, rv_y, rv_x + target_shoe_w, rv_y + target_shoe_h],
        "trouser_hem_occlusion_pixels": int(pants_mask.sum()),
        "feet_mask_pixels": int(feet_mask.sum()),
    }
    return composed, info


# =========================================================================
# QUANTITATIVE PRESERVATION & LOWER-BODY METRICS
# =========================================================================

def analyze_outfit_regions(
    img: Image.Image,
    mannequin_ref: Image.Image,
    keypoints: dict[str, tuple[float, float]],
    seg: np.ndarray,
    label_map: dict[int, str],
) -> dict[str, Any]:
    """Compute objective lower-body, footwear-visibility, and mannequin-preservation metrics."""
    w, h = img.size
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    ref = np.asarray(mannequin_ref.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.float32)

    pants_mask = mask_for_label_keywords(seg, label_map, ("bottom", "pant", "jean", "trouser"))
    feet_mask = mask_for_label_keywords(seg, label_map, ("feet", "foot", "shoe", "footwear"))
    head_mask = mask_for_label_keywords(seg, label_map, ("face", "head", "hair"))
    bg_mask = (seg == 0)

    hip_y = 0.5 * (keypoints.get("l_hip", (0, h * 0.46))[1] + keypoints.get("r_hip", (0, h * 0.46))[1])
    ankle_y = 0.5 * (keypoints.get("l_ankle", (0, h * 0.88))[1] + keypoints.get("r_ankle", (0, h * 0.88))[1])

    trouser_info: dict[str, Any] = {"detected": False}
    if pants_mask.any():
        pys, _ = np.where(pants_mask)
        t_top, t_bot = int(pys.min()), int(pys.max())
        cov = round(100.0 * (t_bot - max(t_top, hip_y)) / max(ankle_y - hip_y, 1.0), 1)
        trouser_info = {
            "detected": True,
            "trouser_top_y": t_top,
            "trouser_bottom_y": t_bot,
            "hip_y": round(hip_y, 1),
            "ankle_y": round(ankle_y, 1),
            "waist_minus_hip_px": round(t_top - hip_y, 1),
            "hip_to_ankle_coverage_pct": cov,
            "trouser_pixels": int(pants_mask.sum()),
        }
        feet_below_hem = int((feet_mask & (np.arange(h)[:, None] >= t_bot - 4)).sum())
    else:
        feet_below_hem = int(feet_mask.sum())

    # Check head & background consistency vs fixed mannequin
    head_l1 = round(float(np.mean(np.abs(arr[head_mask] - ref[head_mask]))), 2) if head_mask.any() else None
    bg_l1 = round(float(np.mean(np.abs(arr[bg_mask] - ref[bg_mask]))), 2) if bg_mask.any() else None

    return {
        "trousers": trouser_info,
        "feet_pixels_total": int(feet_mask.sum()),
        "feet_pixels_below_trouser_hem": feet_below_hem,
        "head_l1_diff_vs_mannequin": head_l1,
        "background_l1_diff_vs_mannequin": bg_l1,
    }


def main() -> None:
    import torch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    input_dir = find_input_dir()
    print("Using INPUT_DIR:", input_dir, flush=True)

    # Validate all required input files exist before starting GPU work
    resolved_inputs: dict[str, Path] = {}
    for key, fname in EXPECTED_INPUT_FILES.items():
        p = input_dir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing required Stage 3 input '{key}': {p}")
        resolved_inputs[key] = p

    metrics: dict[str, Any] = {
        "stage": "Stage 3 — Lower-Body Integration & Accessory Testing (6-Pass Reuse-Optimized)",
        "model": "fashn-ai/fashn-vton-1.5 (Apache-2.0)",
        "config": {
            "target_dtype": "torch.float16",
            "num_timesteps": 30,
            "guidance_scale": 1.5,
            "seed": 42,
            "planned_unique_vton_passes": 6,
            "repo_dir": str(REPO_DIR),
            "weights_dir": str(WEIGHTS_DIR),
        },
        "reused_inputs": {
            "R1": {
                "file": "01_reused_vton_shirt_only.png",
                "source": "stage1/outputs/stage1_outputs/02b_shirt_fp16_30steps.png",
                "description": "Fixed female mannequin (original shorts basewear) + Pink Shirt (Item 3042), FP16, 30 steps, seed=42.",
            },
            "R2": {
                "file": "02_reused_vton_shirt_then_trousers.png",
                "source": "stage1/outputs/stage1_outputs/04c_combined_tops_then_bottoms.png",
                "description": "Pink Shirt (Item 3042) -> Blue Wide-Leg Jeans (Item 3041), FP16, 30 steps, seed=42.",
                "basewear_transparency_note": (
                    "Stage 1 generated R2 (04c_combined_tops_then_bottoms.png) starting from the pixel-exact "
                    "leggings-basewear variant of the same fixed female mannequin (identical body, pose, "
                    "proportions, head, hands, feet, and background; leggings completely covered by jeans)."
                ),
            },
        },
        "environment": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "gpu_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else [],
            "gpu_total_vram_mb": (
                round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)
                if torch.cuda.is_available()
                else 0.0
            ),
        },
        "vton_passes": {},
        "coordinate_placements": {},
        "region_analyses": {},
        "errors": [],
    }

    # Copy all original inputs & reused Stage 1 intermediates into stage3_outputs/
    copy_map = [
        (resolved_inputs["mannequin"], "00_input_female_mannequin.png"),
        (resolved_inputs["shirt"], "00_input_shirt_pink_3042.jpg"),
        (resolved_inputs["jacket"], "00_input_jacket_denim_3076.jpg"),
        (resolved_inputs["trousers"], "00_input_trousers_blue_3041.jpg"),
        (resolved_inputs["scarf"], "00_input_scarf_maroon_3065.jpg"),
        (resolved_inputs["shoes"], "00_input_shoes_burgundy_3066.jpg"),
        (resolved_inputs["reused_R1"], "01_reused_vton_shirt_only.png"),
        (resolved_inputs["reused_R2"], "02_reused_vton_shirt_then_trousers.png"),
    ]
    for src, dst_name in copy_map:
        shutil.copy2(src, OUT_DIR / dst_name)

    # 1. Install fashn-vton-1.5 & download weights into /tmp (never /kaggle/working)
    t_setup = time.perf_counter()
    if not REPO_DIR.is_dir():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/fashn-AI/fashn-vton-1.5.git", str(REPO_DIR)])
    install_fashn_without_overwriting_torch(REPO_DIR)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    run_cmd([sys.executable, str(REPO_DIR / "scripts" / "download_weights.py"), "--weights-dir", str(WEIGHTS_DIR)], cwd=REPO_DIR)
    metrics["install_and_download_sec"] = round(time.perf_counter() - t_setup, 2)

    sys.path.insert(0, str(REPO_DIR / "src"))
    from fashn_vton import TryOnPipeline

    metrics["pipeline_call_signature"] = str(inspect.signature(TryOnPipeline.__call__))
    try:
        metrics["pipeline_category_labels"] = dict(TryOnPipeline.CATEGORY_TO_LABEL)
    except Exception:
        pass

    # 2. Load pipeline & enforce explicit torch.float16
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    pipeline = TryOnPipeline(weights_dir=str(WEIGHTS_DIR))
    pipeline.inference_dtype = torch.float16
    pipeline.tryon_model = pipeline.tryon_model.to(dtype=torch.float16)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    metrics["pipeline_load"] = {
        "duration_sec": round(time.perf_counter() - t_load, 2),
        "actual_inference_dtype": str(pipeline.inference_dtype),
        "model_param_dtypes": sorted({str(p.dtype) for p in pipeline.tryon_model.parameters()}),
        "vram": gpu_mem_mb(),
    }
    print("Pipeline loaded in FP16:", json.dumps(metrics["pipeline_load"], indent=2), flush=True)

    # Instrument _sample for exact sampling vs preprocessing breakdown
    sample_timings: list[float] = []
    orig_sample = pipeline._sample

    def timed_sample(*args, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts = time.perf_counter()
        out = orig_sample(*args, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        sample_timings.append(round(time.perf_counter() - ts, 2))
        return out

    pipeline._sample = timed_sample

    executed_passes: list[str] = []

    def run_vton_pass(
        pass_id: str,
        person_img: Image.Image | None,
        garment_img: Image.Image,
        out_filename: str,
        *,
        category: str,
        description: str,
        garment_photo_type: str = "flat-lay",
        num_timesteps: int = 30,
    ) -> Image.Image | None:
        if person_img is None:
            msg = f"Skipped {pass_id} because upstream input image failed."
            metrics["vton_passes"][pass_id] = {
                "status": "skipped_upstream_failed",
                "description": description,
                "category": category,
                "errors": [msg],
                "output_file": None,
            }
            metrics["errors"].append(msg)
            return None

        executed_passes.append(pass_id)
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        before_n = len(sample_timings)
        t_start = time.perf_counter()
        caught_warnings: list[str] = []
        try:
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                result = pipeline(
                    person_image=person_img,
                    garment_image=garment_img,
                    category=category,
                    garment_photo_type=garment_photo_type,
                    num_timesteps=num_timesteps,
                    guidance_scale=1.5,
                    seed=42,
                )
                caught_warnings = [f"{w.category.__name__}: {w.message}" for w in wlist[:10]]
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            total_sec = round(time.perf_counter() - t_start, 2)
            sampling_sec = sample_timings[before_n] if len(sample_timings) > before_n else None
            preprocess_sec = round(total_sec - sampling_sec, 2) if sampling_sec is not None else None
            out_img = result.images[0] if hasattr(result, "images") else result[0]
            arr = np.asarray(out_img)
            out_img.save(OUT_DIR / out_filename)

            stats = {
                "status": "success",
                "track": "genuine_vton",
                "description": description,
                "category": category,
                "garment_photo_type": garment_photo_type,
                "actual_dtype": str(pipeline.inference_dtype),
                "model_param_dtypes": sorted({str(p.dtype) for p in pipeline.tryon_model.parameters()}),
                "num_timesteps": num_timesteps,
                "guidance_scale": 1.5,
                "seed": 42,
                "total_duration_sec": total_sec,
                "sampling_duration_sec": sampling_sec,
                "preprocess_duration_sec": preprocess_sec,
                "output_size": list(out_img.size),
                "pixel_min": int(arr.min()),
                "pixel_max": int(arr.max()),
                "pixel_mean": round(float(arr.mean()), 2),
                "vram": gpu_mem_mb(),
                "warnings": caught_warnings,
                "errors": [],
                "output_file": out_filename,
            }
            metrics["vton_passes"][pass_id] = stats
            print(f"Completed {pass_id}:", json.dumps(stats, indent=2), flush=True)
            return out_img
        except Exception as exc:
            err_tb = traceback.format_exc()
            total_sec = round(time.perf_counter() - t_start, 2)
            err_entry = f"{type(exc).__name__}: {exc}"
            metrics["vton_passes"][pass_id] = {
                "status": "failed",
                "track": "genuine_vton",
                "description": description,
                "category": category,
                "actual_dtype": str(pipeline.inference_dtype),
                "num_timesteps": num_timesteps,
                "total_duration_sec": total_sec,
                "vram": gpu_mem_mb(),
                "warnings": caught_warnings,
                "errors": [err_entry],
                "traceback": err_tb,
                "output_file": None,
            }
            metrics["errors"].append(f"{pass_id}: {err_entry}")
            print(f"FAILED {pass_id}:\n{err_tb}", flush=True)
            return None

    # Load all input images
    mannequin_img = Image.open(resolved_inputs["mannequin"]).convert("RGB")
    shirt_img = Image.open(resolved_inputs["shirt"]).convert("RGB")
    jacket_img = Image.open(resolved_inputs["jacket"]).convert("RGB")
    trousers_img = Image.open(resolved_inputs["trousers"]).convert("RGB")
    scarf_img = Image.open(resolved_inputs["scarf"]).convert("RGB")
    shoes_img = Image.open(resolved_inputs["shoes"]).convert("RGB")
    reused_R1 = Image.open(resolved_inputs["reused_R1"]).convert("RGB")
    reused_R2 = Image.open(resolved_inputs["reused_R2"]).convert("RGB")

    # =====================================================================
    # GENUINE FASHN VTON v1.5 TRACK — EXACTLY 6 UNIQUE PASSES (P1–P6)
    # =====================================================================
    # P1: R1 (Shirt Only) -> Open Denim Jacket (tops)
    P1_shirt_jacket = run_vton_pass(
        "P1_shirt_then_jacket",
        reused_R1,
        jacket_img,
        "03a_vton_shirt_then_jacket.png",
        category="tops",
        description="Intermediate upper-body stack: Reused R1 (Shirt 3042) -> Open Denim Jacket (3076)",
    )

    # P2: Test 1B — Tops-stack -> Bottoms (Shirt -> Jacket -> Blue Wide-Leg Jeans)
    P2_shirt_jacket_trousers = run_vton_pass(
        "P2_shirt_jacket_then_trousers",
        P1_shirt_jacket,
        trousers_img,
        "03b_vton_shirt_jacket_then_trousers.png",
        category="bottoms",
        description="Test 1B (Order 1: Tops-stack -> Bottoms): P1 (Shirt+Jacket) -> Blue Wide-Leg Jeans (3041)",
    )

    # P3: Test 1C — Interleaved order (Reused R2 Shirt+Trousers -> Open Denim Jacket)
    P3_shirt_trousers_jacket = run_vton_pass(
        "P3_shirt_trousers_then_jacket",
        reused_R2,
        jacket_img,
        "03c_vton_shirt_trousers_then_jacket.png",
        category="tops",
        description="Test 1C (Order 2: Interleaved): Reused R2 (Shirt+Trousers) -> Open Denim Jacket (3076)",
    )

    # P4: Test 2A — Genuine VTON Scarf Probe (P2 -> Maroon Scarf via category="tops")
    P4_vton_scarf_probe = run_vton_pass(
        "P4_vton_probe_scarf_on_outfit",
        P2_shirt_jacket_trousers,
        scarf_img,
        "04a_vton_probe_scarf_on_outfit.png",
        category="tops",
        description="Test 2A (Genuine VTON probe): P2 (Shirt+Jacket+Trousers) -> Maroon Scarf (3065) via category='tops'",
    )

    # P5: Test 3A — Genuine VTON Shoes Probe (Reused R2 -> Burgundy Sneakers via category="bottoms")
    P5_vton_shoes_probe = run_vton_pass(
        "P5_vton_probe_shoes_on_trousers",
        reused_R2,
        shoes_img,
        "05a_vton_probe_shoes_on_trousers.png",
        category="bottoms",
        description="Test 3A (Genuine VTON probe): Reused R2 (Shirt+Trousers) -> Burgundy Sneakers (3066) via category='bottoms'",
    )

    # P6: Test 4A — Pure VTON-Only 5-Item Chain (P4 -> Burgundy Sneakers via category="bottoms")
    P6_vton_only_combined = run_vton_pass(
        "P6_vton_only_combined_5items",
        P4_vton_scarf_probe,
        shoes_img,
        "06a_vton_only_combined_5items.png",
        category="bottoms",
        description="Test 4A (Pure VTON-only 5-item chain): P4 (Shirt+Jacket+Trousers+Scarf VTON) -> Burgundy Sneakers (3066)",
    )

    metrics["executed_unique_vton_pass_count"] = len(executed_passes)
    metrics["executed_unique_vton_passes"] = executed_passes
    if len(executed_passes) != 6:
        metrics["errors"].append(f"Expected 6 unique VTON passes, executed {len(executed_passes)}: {executed_passes}")

    # =====================================================================
    # DWPOSE, HUMAN PARSER & REGION ANALYSIS (CPU/ONNX, 0 extra VTON passes)
    # =====================================================================
    pose_model = pipeline.pose_model
    hp_model = pipeline.hp_model

    analysis_targets: list[tuple[str, Image.Image | None, bool]] = [
        ("R2_shirt_trousers", reused_R2, False),
        ("P2_shirt_jacket_trousers", P2_shirt_jacket_trousers, True),
        ("P3_shirt_trousers_jacket", P3_shirt_trousers_jacket, False),
        ("P4_vton_scarf_probe", P4_vton_scarf_probe, False),
        ("P5_vton_shoes_probe", P5_vton_shoes_probe, False),
        ("P6_vton_only_combined", P6_vton_only_combined, False),
    ]

    cached_kps: dict[str, dict[str, tuple[float, float]]] = {}
    cached_segs: dict[str, tuple[np.ndarray, dict[int, str]]] = {}

    for key, img, save_debug in analysis_targets:
        if img is None:
            continue
        try:
            ov_path = (OUT_DIR / f"08a_debug_dwpose_{key}.png") if save_debug else None
            vis_path = (OUT_DIR / f"08b_debug_human_parser_{key}.png") if save_debug else None
            kp_info, named_kps = run_dwpose_keypoints(pose_model, img, overlay_path=ov_path)
            seg, label_map, hp_info = run_human_parser(hp_model, img, vis_path=vis_path)
            cached_kps[key] = named_kps
            cached_segs[key] = (seg, label_map)
            metrics["region_analyses"][key] = {
                "dwpose_detected_count": kp_info["detected_count"],
                "dwpose_sec": kp_info["duration_sec"],
                "human_parser_sec": hp_info["duration_sec"],
                "human_parser_classes": hp_info["classes"],
                "metrics": analyze_outfit_regions(img, mannequin_img, named_kps, seg, label_map),
            }
        except Exception as exc:
            err_msg = f"Region analysis failed for {key}: {type(exc).__name__}: {exc}"
            metrics["errors"].append(err_msg)
            print(err_msg, flush=True)

    # =====================================================================
    # EXPLICIT COORDINATE-BASED ACCESSORY TRACK (C1, C2, C3 — 0 VTON passes)
    # Strictly separated from genuine VTON outputs; never replaces failures.
    # =====================================================================
    scarf_rgba: Image.Image | None = None
    scarf_seg_meta: dict[str, Any] = {}
    shoe_l_rgba: Image.Image | None = None
    shoe_r_rgba: Image.Image | None = None
    shoe_seg_meta: dict[str, Any] = {}

    try:
        scarf_rgba, scarf_seg_meta = segment_maroon_scarf_rgba(scarf_img)
        metrics["coordinate_placements"]["scarf_cutout"] = scarf_seg_meta
    except Exception as exc:
        metrics["errors"].append(f"Scarf segmentation failed: {type(exc).__name__}: {exc}")

    try:
        shoe_l_rgba, shoe_r_rgba, shoe_seg_meta = segment_sneakers_pair_rgba(shoes_img)
        metrics["coordinate_placements"]["shoes_cutout"] = shoe_seg_meta
    except Exception as exc:
        metrics["errors"].append(f"Sneaker segmentation failed: {type(exc).__name__}: {exc}")

    # Save visual debug cutout sheet (checkerboard background so alpha transparency is obvious)
    def render_on_checker(rgba_im: Image.Image | None) -> Image.Image | None:
        if rgba_im is None:
            return None
        w_c, h_c = rgba_im.size
        yy, xx = np.mgrid[0:h_c, 0:w_c]
        chk = (((xx // 16) + (yy // 16)) % 2 == 0)
        bg = np.where(chk[:, :, None], 235, 195).astype(np.uint8)
        bg_img = Image.fromarray(np.repeat(bg, 3, axis=2), mode="RGB").convert("RGBA")
        return Image.alpha_composite(bg_img, rgba_im).convert("RGB")

    make_grid(
        [
            ("Input: Maroon Scarf (3065)", scarf_img),
            ("[COORD DEBUG] Scarf Cutout", render_on_checker(scarf_rgba)),
            ("Input: Burgundy Sneakers (3066)", shoes_img),
            ("[COORD DEBUG] Shoe (Viewer Left)", render_on_checker(shoe_l_rgba)),
            ("[COORD DEBUG] Shoe (Viewer Right)", render_on_checker(shoe_r_rgba)),
            ("Fixed Female Mannequin", mannequin_img),
        ],
        cols=3,
        out_path=OUT_DIR / "08c_debug_accessory_cutouts.png",
    )

    # C1a & C1b: Coordinate-based Scarf on P2 & P3
    C1a_coord_scarf_P2: Image.Image | None = None
    C1b_coord_scarf_P3: Image.Image | None = None
    if scarf_rgba is not None:
        if P2_shirt_jacket_trousers is not None and "P2_shirt_jacket_trousers" in cached_kps:
            seg_p2, lmap_p2 = cached_segs["P2_shirt_jacket_trousers"]
            C1a_coord_scarf_P2, info_c1a = place_scarf_coordinate(
                P2_shirt_jacket_trousers, scarf_rgba, scarf_seg_meta, cached_kps["P2_shirt_jacket_trousers"], seg_p2, lmap_p2
            )
            C1a_coord_scarf_P2.save(OUT_DIR / "04b_coord_scarf_on_P2.png")
            metrics["coordinate_placements"]["C1a_coord_scarf_on_P2"] = {
                "track": "coordinate_placement",
                "output_file": "04b_coord_scarf_on_P2.png",
                **info_c1a,
            }
        if P3_shirt_trousers_jacket is not None and "P3_shirt_trousers_jacket" in cached_kps:
            seg_p3, lmap_p3 = cached_segs["P3_shirt_trousers_jacket"]
            C1b_coord_scarf_P3, info_c1b = place_scarf_coordinate(
                P3_shirt_trousers_jacket, scarf_rgba, scarf_seg_meta, cached_kps["P3_shirt_trousers_jacket"], seg_p3, lmap_p3
            )
            C1b_coord_scarf_P3.save(OUT_DIR / "04c_coord_scarf_on_P3.png")
            metrics["coordinate_placements"]["C1b_coord_scarf_on_P3"] = {
                "track": "coordinate_placement",
                "output_file": "04c_coord_scarf_on_P3.png",
                **info_c1b,
            }

    # C2: Coordinate-based Shoes on Reused R2 (Shirt + Trousers)
    C2_coord_shoes_R2: Image.Image | None = None
    if shoe_l_rgba is not None and shoe_r_rgba is not None and "R2_shirt_trousers" in cached_kps:
        seg_r2, lmap_r2 = cached_segs["R2_shirt_trousers"]
        C2_coord_shoes_R2, info_c2 = place_shoes_coordinate(
            reused_R2, shoe_l_rgba, shoe_r_rgba, cached_kps["R2_shirt_trousers"], seg_r2, lmap_r2
        )
        C2_coord_shoes_R2.save(OUT_DIR / "05b_coord_shoes_on_R2.png")
        metrics["coordinate_placements"]["C2_coord_shoes_on_R2"] = {
            "track": "coordinate_placement",
            "output_file": "05b_coord_shoes_on_R2.png",
            **info_c2,
        }

    # C3a & C3b: HYBRID Complete Outfit (Genuine VTON Shirt+Jacket+Trousers + Coordinate Scarf + Coordinate Shoes)
    C3a_hybrid_P2: Image.Image | None = None
    C3b_hybrid_P3: Image.Image | None = None
    if shoe_l_rgba is not None and shoe_r_rgba is not None:
        if C1a_coord_scarf_P2 is not None and "P2_shirt_jacket_trousers" in cached_kps:
            seg_p2, lmap_p2 = cached_segs["P2_shirt_jacket_trousers"]
            C3a_hybrid_P2, info_c3a = place_shoes_coordinate(
                C1a_coord_scarf_P2, shoe_l_rgba, shoe_r_rgba, cached_kps["P2_shirt_jacket_trousers"], seg_p2, lmap_p2
            )
            C3a_hybrid_P2.save(OUT_DIR / "06b_hybrid_P2_vton_apparel_coord_accessories.png")
            metrics["coordinate_placements"]["C3a_hybrid_on_P2"] = {
                "track": "hybrid_vton_apparel_plus_coordinate_accessories",
                "base_vton_file": "03b_vton_shirt_jacket_then_trousers.png",
                "output_file": "06b_hybrid_P2_vton_apparel_coord_accessories.png",
                "shoes_placement": info_c3a,
            }
        if C1b_coord_scarf_P3 is not None and "P3_shirt_trousers_jacket" in cached_kps:
            seg_p3, lmap_p3 = cached_segs["P3_shirt_trousers_jacket"]
            C3b_hybrid_P3, info_c3b = place_shoes_coordinate(
                C1b_coord_scarf_P3, shoe_l_rgba, shoe_r_rgba, cached_kps["P3_shirt_trousers_jacket"], seg_p3, lmap_p3
            )
            C3b_hybrid_P3.save(OUT_DIR / "06c_hybrid_P3_vton_apparel_coord_accessories.png")
            metrics["coordinate_placements"]["C3b_hybrid_on_P3"] = {
                "track": "hybrid_vton_apparel_plus_coordinate_accessories",
                "base_vton_file": "03c_vton_shirt_trousers_then_jacket.png",
                "output_file": "06c_hybrid_P3_vton_apparel_coord_accessories.png",
                "shoes_placement": info_c3b,
            }

    # =====================================================================
    # 4 SEPARATE, CLEARLY LABELLED COMPARISON GRIDS (Tests 1–4)
    # =====================================================================
    make_grid(
        [
            ("Fixed Female Mannequin", mannequin_img),
            ("Reused R1: Shirt Only (Stage 1)", reused_R1),
            ("Reused R2: Shirt->Trousers (Stage 1*)", reused_R2),
            ("[GENUINE VTON] P1: Shirt->Jacket", P1_shirt_jacket),
            ("[GENUINE VTON] P2: Shirt->Jacket->Trousers", P2_shirt_jacket_trousers),
            ("[GENUINE VTON] P3: Shirt->Trousers->Jacket", P3_shirt_trousers_jacket),
        ],
        cols=3,
        out_path=OUT_DIR / "07a_grid_test1_lower_body.png",
    )

    make_grid(
        [
            ("Input: Maroon Scarf (Item 3065)", scarf_img),
            ("[GENUINE VTON] Base P2 (No Scarf)", P2_shirt_jacket_trousers),
            ("[GENUINE VTON] P4: Scarf Probe (tops)", P4_vton_scarf_probe),
            ("[COORD PLACEMENT] C1a: Scarf on P2", C1a_coord_scarf_P2),
            ("[COORD PLACEMENT] C1b: Scarf on P3", C1b_coord_scarf_P3),
            ("[COORD DEBUG] Scarf Cutout", render_on_checker(scarf_rgba)),
        ],
        cols=3,
        out_path=OUT_DIR / "07b_grid_test2_scarf.png",
    )

    make_grid(
        [
            ("Input: Burgundy Sneakers (Item 3066)", shoes_img),
            ("Reused R2: Shirt+Trousers (Barefoot)", reused_R2),
            ("[GENUINE VTON] P5: Shoes Probe (bottoms)", P5_vton_shoes_probe),
            ("[COORD PLACEMENT] C2: Shoes on R2", C2_coord_shoes_R2),
            ("[COORD DEBUG] Shoe Left Cutout", render_on_checker(shoe_l_rgba)),
            ("[COORD DEBUG] Shoe Right Cutout", render_on_checker(shoe_r_rgba)),
        ],
        cols=3,
        out_path=OUT_DIR / "07c_grid_test3_shoes.png",
    )

    make_grid(
        [
            ("Fixed Female Mannequin", mannequin_img),
            ("[GENUINE VTON] P2: Shirt->Jacket->Jeans", P2_shirt_jacket_trousers),
            ("[GENUINE VTON] P3: Shirt->Jeans->Jacket", P3_shirt_trousers_jacket),
            ("[PURE VTON ONLY] P6: 5-Item Chain", P6_vton_only_combined),
            ("[HYBRID: VTON+COORD] C3a (on P2)", C3a_hybrid_P2),
            ("[HYBRID: VTON+COORD] C3b (on P3)", C3b_hybrid_P3),
        ],
        cols=3,
        out_path=OUT_DIR / "07d_grid_test4_combined_outfit.png",
    )

    # Save complete metrics JSON
    (OUT_DIR / "stage3_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Stage 3 COMPLETE. Executed unique VTON passes:", len(executed_passes), flush=True)
    for p in sorted(OUT_DIR.iterdir()):
        print(" -", p.name, p.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        err_text = traceback.format_exc()
        print("FATAL ERROR:\n", err_text, flush=True)
        (OUT_DIR / "stage3_error.txt").write_text(err_text, encoding="utf-8")
        raise
