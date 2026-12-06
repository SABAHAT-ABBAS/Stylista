"""Stylista Experimental Prototype — Stage 1 Refinement.

Isolated Kaggle T4 experiment using Apache-2.0 FASHN VTON v1.5:
  1. Fixes DWPose visualization by passing a NumPy array (not PIL Image) to
     pipeline.pose_model, logs all detected keypoints, and saves visual overlays
     plus the FASHN human-parser segmentation map.
  2. Investigates T4 inference speed with hard evidence: logs actual
     pipeline.inference_dtype, tryon_model parameter dtypes, ONNX providers,
     preprocess vs sampling split, and benchmarks Default dtype vs explicit FP16.
  3. Investigates trouser length distortion by deriving a pixel-exact full-length
     neutral leggings basewear mannequin (preserving exact pose, proportions,
     feet, and background) and comparing trousers try-on on shorts vs leggings.
  4. Runs a combined shirt-and-trousers sequential test (both bottoms->tops and
     tops->bottoms) to verify whether both garments are preserved cleanly.

Zero changes to Stylista production code, outfit composer, LightGBM, or Board.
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
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

WORK_DIR = Path("/kaggle/working")
OUT_DIR = WORK_DIR / "stage1_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPO_DIR = WORK_DIR / "fashn-vton-1.5"
WEIGHTS_DIR = WORK_DIR / "weights"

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


def find_input_dir() -> Path:
    candidates = [
        Path("/kaggle/input/stylista-vton-stage1-inputs"),
        Path("/kaggle/input/datasets/rohanmunir16/stylista-vton-stage1-inputs"),
    ]
    for path in candidates:
        if path.is_dir():
            return path
    for root, _, files in os.walk("/kaggle/input"):
        if "female_mannequin.png" in files:
            return Path(root)
    raise FileNotFoundError(
        f"Could not find female_mannequin.png under /kaggle/input: {list(Path('/kaggle/input').glob('*'))}"
    )


def run(cmd: list[str], cwd: Path | None = None) -> None:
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
        print("Declared pyproject.toml dependencies:", deps, flush=True)
        filtered = [
            dep for dep in deps
            if not dep.lower().lstrip().startswith(("torch==", "torch>", "torch<", "torch~", "torch ", "torchvision"))
            and dep.lower().strip() not in ("torch", "torchvision")
        ]
        if filtered:
            run([sys.executable, "-m", "pip", "install", "-q", *filtered])
            installed_deps = filtered
    run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(repo_dir)])
    return installed_deps


def run_dwpose_and_save(
    pose_model,
    pil_img: Image.Image,
    out_path: Path,
) -> tuple[dict, dict[str, tuple[float, float]]]:
    """Run pipeline.pose_model on a NumPy array and save the keypoint overlay."""
    rgb = np.asarray(pil_img.convert("RGB"))
    # Inspect whether dwpose expects BGR (OpenCV) or RGB — log source snippet once
    src_note = ""
    try:
        src = inspect.getsource(pose_model.__call__)
        src_note = src[:400]
    except Exception:
        pass

    # FASHN dwpose receives BGR or RGB numpy HxWx3; pass BGR if cv2 convention or RGB directly
    arr_input = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if "bgr" in src_note.lower() else rgb
    t0 = time.perf_counter()
    pose_out = pose_model(arr_input)
    pose_sec = round(time.perf_counter() - t0, 3)

    w, h = pil_img.size
    overlay = pil_img.copy()
    draw = ImageDraw.Draw(overlay)

    coords = None
    scores = None
    raw_structure = str(type(pose_out))
    if isinstance(pose_out, dict):
        raw_structure = f"dict(keys={list(pose_out.keys())})"
        if "bodies" in pose_out and isinstance(pose_out["bodies"], dict):
            cand = np.asarray(pose_out["bodies"].get("candidate", []))
            subset = np.asarray(pose_out["bodies"].get("subset", []))
            raw_structure += f" candidate={cand.shape} subset={subset.shape}"
            if cand.ndim == 2 and cand.shape[1] >= 2:
                # subset[0] maps body keypoint index 0..17 -> row index in candidate (or -1)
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
        elif "keypoints" in pose_out:
            arr = np.asarray(pose_out["keypoints"])
            coords = arr[0] if arr.ndim == 3 else arr
            if "scores" in pose_out:
                sc = np.asarray(pose_out["scores"])
                scores = sc[0] if sc.ndim >= 2 else sc
    elif isinstance(pose_out, tuple):
        raw_structure = f"tuple(shapes={[np.asarray(x).shape for x in pose_out]})"
        a0 = np.asarray(pose_out[0])
        a1 = np.asarray(pose_out[1]) if len(pose_out) > 1 else None
        if a0.ndim == 3 and a0.shape[-1] >= 2:
            coords = a0[0]
            scores = a1[0] if (a1 is not None and a1.ndim >= 2) else a1
        elif a0.ndim == 2 and a0.shape[-1] >= 2:
            coords = a0
            scores = a1
    elif isinstance(pose_out, np.ndarray):
        raw_structure = f"ndarray(shape={pose_out.shape})"
        coords = pose_out[0] if pose_out.ndim == 3 else pose_out

    pixel_pts: dict[int, tuple[float, float]] = {}
    named_pts: dict[str, tuple[float, float]] = {}
    kp_records: list[dict] = []

    if coords is not None and len(coords) >= 14:
        valid_xy = coords[:, :2][np.isfinite(coords[:, :2])]
        max_val = float(np.max(valid_xy)) if valid_xy.size else 0.0
        is_norm = 0.0 < max_val <= 1.5
        for idx in range(min(18, len(coords))):
            x_raw = float(coords[idx, 0])
            y_raw = float(coords[idx, 1])
            if coords.shape[1] >= 3:
                conf = float(coords[idx, 2])
            elif scores is not None and np.ndim(scores) == 1 and idx < len(scores):
                conf = float(scores[idx])
            else:
                conf = 1.0
            if x_raw >= 0 and y_raw >= 0 and (x_raw > 0 or y_raw > 0) and conf > 0:
                px = x_raw * w if is_norm else x_raw
                py = y_raw * h if is_norm else y_raw
                name = OPENPOSE18_NAMES[idx] if idx < len(OPENPOSE18_NAMES) else f"kp_{idx}"
                pixel_pts[idx] = (px, py)
                named_pts[name] = (px, py)
                kp_records.append({"index": idx, "name": name, "x": round(px, 1), "y": round(py, 1), "score": round(conf, 3)})

        for a, b in OPENPOSE18_LIMBS:
            if a in pixel_pts and b in pixel_pts:
                draw.line([pixel_pts[a], pixel_pts[b]], fill=(0, 175, 255), width=5)
        for idx, (px, py) in pixel_pts.items():
            r = 8
            draw.ellipse([px - r, py - r, px + r, py + r], fill=(235, 45, 75), outline=(255, 255, 255), width=2)
            label = OPENPOSE18_NAMES[idx] if idx < len(OPENPOSE18_NAMES) else str(idx)
            draw.text((px + 10, py - 8), f"{label} ({int(px)},{int(py)})", fill=(20, 20, 20))

    overlay.save(out_path)
    essential = {
        "neck", "r_shoulder", "l_shoulder", "r_elbow", "l_elbow",
        "r_wrist", "l_wrist", "r_hip", "l_hip", "r_knee", "l_knee",
        "r_ankle", "l_ankle",
    }
    missing = sorted(essential - set(named_pts.keys()))
    info = {
        "verified": len(missing) == 0,
        "duration_sec": pose_sec,
        "raw_structure": raw_structure,
        "detected_count": len(kp_records),
        "missing_essential_keypoints": missing,
        "keypoints": kp_records,
        "output_file": out_path.name,
    }
    return info, named_pts


def inspect_human_parser_and_build_leggings_mannequin(
    hp_model,
    mannequin_img: Image.Image,
    keypoints: dict[str, tuple[float, float]],
) -> tuple[Image.Image, dict]:
    """Run FASHN human parser on the base mannequin, save its segmentation map,
    and construct a pixel-exact full-length neutral fitted leggings basewear
    mannequin preserving 100% of original pose, proportions, feet & background."""
    rgb = np.asarray(mannequin_img.convert("RGB"))
    h, w, _ = rgb.shape
    hp_info: dict = {}

    # Inspect hp_model API cleanly
    seg_map = None
    id2label: dict[int, str] = {}
    try:
        if hasattr(hp_model, "predict"):
            seg_raw = hp_model.predict(rgb)
        else:
            seg_raw = hp_model(rgb)
        seg_map = np.asarray(seg_raw)
        if seg_map.ndim == 3:
            seg_map = seg_map[0]
        if seg_map.shape != (h, w):
            seg_map = cv2.resize(seg_map.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        for attr in ("id2label", "labels", "CLASSES", "label_names"):
            if hasattr(hp_model, attr):
                val = getattr(hp_model, attr)
                if isinstance(val, dict):
                    id2label = {int(k): str(v) for k, v in val.items()}
                elif isinstance(val, (list, tuple)):
                    id2label = {i: str(v) for i, v in enumerate(val)}
                break
        if not id2label and hasattr(hp_model, "model") and hasattr(hp_model.model, "config"):
            cfg_map = getattr(hp_model.model.config, "id2label", {})
            id2label = {int(k): str(v) for k, v in cfg_map.items()}
        present_ids = [int(x) for x in np.unique(seg_map)]
        hp_info["present_labels"] = {i: id2label.get(i, f"class_{i}") for i in present_ids}
        hp_info["seg_shape"] = list(seg_map.shape)

        # Save colorized segmentation preview
        rng = np.random.default_rng(7)
        palette = rng.integers(50, 235, size=(64, 3), dtype=np.uint8)
        palette[0] = np.array([240, 240, 240], dtype=np.uint8)
        vis = palette[np.clip(seg_map.astype(int), 0, 63)]
        blended = (0.45 * rgb + 0.55 * vis).astype(np.uint8)
        Image.fromarray(blended).save(OUT_DIR / "01c_human_parser_segmentation.png")
    except Exception as exc:
        hp_info["error"] = f"{type(exc).__name__}: {exc}"

    # Determine ankle cutoff y-coordinate (keep bare feet completely untouched)
    ankle_ys = [keypoints[k][1] for k in ("l_ankle", "r_ankle") if k in keypoints]
    hip_ys = [keypoints[k][1] for k in ("l_hip", "r_hip") if k in keypoints]
    ankle_y = int(min(ankle_ys) - 8) if ankle_ys else int(h * 0.875)
    hip_y = int(min(hip_ys)) if hip_ys else int(h * 0.45)

    # Identify bare leg pixels + existing shorts pixels
    leg_mask = np.zeros((h, w), dtype=bool)
    shorts_mask = np.zeros((h, w), dtype=bool)
    if seg_map is not None and id2label:
        for cid, cname in id2label.items():
            low = cname.lower()
            if "leg" in low:
                leg_mask |= (seg_map == cid)
            if any(tok in low for tok in ("short", "pant", "bottom", "skirt")):
                shorts_mask |= (seg_map == cid)

    # Fallback / refinement using exact mannequin warm-ivory skin hue if parser didn't expose leg labels
    if leg_mask.sum() < 2000:
        r_ch, g_ch, b_ch = rgb[..., 0].astype(int), rgb[..., 1].astype(int), rgb[..., 2].astype(int)
        warm_ivory = (r_ch - b_ch >= 14) & (g_ch - b_ch >= 8) & (r_ch > 140)
        yy, xx = np.ogrid[:h, :w]
        in_leg_box = (yy >= int(h * 0.50)) & (yy <= ankle_y) & (xx >= int(w * 0.34)) & (xx <= int(w * 0.66))
        leg_mask = warm_ivory & in_leg_box
        hp_info["leg_mask_source"] = "color_fallback"
    else:
        leg_mask &= (np.arange(h)[:, None] <= ankle_y) & (np.arange(h)[:, None] >= hip_y)
        hp_info["leg_mask_source"] = "fashn_human_parser"

    # Measure the exact neutral heather-grey shade from the existing mannequin shorts
    if shorts_mask.sum() > 500:
        shorts_pixels = rgb[shorts_mask].astype(np.float32)
        target_mean_rgb = shorts_pixels.mean(axis=0)  # ~[176, 177, 176]
        target_std_lum = float(np.std(shorts_pixels.mean(axis=1)))
    else:
        target_mean_rgb = np.array([172.0, 173.0, 172.0], dtype=np.float32)
        target_std_lum = 18.0

    # Transfer realistic matte heather-grey fabric shading onto the bare legs
    # while preserving the exact 3D cylindrical leg shading & soft seam at ankles!
    leggings_rgb = rgb.astype(np.float32).copy()
    if leg_mask.sum() > 500:
        # Smooth mask edges slightly (1.5px anti-aliasing)
        mask_f = cv2.GaussianBlur(leg_mask.astype(np.float32), (5, 5), 1.0)
        # Preserve original leg luminance contrast mapped to the shorts' matte grey tone
        leg_lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
        src_mean = float(leg_lum[leg_mask].mean())
        src_std = max(float(leg_lum[leg_mask].std()), 1.0)
        norm_shade = (leg_lum - src_mean) / src_std
        # Subtle heather knit micro-grain matching the grey shorts
        grain_rng = np.random.default_rng(42)
        grain = grain_rng.normal(0.0, 2.2, size=(h, w)).astype(np.float32)
        target_lum = np.clip(float(target_mean_rgb.mean()) + norm_shade * min(target_std_lum, 20.0) + grain, 85.0, 225.0)
        grey_ratio = target_mean_rgb / max(float(target_mean_rgb.mean()), 1.0)
        painted = target_lum[..., None] * grey_ratio[None, None, :]
        # Slightly darken right at the ankle cuff seam (3px band) for natural hem realism
        cuff_band = leg_mask & (np.arange(h)[:, None] >= ankle_y - 4) & (np.arange(h)[:, None] <= ankle_y)
        painted[cuff_band] *= 0.90

        leggings_rgb = leggings_rgb * (1.0 - mask_f[..., None]) + painted * mask_f[..., None]

    leggings_img = Image.fromarray(np.clip(leggings_rgb, 0, 255).astype(np.uint8))
    leggings_img.save(OUT_DIR / "00_derived_leggings_mannequin.png")
    hp_info["ankle_y"] = ankle_y
    hp_info["leg_mask_pixels"] = int(leg_mask.sum())
    hp_info["target_shorts_rgb"] = [round(float(x), 1) for x in target_mean_rgb]
    return leggings_img, hp_info


def measure_trouser_leg_coverage(
    base_img: Image.Image,
    tryon_img: Image.Image,
    keypoints: dict[str, tuple[float, float]],
) -> dict:
    """Quantify where the rendered blue trousers start/end relative to hip->ankle."""
    tw, th = tryon_img.size
    bw, bh = base_img.size
    scale_y = th / float(bh)
    hip_y = int(np.mean([keypoints[k][1] for k in ("l_hip", "r_hip") if k in keypoints]) * scale_y) if any(k in keypoints for k in ("l_hip", "r_hip")) else int(th * 0.48)
    ankle_y = int(np.mean([keypoints[k][1] for k in ("l_ankle", "r_ankle") if k in keypoints]) * scale_y) if any(k in keypoints for k in ("l_ankle", "r_ankle")) else int(th * 0.89)

    arr = np.asarray(tryon_img.convert("RGB")).astype(int)
    # Detect blue denim pixels (B noticeably higher than R)
    denim_mask = (arr[..., 2] - arr[..., 0] >= 18) & (arr[..., 2] > 60)
    # Focus on central body columns
    denim_mask[:, : int(tw * 0.25)] = False
    denim_mask[:, int(tw * 0.75):] = False
    rows = np.flatnonzero(denim_mask.sum(axis=1) > 20)
    if rows.size == 0:
        return {"detected": False}
    top_y, bottom_y = int(rows[0]), int(rows[-1])
    leg_span = max(1, ankle_y - hip_y)
    coverage_pct = round(100.0 * (bottom_y - hip_y) / leg_span, 1)
    return {
        "detected": True,
        "trouser_top_y": top_y,
        "trouser_bottom_y": bottom_y,
        "hip_y": hip_y,
        "ankle_y": ankle_y,
        "hip_to_ankle_coverage_pct": coverage_pct,
    }


def make_grid(panels: list[tuple[str, Image.Image]], cols: int, out_path: Path) -> None:
    tile_w, tile_h, label_h = 400, 540, 44
    rows = (len(panels) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), (248, 246, 242))
    gdraw = ImageDraw.Draw(grid)
    for idx, (title, img) in enumerate(panels):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, r * (tile_h + label_h)
        fitted = img.copy()
        fitted.thumbnail((tile_w - 18, tile_h - 14), Image.LANCZOS)
        px = x0 + (tile_w - fitted.width) // 2
        py = y0 + label_h + (tile_h - fitted.height) // 2
        grid.paste(fitted, (px, py))
        gdraw.rectangle([x0, y0, x0 + tile_w, y0 + label_h], fill=(38, 36, 34))
        gdraw.text((x0 + 12, y0 + 14), title, fill=(255, 255, 255))
    grid.save(out_path)


def main() -> None:
    import torch

    input_dir = find_input_dir()
    print("Using INPUT_DIR:", input_dir, flush=True)

    metrics: dict = {
        "stage": "Stage 1 Refinement — DWPose, T4 Dtype Speed Benchmark, Leggings Basewear, Combined Test",
        "model": "fashn-ai/fashn-vton-1.5 (Apache-2.0)",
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
            "torch_is_bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        },
        "steps": {},
    }
    print("Environment:", json.dumps(metrics["environment"], indent=2), flush=True)

    mannequin_src = input_dir / "female_mannequin.png"
    shirt_src = input_dir / "shirt_flatlay.jpg"
    trousers_src = input_dir / "trousers_flatlay.jpg"
    for src, dst_name in [
        (mannequin_src, "00_input_female_mannequin.png"),
        (shirt_src, "00_input_shirt_flatlay.jpg"),
        (trousers_src, "00_input_trousers_flatlay.jpg"),
    ]:
        shutil.copy2(src, OUT_DIR / dst_name)

    # 1. Install fashn-vton-1.5 & download weights
    t0 = time.perf_counter()
    if not REPO_DIR.is_dir():
        run(["git", "clone", "--depth", "1", "https://github.com/fashn-AI/fashn-vton-1.5.git", str(REPO_DIR)])
    install_fashn_without_overwriting_torch(REPO_DIR)
    import onnxruntime as ort
    metrics["environment"]["onnxruntime_providers"] = ort.get_available_providers()
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    run([sys.executable, str(REPO_DIR / "scripts" / "download_weights.py"), "--weights-dir", str(WEIGHTS_DIR)], cwd=REPO_DIR)
    metrics["steps"]["install_and_download_sec"] = round(time.perf_counter() - t0, 2)

    sys.path.insert(0, str(REPO_DIR / "src"))
    from fashn_vton import TryOnPipeline

    # 2. Load pipeline and inspect exact internal dtypes & setup code
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    pipeline = TryOnPipeline(weights_dir=str(WEIGHTS_DIR))
    load_sec = round(time.perf_counter() - t_load, 2)

    default_inference_dtype = getattr(pipeline, "inference_dtype", None)
    tryon_param_dtypes = sorted({str(p.dtype) for p in pipeline.tryon_model.parameters()})
    setup_src = ""
    try:
        setup_src = inspect.getsource(TryOnPipeline._setup_tryon_model)
    except Exception:
        pass
    metrics["steps"]["pipeline_inspection"] = {
        "load_sec": load_sec,
        "vram": gpu_mem_mb(),
        "default_inference_dtype": str(default_inference_dtype),
        "tryon_model_param_dtypes": tryon_param_dtypes,
        "setup_tryon_model_source": setup_src,
    }
    print("Pipeline dtype inspection:", json.dumps(metrics["steps"]["pipeline_inspection"], indent=2), flush=True)

    mannequin_shorts = Image.open(mannequin_src).convert("RGB")
    shirt_img = Image.open(shirt_src).convert("RGB")
    trousers_img = Image.open(trousers_src).convert("RGB")

    # 3. TASK 1 — Fixed DWPose visualization on original mannequin
    dwpose_orig_info, orig_kps = run_dwpose_and_save(
        pipeline.pose_model,
        mannequin_shorts,
        OUT_DIR / "01a_dwpose_original_mannequin.png",
    )
    metrics["steps"]["dwpose_original_mannequin"] = dwpose_orig_info
    print("DWPose original mannequin:", json.dumps(dwpose_orig_info, indent=2), flush=True)

    # 4. Derive pixel-exact full-length neutral leggings mannequin & run DWPose on it too
    mannequin_leggings, hp_info = inspect_human_parser_and_build_leggings_mannequin(
        pipeline.hp_model, mannequin_shorts, orig_kps
    )
    metrics["steps"]["leggings_mannequin_derivation"] = hp_info
    dwpose_leg_info, leg_kps = run_dwpose_and_save(
        pipeline.pose_model,
        mannequin_leggings,
        OUT_DIR / "01b_dwpose_leggings_mannequin.png",
    )
    metrics["steps"]["dwpose_leggings_mannequin"] = dwpose_leg_info
    print("DWPose leggings mannequin:", json.dumps(dwpose_leg_info, indent=2), flush=True)

    # Instrument _sample to measure exact preprocess vs diffusion sampling time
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

    def run_tryon(
        step_name: str,
        person_img: Image.Image,
        garment_img: Image.Image,
        category: str,
        out_filename: str,
        *,
        num_timesteps: int = 30,
    ) -> tuple[Image.Image, dict]:
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        before_n = len(sample_timings)
        t_start = time.perf_counter()
        result = pipeline(
            person_image=person_img,
            garment_image=garment_img,
            category=category,
            garment_photo_type="flat-lay",
            num_timesteps=num_timesteps,
            guidance_scale=1.5,
            seed=42,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_sec = round(time.perf_counter() - t_start, 2)
        sampling_sec = sample_timings[before_n] if len(sample_timings) > before_n else None
        preprocess_sec = round(total_sec - sampling_sec, 2) if sampling_sec is not None else None
        out_img = result.images[0] if hasattr(result, "images") else result[0]
        arr = np.asarray(out_img)
        stats = {
            "category": category,
            "num_timesteps": num_timesteps,
            "inference_dtype": str(getattr(pipeline, "inference_dtype", "unknown")),
            "model_param_dtypes": sorted({str(p.dtype) for p in pipeline.tryon_model.parameters()}),
            "total_duration_sec": total_sec,
            "sampling_duration_sec": sampling_sec,
            "preprocess_duration_sec": preprocess_sec,
            "output_size": list(out_img.size),
            "pixel_min": int(arr.min()),
            "pixel_max": int(arr.max()),
            "pixel_mean": round(float(arr.mean()), 2),
            "vram": gpu_mem_mb(),
            "output_file": out_filename,
        }
        out_img.save(OUT_DIR / out_filename)
        metrics["steps"][step_name] = stats
        print(f"Completed {step_name}:", json.dumps(stats, indent=2), flush=True)
        return out_img, stats

    # 5. TASK 3 — T4 Inference Speed & Dtype Benchmark (Default dtype vs explicit FP16)
    shirt_default_img, default_stats = run_tryon(
        "benchmark_shirt_default_dtype_30steps",
        mannequin_shorts,
        shirt_img,
        "tops",
        "02a_shirt_default_dtype.png",
        num_timesteps=30,
    )

    # Now switch pipeline explicitly to torch.float16 and benchmark on the EXACT same input
    fp16_ok = False
    shirt_fp16_img = None
    try:
        pipeline.inference_dtype = torch.float16
        pipeline.tryon_model = pipeline.tryon_model.to(dtype=torch.float16)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shirt_fp16_img, fp16_stats = run_tryon(
            "benchmark_shirt_fp16_30steps",
            mannequin_shorts,
            shirt_img,
            "tops",
            "02b_shirt_fp16_30steps.png",
            num_timesteps=30,
        )
        # Check for black/NaN corruption
        arr_fp16 = np.asarray(shirt_fp16_img)
        if arr_fp16.max() > 20 and arr_fp16.std() > 10:
            fp16_ok = True
            speedup = round(default_stats["total_duration_sec"] / max(fp16_stats["total_duration_sec"], 0.1), 2)
            metrics["steps"]["dtype_benchmark_summary"] = {
                "default_dtype": default_stats["inference_dtype"],
                "default_sec": default_stats["total_duration_sec"],
                "fp16_sec": fp16_stats["total_duration_sec"],
                "speedup_factor": speedup,
                "fp16_valid_image": True,
                "mean_abs_pixel_diff_vs_default": round(
                    float(np.mean(np.abs(np.asarray(shirt_default_img, dtype=float) - arr_fp16.astype(float)))), 2
                ),
            }
            # Also benchmark FP16 at 20 timesteps
            run_tryon(
                "benchmark_shirt_fp16_20steps",
                mannequin_shorts,
                shirt_img,
                "tops",
                "02c_shirt_fp16_20steps.png",
                num_timesteps=20,
            )
        else:
            metrics["steps"]["dtype_benchmark_summary"] = {
                "fp16_valid_image": False,
                "reason": "FP16 output appeared corrupted/blank; reverting to default dtype.",
            }
    except Exception as exc:
        metrics["steps"]["dtype_benchmark_summary"] = {
            "fp16_valid_image": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    if not fp16_ok and default_inference_dtype is not None:
        pipeline.inference_dtype = default_inference_dtype
        pipeline.tryon_model = pipeline.tryon_model.to(dtype=default_inference_dtype)

    # 6. TASK 2 — Trouser Length Investigation (Shorts Mannequin vs Full-Length Leggings Mannequin)
    trousers_on_shorts, _ = run_tryon(
        "trousers_on_shorts_mannequin",
        mannequin_shorts,
        trousers_img,
        "bottoms",
        "03a_trousers_on_shorts_mannequin.png",
        num_timesteps=30,
    )
    trousers_on_leggings, _ = run_tryon(
        "trousers_on_leggings_mannequin",
        mannequin_leggings,
        trousers_img,
        "bottoms",
        "03b_trousers_on_leggings_mannequin.png",
        num_timesteps=30,
    )
    metrics["steps"]["trouser_length_analysis"] = {
        "on_shorts_mannequin": measure_trouser_leg_coverage(mannequin_shorts, trousers_on_shorts, orig_kps),
        "on_leggings_mannequin": measure_trouser_leg_coverage(mannequin_leggings, trousers_on_leggings, leg_kps),
    }
    print("Trouser length analysis:", json.dumps(metrics["steps"]["trouser_length_analysis"], indent=2), flush=True)

    make_grid(
        [
            ("Input: Full-Length Trousers", trousers_img),
            ("On Shorts Mannequin", trousers_on_shorts),
            ("On Leggings Mannequin", trousers_on_leggings),
        ],
        cols=3,
        out_path=OUT_DIR / "03c_trousers_length_comparison.png",
    )

    # 7. TASK 5 — Combined Shirt + Trousers Test on the Same (Leggings) Mannequin
    # Order A: Bottoms first -> Tops second
    combined_b_then_t, _ = run_tryon(
        "combined_bottoms_then_tops",
        trousers_on_leggings,
        shirt_img,
        "tops",
        "04a_combined_bottoms_then_tops.png",
        num_timesteps=30,
    )
    # Order B: Tops first -> Bottoms second
    shirt_on_leggings, _ = run_tryon(
        "shirt_on_leggings_mannequin",
        mannequin_leggings,
        shirt_img,
        "tops",
        "04b_shirt_on_leggings_mannequin.png",
        num_timesteps=30,
    )
    combined_t_then_b, _ = run_tryon(
        "combined_tops_then_bottoms",
        shirt_on_leggings,
        trousers_img,
        "bottoms",
        "04c_combined_tops_then_bottoms.png",
        num_timesteps=30,
    )

    # 8. Build Comprehensive Visual Summary Grid
    summary_panels = [
        ("Original Mannequin (Shorts)", mannequin_shorts),
        ("DWPose Keypoints (Original)", Image.open(OUT_DIR / "01a_dwpose_original_mannequin.png").convert("RGB")),
        ("Derived Leggings Mannequin", mannequin_leggings),
        ("Trousers on Shorts", trousers_on_shorts),
        ("Trousers on Leggings", trousers_on_leggings),
        ("Shirt on Leggings", shirt_on_leggings),
        ("Combined: Bottoms -> Tops", combined_b_then_t),
        ("Combined: Tops -> Bottoms", combined_t_then_b),
        ("Shirt FP16 (30 steps)" if shirt_fp16_img else "Shirt Default Dtype", shirt_fp16_img or shirt_default_img),
    ]
    make_grid(summary_panels, cols=3, out_path=OUT_DIR / "05_stage1_refined_summary_grid.png")

    (OUT_DIR / "stage1_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Stage 1 Refinement COMPLETE. Outputs saved to:", OUT_DIR, flush=True)
    for p in sorted(OUT_DIR.iterdir()):
        print(" -", p.name, p.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err_text = traceback.format_exc()
        print("FATAL ERROR:\n", err_text, flush=True)
        (OUT_DIR / "stage1_error.txt").write_text(err_text, encoding="utf-8")
        raise
