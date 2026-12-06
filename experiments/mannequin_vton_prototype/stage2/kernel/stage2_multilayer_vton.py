"""Stylista Experimental Prototype — Stage 2: Multi-Layer Virtual Try-On Testing.

Isolated Kaggle T4 experiment using Apache-2.0 FASHN VTON v1.5 in explicit
torch.float16 (30 inference steps, seed=42).

Tests:
  - Test A: Shirt + Sweater on the same fixed female mannequin
      Order A1: Shirt -> Striped Crewneck Sweater
      Order A2: Striped Crewneck Sweater -> Shirt
      Diagnostic A3: Shirt -> Navy V-Neck Sweater Vest (isolates sleeve & collar preservation)
  - Test B: Shirt + Sweater + Jacket
      Order B1: (Shirt -> Striped Sweater) -> Open Denim Jacket
      Order B2: (Shirt -> Navy V-Neck Vest) -> Open Denim Jacket
      Order B3: (Open Denim Jacket) -> Striped Sweater (reverse order check)

Repo and weights are stored in /tmp so /kaggle/working only exports clean outputs.
Zero changes to Stylista production code, outfit composer, LightGBM, or Board preview.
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

import numpy as np
from PIL import Image, ImageDraw

WORK_DIR = Path("/kaggle/working")
OUT_DIR = WORK_DIR / "stage2_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPO_DIR = Path("/tmp/fashn-vton-1.5")
WEIGHTS_DIR = Path("/tmp/fashn_weights")


def find_input_dir() -> Path:
    candidates = [
        Path("/kaggle/input/stylista-vton-stage2-multilayer-inputs"),
        Path("/kaggle/input/datasets/rohanmunir16/stylista-vton-stage2-multilayer-inputs"),
    ]
    for path in candidates:
        if path.is_dir():
            return path
    for root, _, files in os.walk("/kaggle/input"):
        if "female_mannequin.png" in files and "jacket_denim_open.jpg" in files:
            return Path(root)
    raise FileNotFoundError(
        f"Could not find Stage 2 inputs under /kaggle/input: {list(Path('/kaggle/input').glob('*'))}"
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


def make_grid(panels: list[tuple[str, Image.Image]], cols: int, out_path: Path) -> None:
    tile_w, tile_h, label_h = 410, 550, 44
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
        "stage": "Stage 2 — Multi-Layer Virtual Try-On Testing",
        "model": "fashn-ai/fashn-vton-1.5 (Apache-2.0)",
        "config": {
            "target_dtype": "torch.float16",
            "num_timesteps": 30,
            "guidance_scale": 1.5,
            "seed": 42,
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
        "inferences": {},
    }

    # Copy original inputs into stage2_outputs/
    mannequin_src = input_dir / "female_mannequin.png"
    shirt_src = input_dir / "shirt_pink_buttondown.jpg"
    sweater_src = input_dir / "sweater_striped_crewneck.jpg"
    vest_src = input_dir / "sweater_navy_vneck_vest.jpg"
    jacket_src = input_dir / "jacket_denim_open.jpg"

    for src, dst in [
        (mannequin_src, "00_input_female_mannequin.png"),
        (shirt_src, "00_input_shirt_pink_buttondown.jpg"),
        (sweater_src, "00_input_sweater_striped_crewneck.jpg"),
        (vest_src, "00_input_sweater_navy_vneck_vest.jpg"),
        (jacket_src, "00_input_jacket_denim_open.jpg"),
    ]:
        shutil.copy2(src, OUT_DIR / dst)

    # 1. Install fashn-vton-1.5 and download weights into /tmp
    t0 = time.perf_counter()
    if not REPO_DIR.is_dir():
        run(["git", "clone", "--depth", "1", "https://github.com/fashn-AI/fashn-vton-1.5.git", str(REPO_DIR)])
    install_fashn_without_overwriting_torch(REPO_DIR)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    run([sys.executable, str(REPO_DIR / "scripts" / "download_weights.py"), "--weights-dir", str(WEIGHTS_DIR)], cwd=REPO_DIR)
    metrics["install_and_download_sec"] = round(time.perf_counter() - t0, 2)

    sys.path.insert(0, str(REPO_DIR / "src"))
    from fashn_vton import TryOnPipeline

    metrics["pipeline_call_signature"] = str(inspect.signature(TryOnPipeline.__call__))
    try:
        metrics["pipeline_category_labels"] = dict(TryOnPipeline.CATEGORY_TO_LABEL)
    except Exception:
        pass
    print("TryOnPipeline.__call__ signature:", metrics["pipeline_call_signature"], flush=True)

    # 2. Load pipeline and switch EXPLICITLY to torch.float16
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

    # Instrument _sample for exact preprocess vs sampling split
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

    def run_pass(
        name: str,
        person_img: Image.Image,
        garment_img: Image.Image,
        out_filename: str,
        *,
        category: str = "tops",
        garment_photo_type: str = "flat-lay",
        num_timesteps: int = 30,
    ) -> Image.Image:
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        caught_warnings: list[str] = []
        before_n = len(sample_timings)
        t_start = time.perf_counter()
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
            "category": category,
            "garment_photo_type": garment_photo_type,
            "actual_dtype": str(pipeline.inference_dtype),
            "model_param_dtypes": sorted({str(p.dtype) for p in pipeline.tryon_model.parameters()}),
            "num_timesteps": num_timesteps,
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
        metrics["inferences"][name] = stats
        print(f"Completed {name}:", json.dumps(stats, indent=2), flush=True)
        return out_img

    mannequin_img = Image.open(mannequin_src).convert("RGB")
    shirt_img = Image.open(shirt_src).convert("RGB")
    sweater_img = Image.open(sweater_src).convert("RGB")
    vest_img = Image.open(vest_src).convert("RGB")
    jacket_img = Image.open(jacket_src).convert("RGB")

    # =====================================================================
    # TEST A — SHIRT + SWEATER (Both Orders + V-Neck Vest Diagnostic)
    # =====================================================================
    # Order A1: Shirt -> Striped Crewneck Sweater
    shirt_only = run_pass("A1_step1_shirt_only", mannequin_img, shirt_img, "01_base_shirt_only.png")
    shirt_then_sweater = run_pass(
        "A1_step2_shirt_then_sweater",
        shirt_only,
        sweater_img,
        "02a_testA_shirt_then_sweater.png",
    )

    # Order A2: Striped Crewneck Sweater -> Shirt
    sweater_only = run_pass("A2_step1_sweater_only", mannequin_img, sweater_img, "02b_base_sweater_only.png")
    sweater_then_shirt = run_pass(
        "A2_step2_sweater_then_shirt",
        sweater_only,
        shirt_img,
        "02c_testA_sweater_then_shirt.png",
    )

    # Diagnostic A3: Shirt -> Navy V-Neck Sweater Vest (tests collar + sleeve preservation)
    shirt_then_vest = run_pass(
        "A3_diagnostic_shirt_then_vneck_vest",
        shirt_only,
        vest_img,
        "02d_diagnostic_shirt_then_vneck_vest.png",
    )

    make_grid(
        [
            ("Input: Pink Shirt", shirt_img),
            ("Input: Striped Sweater", sweater_img),
            ("Input: Navy V-Neck Vest", vest_img),
            ("Step 1: Shirt Only", shirt_only),
            ("Order A1: Shirt -> Sweater", shirt_then_sweater),
            ("Order A2: Sweater -> Shirt", sweater_then_shirt),
            ("Baseline: Sweater Only", sweater_only),
            ("Diag A3: Shirt -> V-Neck Vest", shirt_then_vest),
            ("Original Mannequin", mannequin_img),
        ],
        cols=3,
        out_path=OUT_DIR / "04a_testA_comparison_grid.png",
    )

    # =====================================================================
    # TEST B — SHIRT + SWEATER + JACKET (Multiple Orders)
    # =====================================================================
    # Order B1: (Shirt -> Striped Sweater) -> Open Denim Jacket
    b1_shirt_sweater_jacket = run_pass(
        "B1_shirt_sweater_then_jacket",
        shirt_then_sweater,
        jacket_img,
        "03a_testB_shirt_sweater_then_jacket.png",
    )

    # Order B2: (Shirt -> Navy V-Neck Vest) -> Open Denim Jacket
    b2_shirt_vest_jacket = run_pass(
        "B2_shirt_vest_then_jacket",
        shirt_then_vest,
        jacket_img,
        "03b_testB_shirt_vest_then_jacket.png",
    )

    # Order B3: Baseline Jacket Only & Reverse Order (Jacket -> Striped Sweater)
    jacket_only = run_pass("B3_step1_jacket_only", mannequin_img, jacket_img, "03c_base_jacket_only.png")
    b3_jacket_then_sweater = run_pass(
        "B3_step2_jacket_then_sweater",
        jacket_only,
        sweater_img,
        "03d_testB_reverse_jacket_then_sweater.png",
    )

    make_grid(
        [
            ("Input: Open Denim Jacket", jacket_img),
            ("Baseline: Jacket Only", jacket_only),
            ("Order B1: Shirt->Sweater->Jacket", b1_shirt_sweater_jacket),
            ("Order B2: Shirt->Vest->Jacket", b2_shirt_vest_jacket),
            ("Order B3: Jacket->Sweater (Rev)", b3_jacket_then_sweater),
            ("Input: Shirt->Sweater", shirt_then_sweater),
        ],
        cols=3,
        out_path=OUT_DIR / "04b_testB_comparison_grid.png",
    )

    # Master summary comparison grid across all processing orders
    make_grid(
        [
            ("Fixed Female Mannequin", mannequin_img),
            ("Shirt Only", shirt_only),
            ("Sweater Only", sweater_only),
            ("Test A1: Shirt -> Sweater", shirt_then_sweater),
            ("Test A2: Sweater -> Shirt", sweater_then_shirt),
            ("Diag A3: Shirt -> V-Neck Vest", shirt_then_vest),
            ("Jacket Only", jacket_only),
            ("Test B1: Shirt->Sweater->Jacket", b1_shirt_sweater_jacket),
            ("Test B2: Shirt->Vest->Jacket", b2_shirt_vest_jacket),
        ],
        cols=3,
        out_path=OUT_DIR / "05_stage2_full_comparison_grid.png",
    )

    (OUT_DIR / "stage2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Stage 2 COMPLETE. Outputs saved to:", OUT_DIR, flush=True)
    for p in sorted(OUT_DIR.iterdir()):
        print(" -", p.name, p.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        err_text = traceback.format_exc()
        print("FATAL ERROR:\n", err_text, flush=True)
        (OUT_DIR / "stage2_error.txt").write_text(err_text, encoding="utf-8")
        raise
