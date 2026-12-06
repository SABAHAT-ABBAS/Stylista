"""Independent FASHN VTON v1.5 GPU Inference Worker for Stylista.

Runs as a standalone FastAPI service on any self-hosted NVIDIA CUDA GPU machine
(Docker or bare-metal). Completely independent of Kaggle and Stylista's backend DB.

Endpoints:
  - GET  /health         : Reports GPU readiness, dtype, and model load status.
  - POST /v1/tryon-step  : Runs one FASHN VTON v1.5 pass (tops | bottoms | one-pieces)
                           and returns a JPEG base64 image.

Licensing notice: See vton_worker/LICENSES.md. While fashn-vton-1.5 and DWPose are
Apache-2.0, fashn-human-parser inherits the NVIDIA Source Code License for SegFormer
(non-commercial research/evaluation only).
"""
from __future__ import annotations

import base64
import gc
import hmac
import io
import logging
import os
import threading
import time
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, status
from PIL import Image
from pydantic import BaseModel, Field

logger = logging.getLogger("vton_worker")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Stylista VTON GPU Worker", version="1.0.0")

_INFERENCE_LOCK = threading.Lock()
_PIPELINE: Any = None
_PIPELINE_STATE: dict[str, Any] = {
    "status": "not_loaded",
    "device": "unknown",
    "gpu_name": None,
    "dtype": None,
    "error": None,
}


class TryOnStepRequest(BaseModel):
    person_image_b64: str = Field(min_length=16)
    garment_image_b64: str = Field(min_length=16)
    category: Literal["tops", "bottoms", "one-pieces"]
    garment_photo_type: Literal["flat-lay", "model"] = "flat-lay"
    num_timesteps: int = Field(default=30, ge=15, le=40)
    guidance_scale: float = Field(default=1.5, ge=1.0, le=3.0)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)


class TryOnStepResponse(BaseModel):
    image_b64: str
    width: int
    height: int
    duration_sec: float
    dtype: str


def _verify_token(authorization: str | None = Header(default=None)) -> None:
    expected = os.getenv("VTON_WORKER_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token.")
    provided = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid worker token.")


def _select_dtype(torch_mod: Any) -> Any:
    choice = os.getenv("VTON_DTYPE", "auto").strip().lower()
    if choice in ("fp16", "float16"):
        return torch_mod.float16
    if choice in ("bf16", "bfloat16"):
        return torch_mod.bfloat16
    if choice in ("fp32", "float32"):
        return torch_mod.float32
    # Auto: Turing/T4 (sm_75, capability < 8.0) is ~6x faster in float16; Ampere+ uses bfloat16.
    if torch_mod.cuda.is_available():
        major, _ = torch_mod.cuda.get_device_capability(0)
        return torch_mod.float16 if major < 8 else torch_mod.bfloat16
    return torch_mod.float32


def _ensure_pipeline_loaded() -> Any:
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE

    import torch

    allow_cpu = os.getenv("VTON_ALLOW_CPU", "0").strip() == "1"
    if not torch.cuda.is_available() and not allow_cpu:
        _PIPELINE_STATE.update({
            "status": "error",
            "device": "cpu",
            "gpu_name": None,
            "error": "CUDA GPU is required. Set VTON_ALLOW_CPU=1 only for debugging.",
        })
        raise RuntimeError(_PIPELINE_STATE["error"])

    weights_dir = os.getenv("VTON_WEIGHTS_DIR", "/weights").strip() or "/weights"
    if not os.path.isdir(weights_dir):
        _PIPELINE_STATE.update({
            "status": "error",
            "error": "Model weights directory is missing. Run download_weights.py first.",
        })
        raise RuntimeError(_PIPELINE_STATE["error"])

    _PIPELINE_STATE["status"] = "loading"
    from fashn_vton import TryOnPipeline  # type: ignore

    target_dtype = _select_dtype(torch)
    pipeline = TryOnPipeline(weights_dir=weights_dir)
    if torch.cuda.is_available():
        pipeline.inference_dtype = target_dtype
        pipeline.tryon_model = pipeline.tryon_model.to(dtype=target_dtype)
        torch.cuda.empty_cache()

    _PIPELINE = pipeline
    _PIPELINE_STATE.update({
        "status": "ready",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "dtype": str(getattr(pipeline, "inference_dtype", target_dtype)),
        "error": None,
    })
    logger.info("FASHN VTON pipeline loaded: %s", _PIPELINE_STATE)
    return _PIPELINE


@app.on_event("startup")
def _startup_preload() -> None:
    if os.getenv("VTON_PRELOAD", "1").strip() == "1":
        def _bg_load() -> None:
            with _INFERENCE_LOCK:
                try:
                    _ensure_pipeline_loaded()
                except Exception as exc:
                    logger.error("Startup VTON preload failed: %s", exc)

        threading.Thread(target=_bg_load, daemon=True).start()


@app.get("/health")
def health(_: None = Depends(_verify_token)) -> dict[str, Any]:
    return {
        "status": _PIPELINE_STATE["status"],
        "model_loaded": _PIPELINE is not None,
        "device": _PIPELINE_STATE["device"],
        "gpu_name": _PIPELINE_STATE["gpu_name"],
        "dtype": _PIPELINE_STATE["dtype"],
    }


def _decode_rgb_image(b64_data: str, field_name: str) -> Image.Image:
    try:
        raw = base64.b64decode(b64_data)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return img
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid image data for {field_name}.",
        ) from exc


@app.post("/v1/tryon-step", response_model=TryOnStepResponse)
def run_tryon_step(
    payload: TryOnStepRequest,
    _: None = Depends(_verify_token),
) -> TryOnStepResponse:
    person_img = _decode_rgb_image(payload.person_image_b64, "person_image_b64")
    garment_img = _decode_rgb_image(payload.garment_image_b64, "garment_image_b64")

    with _INFERENCE_LOCK:
        try:
            pipeline = _ensure_pipeline_loaded()
        except Exception as exc:
            logger.exception("Pipeline load failed")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="VTON GPU pipeline is not ready.",
            ) from exc

        import torch

        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        try:
            result = pipeline(
                person_image=person_img,
                garment_image=garment_img,
                category=payload.category,
                garment_photo_type=payload.garment_photo_type,
                num_timesteps=payload.num_timesteps,
                guidance_scale=payload.guidance_scale,
                seed=payload.seed,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as exc:
            logger.exception("VTON inference error on category=%s", payload.category)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="VTON inference step failed.",
            ) from exc

        elapsed = round(time.perf_counter() - t0, 2)
        out_img = result.images[0] if hasattr(result, "images") else result[0]
        buf = io.BytesIO()
        out_img.convert("RGB").save(buf, format="JPEG", quality=92)
        return TryOnStepResponse(
            image_b64=base64.b64encode(buf.getvalue()).decode("ascii"),
            width=out_img.width,
            height=out_img.height,
            duration_sec=elapsed,
            dtype=str(getattr(pipeline, "inference_dtype", _PIPELINE_STATE.get("dtype", "unknown"))),
        )
