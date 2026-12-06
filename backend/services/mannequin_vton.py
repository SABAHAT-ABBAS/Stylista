"""Mannequin Virtual Try-On orchestration, validation, caching, and persistent job tracking.

Design invariants:
  - Uses ONLY validated core apparel in Stage 3's winning order:
    base_top (tops) -> bottoms (bottoms) -> mid_layer (tops) -> outerwear (tops),
    or one_piece (one-pieces) -> outerwear (tops).
  - Explicitly excludes shoes, scarves/mufflers/dupattas, hijabs, bags, and accessories
    from VTON inference (returned cleanly in excluded_items for UI transparency).
  - Never substitutes a female mannequin for a male outfit or vice versa.
  - Male mannequin try-on stays disabled until a fixed male mannequin is validated.
  - Delegates GPU inference over HTTP to the independent `vton_worker/` service
    configured via VTON_WORKER_URL (never runs VTON on the laptop CPU, never uses Kaggle).
  - Persists job JSON state atomically to disk so job status is recoverable across
    backend restarts, while keeping all jobs and rendered images strictly owner-scoped.
  - Never exposes local filesystem paths, worker URLs, or worker secrets to the frontend.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from schemas.mannequin_vton import (
    GenderSource,
    MannequinExcludedItem,
    MannequinGender,
    MannequinTryOnJobResponse,
    MannequinTryOnStep,
)

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parents[1]
UPLOAD_DIRECTORY = BACKEND_DIR / "uploads"
VTON_ROOT_DIR = UPLOAD_DIRECTORY / "mannequin_vton"
VTON_IMAGES_DIR = VTON_ROOT_DIR / "images"
VTON_JOBS_DIR = VTON_ROOT_DIR / "jobs"
MANNEQUIN_ASSET_DIR = BACKEND_DIR / "assets" / "mannequins"

PIPELINE_VERSION = "fashn-vton-1.5-stage4-v1"
SUPPORTED_ROLES = ["base_top", "bottoms", "mid_layer", "outerwear", "one_piece"]
EXCLUDED_CATEGORIES_NOTE = (
    "Mannequin try-on renders core apparel (tops, trousers/skirts, dresses, sweaters, and jackets). "
    "Shoes, scarves, dupattas, hijabs, bags, and other accessories are not rendered on the mannequin "
    "and remain visible in Board view."
)

# Registry of validated fixed mannequin images.
# Male mannequin remains None (disabled) until a fixed male mannequin is added & validated.
MANNEQUIN_FILES: dict[str, Path | None] = {
    "female": MANNEQUIN_ASSET_DIR / "female_mannequin.png",
    "male": None,
}

# Process-local tracking of live worker threads & deduplication of in-flight jobs.
_STATE_LOCK = threading.RLock()
_ACTIVE_JOB_IDS: set[str] = set()
_INFLIGHT_BY_CACHE_KEY: dict[tuple[int, str], str] = {}


@dataclass(frozen=True)
class OutfitGarmentRecord:
    item_id: int
    item_name: str
    category_name: str
    model_label: str | None
    image_path: Path
    image_sha256: str


# =========================================================================
# CONFIGURATION & WORKER CONNECTIVITY
# =========================================================================

def get_worker_url() -> str:
    return os.getenv("VTON_WORKER_URL", "").strip().rstrip("/")


def get_worker_token() -> str:
    return os.getenv("VTON_WORKER_TOKEN", "").strip()


def get_step_timeout_sec() -> float:
    raw = os.getenv("VTON_WORKER_TIMEOUT_SEC", "240").strip()
    try:
        return max(10.0, float(raw))
    except ValueError:
        return 240.0


def available_mannequins() -> dict[str, bool]:
    result: dict[str, bool] = {}
    for gender, path in MANNEQUIN_FILES.items():
        result[gender] = bool(path is not None and path.is_file())
    return result


def get_mannequin_path(gender: MannequinGender) -> Path | None:
    path = MANNEQUIN_FILES.get(gender)
    if path is not None and path.is_file():
        return path
    return None


def check_worker_health(timeout_sec: float = 3.0) -> tuple[bool, bool]:
    """Return (worker_configured, worker_reachable)."""
    worker_url = get_worker_url()
    if not worker_url:
        return False, False
    headers = {"Accept": "application/json"}
    token = get_worker_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{worker_url}/health", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            if 200 <= resp.status < 300:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
                ready = bool(payload.get("status") in ("ok", "ready", "healthy"))
                return True, ready
            return True, False
    except Exception:
        return True, False


# =========================================================================
# GENDER INFERENCE (NO USER DB GENDER COLUMN; CONFLICT-SAFE)
# =========================================================================

_FEMALE_CATEGORIES = frozenset({
    "kurti", "saree", "saree blouse", "lehenga", "petticoat",
    "gown", "dresses", "hijab", "dupatta", "palazzo", "shalwar",
})
_MALE_CATEGORIES = frozenset({
    "kurta (men)", "sherwani", "waistcoat", "suit",
})
_FEMALE_MODEL_LABELS = frozenset({
    "women_kurta", "blouse", "petticoats", "dupattas", "sarees", "lehengas", "gowns",
})
_MALE_MODEL_LABELS = frozenset({
    "men_kurta", "nehru_jackets", "sherwanis",
})
_FEMALE_NAME_TOKENS = (
    "blouse", "kurti", "kameez", "dress", "gown", "skirt",
    "saree", "lehenga", "hijab", "dupatta", "heels", "leggings",
)
_MALE_NAME_TOKENS = (
    "sherwani", "waistcoat", "nehru", "men's", "mens ", "tuxedo",
)


def infer_outfit_gender(
    records: list[OutfitGarmentRecord],
    explicit_gender: MannequinGender | None = None,
) -> tuple[MannequinGender | None, GenderSource, str | None]:
    """Infer outfit gender from garment categories, ModelLabel, and names.

    Returns (resolved_gender, gender_source, message).
    If signals conflict or confidence is insufficient, returns (None, "needs_selection", reason).
    """
    if explicit_gender is not None:
        return explicit_gender, "explicit", None

    female_votes = 0
    male_votes = 0

    for rec in records:
        cat = " ".join(rec.category_name.strip().lower().split())
        lbl = (rec.model_label or "").strip()
        lbl_low = lbl.lower()
        name_low = f" {rec.item_name.lower()} "

        item_female = False
        item_male = False

        if cat in _FEMALE_CATEGORIES:
            item_female = True
        if cat in _MALE_CATEGORIES:
            item_male = True

        if lbl.startswith("WOMEN-") or lbl_low in _FEMALE_MODEL_LABELS:
            item_female = True
        if lbl.startswith("MEN-") or lbl_low in _MALE_MODEL_LABELS:
            item_male = True

        if not item_female and not item_male:
            if any(tok in name_low for tok in _FEMALE_NAME_TOKENS):
                item_female = True
            if any(tok in name_low for tok in _MALE_NAME_TOKENS):
                item_male = True

        # Exclude noisy false-positive gender signals from mislabelled accessories/sweaters
        # only when a stronger category contradicts them; otherwise count cleanly.
        if item_female and not item_male:
            female_votes += 1
        elif item_male and not item_female:
            male_votes += 1
        elif item_female and item_male:
            female_votes += 1
            male_votes += 1

    if female_votes > 0 and male_votes > 0:
        return (
            None,
            "needs_selection",
            "This outfit has mixed male and female clothing signals. Select Female or Male to continue.",
        )
    if female_votes > 0:
        return "female", "inferred", None
    if male_votes > 0:
        return "male", "inferred", None

    return (
        None,
        "needs_selection",
        "Could not determine outfit gender with enough confidence. Select Female or Male to continue.",
    )


# =========================================================================
# GARMENT CLASSIFICATION, EXCLUSION & VALIDATED STAGE 3 ORDERING
# =========================================================================

_EXCLUDED_CATEGORY_REASONS = {
    "shoes": "Footwear is not rendered by Mannequin VTON (visible in Board view).",
    "khussa": "Footwear is not rendered by Mannequin VTON (visible in Board view).",
    "bags": "Bags are not rendered by Mannequin VTON (visible in Board view).",
    "accessories": "Accessories are not rendered by Mannequin VTON (visible in Board view).",
    "dupatta": "Dupattas and scarves are not rendered by Mannequin VTON (visible in Board view).",
    "hijab": "Hijabs and headwear are not rendered by Mannequin VTON (visible in Board view).",
}

_EXCLUDED_LABEL_KEYWORDS = ("dupatta", "scarf", "muffler", "hijab", "shoe", "bag", "cap", "hat")

_EXCLUDED_NAME_REASONS: list[tuple[tuple[str, ...], str]] = [
    (
        ("scarf", "muffler", "shawl", "stole", "dupatta"),
        "Scarves and mufflers are not rendered by Mannequin VTON (visible in Board view).",
    ),
    (
        ("shoe", "sneaker", "heel", "boot", "sandal", "loafer", "khussa", "slipper", "flat"),
        "Footwear is not rendered by Mannequin VTON (visible in Board view).",
    ),
    (
        ("bag", "handbag", "purse", "clutch", "tote", "backpack"),
        "Bags are not rendered by Mannequin VTON (visible in Board view).",
    ),
    (
        ("cap", "hat", "beanie", "hijab", "glasses", "sunglass", "watch", "earring", "necklace", "bracelet", "ring", "belt", "jewelry"),
        "Accessories and headwear are not rendered by Mannequin VTON (visible in Board view).",
    ),
]

_ONE_PIECE_CATEGORIES = frozenset({"dresses", "gown", "saree", "shalwar kameez", "suit", "sherwani"})
_BOTTOM_CATEGORIES = frozenset({"bottoms", "shalwar", "palazzo", "lehenga", "petticoat"})
_OUTERWEAR_CATEGORIES = frozenset({"outerwear", "waistcoat"})
_TOP_CATEGORIES = frozenset({"tops", "saree blouse", "kurti", "kameez", "kurta (men)"})

_OUTERWEAR_KEYWORDS = ("jacket", "coat", "blazer", "cardigan", "trench", "parka", "bomber", "shrug", "waistcoat", "vest jacket")
_MIDLAYER_KEYWORDS = ("sweater", "knit", "pullover", "sweatshirt", "hoodie", "jumper", "sweater vest", "vest")
_BOTTOM_KEYWORDS = ("jean", "trouser", "pant", "skirt", "short", "legging", "shalwar", "palazzo", "chino", "jogger")
_ONE_PIECE_KEYWORDS = ("dress", "gown", "jumpsuit", "romper", "saree", "sherwani")


def _classify_single_garment(
    rec: OutfitGarmentRecord,
) -> tuple[str | None, str | None]:
    """Return (role, exclusion_reason). Exactly one of the two is non-None."""
    cat = " ".join(rec.category_name.strip().lower().split())
    name = rec.item_name.strip().lower()
    lbl = (rec.model_label or "").strip().lower()

    # 1. Explicit exclusion checks (category, model_label, item_name)
    if cat in _EXCLUDED_CATEGORY_REASONS:
        return None, _EXCLUDED_CATEGORY_REASONS[cat]
    if any(tok in lbl for tok in _EXCLUDED_LABEL_KEYWORDS):
        return None, "Scarves, dupattas, and accessories are not rendered by Mannequin VTON (visible in Board view)."
    for keywords, reason in _EXCLUDED_NAME_REASONS:
        if any(kw in name for kw in keywords):
            return None, reason

    # 2. Core VTON apparel role classification
    if cat in _ONE_PIECE_CATEGORIES or any(kw in name for kw in _ONE_PIECE_KEYWORDS) or lbl in ("women-dresses", "women-rompers_jumpsuits", "men-suiting"):
        return "one_piece", None
    if cat in _BOTTOM_CATEGORIES or any(kw in name for kw in _BOTTOM_KEYWORDS) or lbl in ("women-denim", "women-pants", "women-skirts", "women-shorts", "women-leggings", "men-denim", "men-pants", "men-shorts"):
        return "bottoms", None
    if cat in _OUTERWEAR_CATEGORIES or any(kw in name for kw in _OUTERWEAR_KEYWORDS) or lbl in ("women-jackets_coats", "women-cardigans", "men-jackets_vests", "nehru_jackets"):
        return "outerwear", None
    if any(kw in name for kw in _MIDLAYER_KEYWORDS) or lbl in ("women-sweaters", "men-sweaters"):
        return "mid_layer", None
    if cat in _TOP_CATEGORIES:
        return "base_top", None

    return None, f"Category '{rec.category_name}' is not supported by Mannequin VTON (visible in Board view)."


def plan_vton_garments(
    records: list[OutfitGarmentRecord],
) -> tuple[list[tuple[MannequinTryOnStep, OutfitGarmentRecord]], list[MannequinExcludedItem]]:
    """Select core apparel items and sort them into Stage 3's validated processing order.

    Validated order:
      - Standard outfit: base_top (tops) -> bottoms (bottoms) -> mid_layer (tops) -> outerwear (tops)
        (matches Stage 3 P3: shirt -> trousers -> jacket, and Stage 2 inner-to-outer layering).
      - One-piece outfit (when no base_top/bottoms): one_piece (one-pieces) -> outerwear (tops).
    """
    excluded: list[MannequinExcludedItem] = []
    buckets: dict[str, list[OutfitGarmentRecord]] = {
        "base_top": [],
        "bottoms": [],
        "mid_layer": [],
        "outerwear": [],
        "one_piece": [],
    }

    for rec in records:
        role, reason = _classify_single_garment(rec)
        if role is None:
            excluded.append(
                MannequinExcludedItem(
                    item_id=rec.item_id,
                    item_name=rec.item_name,
                    category_name=rec.category_name,
                    reason=reason or "Excluded from Mannequin VTON.",
                )
            )
        else:
            buckets[role].append(rec)

    # If a sweater/mid_layer is the only top (no base shirt/blouse), promote it to base_top
    if not buckets["base_top"] and buckets["mid_layer"]:
        buckets["base_top"].append(buckets["mid_layer"].pop(0))

    planned_pairs: list[tuple[str, str, OutfitGarmentRecord]] = []

    use_one_piece = bool(buckets["one_piece"]) and not (buckets["base_top"] or buckets["bottoms"])
    if use_one_piece:
        role_sequence = [
            ("one_piece", "one-pieces"),
            ("outerwear", "tops"),
        ]
    else:
        # Exclude any conflicting one_piece when explicit top/bottom garments are present
        for extra_op in buckets["one_piece"]:
            excluded.append(
                MannequinExcludedItem(
                    item_id=extra_op.item_id,
                    item_name=extra_op.item_name,
                    category_name=extra_op.category_name,
                    reason="Skipped because separate top/bottom garments are selected.",
                )
            )
        role_sequence = [
            ("base_top", "tops"),
            ("bottoms", "bottoms"),
            ("mid_layer", "tops"),
            ("outerwear", "tops"),
        ]

    for role, vton_cat in role_sequence:
        items_in_role = buckets[role]
        if not items_in_role:
            continue
        planned_pairs.append((role, vton_cat, items_in_role[0]))
        for extra in items_in_role[1:]:
            excluded.append(
                MannequinExcludedItem(
                    item_id=extra.item_id,
                    item_name=extra.item_name,
                    category_name=extra.category_name,
                    reason=f"Only one {role.replace('_', ' ')} item is rendered per mannequin try-on.",
                )
            )

    steps_with_records: list[tuple[MannequinTryOnStep, OutfitGarmentRecord]] = []
    for idx, (role, vton_cat, rec) in enumerate(planned_pairs, start=1):
        step = MannequinTryOnStep(
            step=idx,
            item_id=rec.item_id,
            role=role,  # type: ignore[arg-type]
            vton_category=vton_cat,  # type: ignore[arg-type]
            item_name=rec.item_name,
            category_name=rec.category_name,
        )
        steps_with_records.append((step, rec))

    return steps_with_records, excluded


# =========================================================================
# DETERMINISTIC CACHE KEY & PERSISTENT RESTART-RECOVERABLE JOB STORE
# =========================================================================

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_cache_key(
    mannequin_gender: MannequinGender,
    mannequin_sha256: str,
    num_timesteps: int,
    steps_with_records: list[tuple[MannequinTryOnStep, OutfitGarmentRecord]],
) -> str:
    parts = [
        PIPELINE_VERSION,
        mannequin_gender,
        mannequin_sha256[:16],
        f"steps={num_timesteps}",
    ]
    for step, rec in steps_with_records:
        parts.append(f"{step.step}:{step.role}:{step.vton_category}:{rec.item_id}:{rec.image_sha256[:16]}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def cache_image_filename(user_id: int, cache_key: str) -> str:
    return f"{user_id}-{cache_key}.jpg"


def _job_file(job_id: str) -> Path:
    return VTON_JOBS_DIR / f"{job_id}.json"


def _save_job_record(record: dict[str, Any]) -> None:
    VTON_JOBS_DIR.mkdir(parents=True, exist_ok=True)
    path = _job_file(record["job_id"])
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    tmp.replace(path)


def _record_to_response(
    record: dict[str, Any],
    image_url_builder: Callable[[str], str],
) -> MannequinTryOnJobResponse:
    img_filename = record.get("image_filename")
    image_url = image_url_builder(img_filename) if img_filename else None
    return MannequinTryOnJobResponse(
        job_id=record.get("job_id"),
        status=record["status"],
        cached=bool(record.get("cached", False)),
        mannequin_gender=record.get("mannequin_gender"),
        gender_source=record.get("gender_source", "needs_selection"),
        gender_message=record.get("gender_message"),
        pipeline_steps=[MannequinTryOnStep(**s) for s in record.get("pipeline_steps", [])],
        included_item_ids=list(record.get("included_item_ids", [])),
        excluded_items=[MannequinExcludedItem(**e) for e in record.get("excluded_items", [])],
        progress_step=int(record.get("progress_step", 0)),
        progress_total=int(record.get("progress_total", 0)),
        progress_message=record.get("progress_message"),
        image_url=image_url,
        inference_duration_sec=record.get("inference_duration_sec"),
        error=record.get("error"),
        created_at=record.get("created_at"),
        updated_at=record.get("updated_at"),
    )


def load_user_job(
    job_id: str,
    user_id: int,
    image_url_builder: Callable[[str], str],
) -> MannequinTryOnJobResponse | None:
    """Load an owner-scoped job from disk, recovering gracefully if the backend restarted."""
    if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
        return None
    path = _job_file(job_id)
    if not path.is_file():
        return None

    with _STATE_LOCK:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if int(record.get("user_id", -1)) != int(user_id):
            return None

        # Restart recovery: if disk says queued/running, check whether the final cached image
        # already finished saving or whether the worker thread died during a backend restart.
        if record.get("status") in ("queued", "running") and job_id not in _ACTIVE_JOB_IDS:
            fname = record.get("expected_image_filename")
            if fname and (VTON_IMAGES_DIR / fname).is_file():
                record["status"] = "completed"
                record["image_filename"] = fname
                record["progress_step"] = record.get("progress_total", 0)
                record["progress_message"] = "Mannequin try-on complete."
                record["error"] = None
            else:
                record["status"] = "failed"
                record["progress_message"] = "Interrupted by server restart."
                record["error"] = "The server restarted before mannequin try-on finished. Please try again."
            record["updated_at"] = _now_iso()
            _save_job_record(record)

        return _record_to_response(record, image_url_builder)


# =========================================================================
# REMOTE GPU WORKER CLIENT (INDEPENDENT OF KAGGLE; NEVER EXPOSES SECRETS)
# =========================================================================

class WorkerUnavailableError(RuntimeError):
    """Raised when the independent GPU worker is unconfigured or unreachable."""


class WorkerInferenceError(RuntimeError):
    """Raised when the GPU worker returns an inference error."""


def call_vton_worker_step(
    person_image_bytes: bytes,
    garment_image_bytes: bytes,
    category: str,
    num_timesteps: int = 30,
    seed: int = 42,
) -> bytes:
    """Send a single try-on step to the independent GPU `vton_worker/` service."""
    worker_url = get_worker_url()
    if not worker_url:
        raise WorkerUnavailableError(
            "Mannequin try-on GPU service is not configured. Please use Board view for now."
        )

    payload = json.dumps({
        "person_image_b64": base64.b64encode(person_image_bytes).decode("ascii"),
        "garment_image_b64": base64.b64encode(garment_image_bytes).decode("ascii"),
        "category": category,
        "garment_photo_type": "flat-lay",
        "num_timesteps": num_timesteps,
        "guidance_scale": 1.5,
        "seed": seed,
    }).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    token = get_worker_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(
        f"{worker_url}/v1/tryon-step",
        data=payload,
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=get_step_timeout_sec()) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        logger.warning("VTON worker HTTP error %s during category=%s", exc.code, category)
        if exc.code in (502, 503, 504):
            raise WorkerUnavailableError(
                "Mannequin try-on GPU service is temporarily unavailable. Please try again shortly."
            ) from exc
        if exc.code in (401, 403):
            raise WorkerUnavailableError(
                "Mannequin try-on GPU service authentication is misconfigured."
            ) from exc
        raise WorkerInferenceError(
            "Mannequin try-on failed while fitting a garment. Please try again."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("VTON worker connection failed: %s", type(exc).__name__)
        raise WorkerUnavailableError(
            "Could not reach the mannequin try-on GPU service. Use Board view while it is offline."
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error talking to VTON worker")
        raise WorkerInferenceError(
            "Mannequin try-on received an invalid response from the GPU worker."
        ) from exc

    img_b64 = body.get("image_b64")
    if not isinstance(img_b64, str) or not img_b64:
        raise WorkerInferenceError("Mannequin try-on worker did not return an image.")
    try:
        return base64.b64decode(img_b64)
    except Exception as exc:
        raise WorkerInferenceError("Mannequin try-on worker returned corrupted image data.") from exc


def _normalize_to_jpeg(image_bytes: bytes) -> bytes:
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        return buf.getvalue()


# =========================================================================
# ASYNC JOB SUBMISSION & BACKGROUND ORCHESTRATION
# =========================================================================

def submit_mannequin_tryon_job(
    *,
    user_id: int,
    mannequin_gender: MannequinGender,
    gender_source: GenderSource,
    steps_with_records: list[tuple[MannequinTryOnStep, OutfitGarmentRecord]],
    excluded_items: list[MannequinExcludedItem],
    num_timesteps: int,
    image_url_builder: Callable[[str], str],
    step_runner: Callable[..., bytes] | None = None,
) -> MannequinTryOnJobResponse:
    """Create or deduplicate an async mannequin VTON job and launch background execution."""
    effective_step_runner = call_vton_worker_step if step_runner is None else step_runner
    mannequin_path = get_mannequin_path(mannequin_gender)
    if mannequin_path is None:
        return MannequinTryOnJobResponse(
            status="male_mannequin_unavailable" if mannequin_gender == "male" else "unavailable",
            mannequin_gender=mannequin_gender,
            gender_source=gender_source,
            pipeline_steps=[s for s, _ in steps_with_records],
            included_item_ids=[s.item_id for s, _ in steps_with_records],
            excluded_items=excluded_items,
            progress_total=len(steps_with_records),
            error=(
                "Male mannequin try-on is not enabled yet. A validated fixed male mannequin asset is required."
                if mannequin_gender == "male"
                else "Mannequin base asset is not available on the server."
            ),
        )

    mannequin_bytes = mannequin_path.read_bytes()
    mannequin_sha = hashlib.sha256(mannequin_bytes).hexdigest()
    cache_key = compute_cache_key(mannequin_gender, mannequin_sha, num_timesteps, steps_with_records)
    filename = cache_image_filename(user_id, cache_key)
    cached_file = VTON_IMAGES_DIR / filename

    now = _now_iso()
    steps_dump = [s.model_dump() for s, _ in steps_with_records]
    excluded_dump = [e.model_dump() for e in excluded_items]
    included_ids = [s.item_id for s, _ in steps_with_records]

    with _STATE_LOCK:
        # 1. Disk cache hit -> return immediately without touching GPU worker
        if cached_file.is_file():
            return MannequinTryOnJobResponse(
                job_id=f"cached_{cache_key[:12]}",
                status="completed",
                cached=True,
                mannequin_gender=mannequin_gender,
                gender_source=gender_source,
                pipeline_steps=[s for s, _ in steps_with_records],
                included_item_ids=included_ids,
                excluded_items=excluded_items,
                progress_step=len(steps_with_records),
                progress_total=len(steps_with_records),
                progress_message="Loaded from cache.",
                image_url=image_url_builder(filename),
                inference_duration_sec=0.0,
                created_at=now,
                updated_at=now,
            )

        # 2. Deduplicate active in-flight request for the exact same (user_id, cache_key)
        existing_job_id = _INFLIGHT_BY_CACHE_KEY.get((user_id, cache_key))
        if existing_job_id and existing_job_id in _ACTIVE_JOB_IDS:
            existing = load_user_job(existing_job_id, user_id, image_url_builder)
            if existing is not None and existing.status in ("queued", "running"):
                return existing

        # 3. Fail fast if worker URL is unconfigured (when using the real HTTP worker)
        if effective_step_runner is call_vton_worker_step and not get_worker_url():
            return MannequinTryOnJobResponse(
                status="unavailable",
                cached=False,
                mannequin_gender=mannequin_gender,
                gender_source=gender_source,
                pipeline_steps=[s for s, _ in steps_with_records],
                included_item_ids=included_ids,
                excluded_items=excluded_items,
                progress_step=0,
                progress_total=len(steps_with_records),
                progress_message="GPU try-on worker is offline.",
                error="Mannequin try-on GPU service is not configured yet. Use Board view to preview your outfit.",
                created_at=now,
                updated_at=now,
            )

        # 4. Create persistent job record & launch background thread
        job_id = f"vton_{uuid.uuid4().hex[:12]}"
        record: dict[str, Any] = {
            "job_id": job_id,
            "user_id": user_id,
            "cache_key": cache_key,
            "expected_image_filename": filename,
            "image_filename": None,
            "status": "queued",
            "cached": False,
            "mannequin_gender": mannequin_gender,
            "gender_source": gender_source,
            "gender_message": None,
            "pipeline_steps": steps_dump,
            "included_item_ids": included_ids,
            "excluded_items": excluded_dump,
            "progress_step": 0,
            "progress_total": len(steps_with_records),
            "progress_message": "Queued for mannequin rendering…",
            "inference_duration_sec": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        _save_job_record(record)
        _ACTIVE_JOB_IDS.add(job_id)
        _INFLIGHT_BY_CACHE_KEY[(user_id, cache_key)] = job_id

    # Read garment bytes up front so the background thread never touches SQLAlchemy sessions
    step_payloads: list[tuple[MannequinTryOnStep, bytes]] = [
        (step, rec.image_path.read_bytes()) for step, rec in steps_with_records
    ]

    def _run_job() -> None:
        t0 = time.perf_counter()
        current_person = mannequin_bytes
        try:
            for step, garment_bytes in step_payloads:
                with _STATE_LOCK:
                    record["status"] = "running"
                    record["progress_step"] = step.step
                    record["progress_message"] = f"Step {step.step} of {len(step_payloads)}: Fitting {step.item_name}…"
                    record["updated_at"] = _now_iso()
                    _save_job_record(record)

                current_person = effective_step_runner(
                    person_image_bytes=current_person,
                    garment_image_bytes=garment_bytes,
                    category=step.vton_category,
                    num_timesteps=num_timesteps,
                    seed=42,
                )

            final_jpeg = _normalize_to_jpeg(current_person)
            VTON_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
            tmp_img = cached_file.with_suffix(".tmp")
            tmp_img.write_bytes(final_jpeg)
            tmp_img.replace(cached_file)

            elapsed = round(time.perf_counter() - t0, 2)
            with _STATE_LOCK:
                record["status"] = "completed"
                record["image_filename"] = filename
                record["progress_step"] = len(step_payloads)
                record["progress_message"] = "Mannequin try-on complete."
                record["inference_duration_sec"] = elapsed
                record["error"] = None
                record["updated_at"] = _now_iso()
                _save_job_record(record)
        except WorkerUnavailableError as exc:
            with _STATE_LOCK:
                record["status"] = "unavailable"
                record["progress_message"] = "GPU try-on worker is unavailable."
                record["error"] = str(exc)
                record["inference_duration_sec"] = round(time.perf_counter() - t0, 2)
                record["updated_at"] = _now_iso()
                _save_job_record(record)
        except WorkerInferenceError as exc:
            with _STATE_LOCK:
                record["status"] = "failed"
                record["progress_message"] = "Mannequin try-on failed."
                record["error"] = str(exc)
                record["inference_duration_sec"] = round(time.perf_counter() - t0, 2)
                record["updated_at"] = _now_iso()
                _save_job_record(record)
        except Exception:
            logger.exception("Unhandled error in mannequin try-on job %s", job_id)
            with _STATE_LOCK:
                record["status"] = "failed"
                record["progress_message"] = "Mannequin try-on failed."
                record["error"] = "Mannequin try-on failed unexpectedly. Please try again."
                record["inference_duration_sec"] = round(time.perf_counter() - t0, 2)
                record["updated_at"] = _now_iso()
                _save_job_record(record)
        finally:
            with _STATE_LOCK:
                _ACTIVE_JOB_IDS.discard(job_id)
                if _INFLIGHT_BY_CACHE_KEY.get((user_id, cache_key)) == job_id:
                    _INFLIGHT_BY_CACHE_KEY.pop((user_id, cache_key), None)

    thread = threading.Thread(target=_run_job, name=f"mannequin-vton-{job_id}", daemon=True)
    thread.start()

    return _record_to_response(record, image_url_builder)
