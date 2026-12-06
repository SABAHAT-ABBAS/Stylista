"""Outfit suggestions, feedback, inspiration matching and category detection.

Every query is scoped to the logged-in user: only that user's clothing items
and feedback are ever read or written.
"""
import hashlib
import io
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from models.clothing import ClothingCategory, ClothingItem
from models.feedback import OccasionFeedback, OutfitFeedback
from models.user import User
from schemas.recommendation import (
    CategoryDetectionResponse,
    FeedbackRequest,
    FeedbackResponse,
    InspirationResponse,
    RecommendationRequest,
    RecommendationResponse,
)
from security import get_current_user, get_db

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Recommendations"])

ML_DIR = Path(__file__).resolve().parents[1] / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
UPLOAD_DIRECTORY = Path(__file__).resolve().parents[1] / "uploads"
CUTOUT_DIRECTORY = UPLOAD_DIRECTORY / "cutouts"
FEATURE_CACHE_DIRECTORY = UPLOAD_DIRECTORY / "features"
MAX_QUERY_IMAGE_BYTES = 5 * 1024 * 1024


def _ml_unavailable(exc: Exception) -> HTTPException:
    logger.exception("ML service unavailable")
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=f"The AI service is unavailable: {exc}",
    )


def _item_key(item_ids: list[int]) -> str:
    return ",".join(str(i) for i in sorted(set(item_ids)))


def _user_items(db: Session, user_id: int) -> list[tuple[ClothingItem, str]]:
    return (
        db.query(ClothingItem, ClothingCategory.CategoryName)
        .join(ClothingCategory, ClothingCategory.CategoryId == ClothingItem.CategoryId)
        .filter(ClothingItem.UserId == user_id)
        .order_by(ClothingItem.ItemId)
        .all()
    )


def _image_path(item: ClothingItem) -> Path | None:
    if not item.ImagePath:
        return None
    path = UPLOAD_DIRECTORY / item.ImagePath.rsplit("/", maxsplit=1)[-1]
    return path if path.is_file() else None


FORMALITY_NAMES = ["casual", "semi-formal", "festive", "bridal"]


def _style_formality(style: str | None) -> int | None:
    value = (style or "").strip().lower()
    return FORMALITY_NAMES.index(value) if value in FORMALITY_NAMES else None


def _wardrobe_items(rows: list[tuple[ClothingItem, str]]):
    """Build WardrobeItems with CLIP embeddings, dominant colours, pattern
    ("busy") and formality, cached on disk per item and image content so each
    photo is analysed only once."""
    from inference.clip_inference import extract_clip_embeddings, extract_text_embeddings
    from inference.color_inference import extract_dominant_color_records
    from inference.garment_classifier import busy_score, formality_level
    from inference.recommendation import WardrobeItem

    FEATURE_CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    ready: list[WardrobeItem] = []
    pending: list[tuple[ClothingItem, str, Path, Path, Path | None]] = []
    skipped: list[int] = []

    def _build(item, category_name, embedding, color_hex, color_name, busy, auto_formality):
        label = f"{item.ItemName} ({category_name})" if item.ItemName else category_name
        user_formality = _style_formality(item.Style)
        return WardrobeItem(
            item_id=item.ItemId,
            category_name=category_name,
            label=label,
            embedding=np.asarray(embedding, dtype=np.float32),
            color_hex=str(color_hex),
            color_name=str(color_name) or None,
            model_label=getattr(item, "ModelLabel", None),
            busy=float(busy),
            formality=user_formality if user_formality is not None else int(auto_formality),
            db_color=getattr(item, "Color", None),
            style_name=getattr(item, "Style", None),
        )

    for item, category_name in rows:
        image = _image_path(item)
        if image is None:
            skipped.append(item.ItemId)
            continue
        source = image.read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        cache = FEATURE_CACHE_DIRECTORY / f"{item.ItemId}-{digest[:16]}-v2.npz"
        cutout = CUTOUT_DIRECTORY / f"{item.ItemId}-{digest}.png"
        if cache.is_file():
            data = np.load(cache, allow_pickle=False)
            ready.append(_build(
                item, category_name, data["embedding"], data["color_hex"],
                data["color_name"], data["busy"], data["formality"],
            ))
        else:
            pending.append((item, category_name, image, cache, cutout if cutout.is_file() else None))

    if pending:
        images = [image for _, _, image, _, _ in pending]
        cutouts = [cutout for *_, cutout in pending]
        embeddings = extract_clip_embeddings(images)
        colors = extract_dominant_color_records(images, cutout_paths=cutouts)
        for (item, category_name, image, cache, cutout), embedding, color in zip(
            pending, embeddings, colors
        ):
            busy = busy_score(image, cutout)
            label = getattr(item, "ModelLabel", None) or ""
            try:
                auto_formality = formality_level(label, embedding, extract_text_embeddings)
            except Exception:  # text prompts are optional
                auto_formality = formality_level(label, None)
            np.savez(
                cache,
                embedding=embedding,
                color_hex=np.array(color["color_1_hex"]),
                color_name=np.array(color.get("color_1_name") or ""),
                busy=np.array(busy),
                formality=np.array(auto_formality),
            )
            ready.append(_build(
                item, category_name, embedding, color["color_1_hex"],
                color.get("color_1_name") or "", busy, auto_formality,
            ))
    ready.sort(key=lambda wardrobe_item: wardrobe_item.item_id)
    return ready, skipped


def _feedback_profile(db: Session, user_id: int):
    from inference.recommendation import FeedbackProfile, OccasionVote

    profile = FeedbackProfile()
    for row in db.query(OutfitFeedback).filter(OutfitFeedback.UserId == user_id).all():
        key = frozenset(int(part) for part in row.ItemKey.split(",") if part)
        (profile.liked if row.Liked else profile.disliked).add(key)
    for row in db.query(OccasionFeedback).filter(OccasionFeedback.UserId == user_id).all():
        profile.occasion_votes.append(OccasionVote(
            occasion=row.Occasion,
            item_key=frozenset(int(part) for part in row.ItemKey.split(",") if part),
            suitable=bool(row.Suitable),
            template=row.Template,
            style=row.Style,
            category_key=row.CategoryKey,
        ))
    return profile


async def _read_query_image(upload: UploadFile) -> Path:
    content = await upload.read(MAX_QUERY_IMAGE_BYTES + 1)
    if not content:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The uploaded image is empty.")
    if len(content) > MAX_QUERY_IMAGE_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Images must be 5 MB or smaller."
        )
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(content)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "Upload a JPEG, PNG or WebP image."
        ) from exc
    handle = tempfile.NamedTemporaryFile(suffix=".img", delete=False)
    handle.write(content)
    handle.close()
    return Path(handle.name)


@router.post("/recommendations", response_model=RecommendationResponse)
def get_recommendations(
    payload: RecommendationRequest,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> RecommendationResponse:
    rows = _user_items(db, current_user.UserId)
    if not rows:
        return RecommendationResponse(
            recommendations=[],
            message="Your wardrobe is empty. Add some clothes first.",
            candidates_checked=0,
            skipped_item_ids=[],
            occasion=payload.occasion,
        )
    try:
        from inference.clip_inference import ClipInferenceError, extract_text_embeddings
        from inference.color_inference import ColorInferenceError
        from inference.predictor import PredictionError, predict
        from inference.recommendation import recommend_outfits

        items, skipped = _wardrobe_items(rows)
        result = recommend_outfits(
            items,
            predict,
            occasion=payload.occasion,
            feedback=_feedback_profile(db, current_user.UserId),
            text_embedder=extract_text_embeddings,
            max_results=payload.max_results,
            piece_counts=payload.piece_counts,
        )
    except (ClipInferenceError, ColorInferenceError, PredictionError) as exc:
        raise _ml_unavailable(exc) from exc
    return RecommendationResponse(
        **result, skipped_item_ids=skipped, occasion=payload.occasion
    )


@router.post("/recommendations/feedback", response_model=FeedbackResponse)
def save_feedback(
    payload: FeedbackRequest,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> FeedbackResponse:
    owned_rows = (
        db.query(ClothingItem.ItemId, ClothingCategory.CategoryName)
        .join(ClothingCategory, ClothingCategory.CategoryId == ClothingItem.CategoryId)
        .filter(
            ClothingItem.UserId == current_user.UserId,
            ClothingItem.ItemId.in_(payload.item_ids),
        )
        .all()
    )
    if {item_id for item_id, _ in owned_rows} != set(payload.item_ids):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "One or more selected clothing items are unavailable.",
        )
    key = _item_key(payload.item_ids)
    action = payload.action
    try:
        if action in ("not_for_occasion", "good_for_occasion"):
            from inference.category_inference import CategoryInferenceError, resolve_category
            from inference.recommendation import category_key

            resolved = []
            for _, name in owned_rows:
                try:
                    resolved.append(resolve_category(name))
                except CategoryInferenceError:
                    resolved.append(name.lower())
            occasion = " ".join(payload.occasion.split())[:50]
            row = (
                db.query(OccasionFeedback)
                .filter(
                    OccasionFeedback.UserId == current_user.UserId,
                    OccasionFeedback.Occasion == occasion,
                    OccasionFeedback.ItemKey == key,
                )
                .first()
            )
            if row is None:
                row = OccasionFeedback(
                    UserId=current_user.UserId, Occasion=occasion, ItemKey=key,
                    Suitable=False,
                )
                db.add(row)
            row.Suitable = action == "good_for_occasion"
            row.Template = payload.template
            row.Style = payload.style
            row.CategoryKey = category_key(resolved)[:300]
        else:
            row = (
                db.query(OutfitFeedback)
                .filter(OutfitFeedback.UserId == current_user.UserId, OutfitFeedback.ItemKey == key)
                .first()
            )
            liked = {"like": True, "dislike": False}.get(action)
            if liked is None:
                if row is not None:
                    db.delete(row)
            elif row is None:
                db.add(OutfitFeedback(
                    UserId=current_user.UserId, ItemKey=key, Liked=liked,
                    Occasion=(payload.occasion or None) and payload.occasion[:50],
                ))
            else:
                row.Liked = liked
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not save outfit feedback")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Feedback could not be saved."
        ) from exc
    return FeedbackResponse(
        item_ids=sorted(set(payload.item_ids)),
        liked={"like": True, "dislike": False}.get(action),
        action=action,
    )


@router.delete("/recommendations/feedback", status_code=status.HTTP_204_NO_CONTENT)
def reset_feedback(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> None:
    db.query(OutfitFeedback).filter(OutfitFeedback.UserId == current_user.UserId).delete()
    db.query(OccasionFeedback).filter(OccasionFeedback.UserId == current_user.UserId).delete()
    db.commit()


@router.post("/recommendations/inspiration", response_model=InspirationResponse)
async def match_inspiration_photo(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    image: Annotated[UploadFile, File()],
) -> InspirationResponse:
    query_path = await _read_query_image(image)
    try:
        rows = _user_items(db, current_user.UserId)
        if not rows:
            return InspirationResponse(
                groups=[], suggested_outfit_item_ids=[],
                message="Your wardrobe is empty. Add some clothes first.",
            )
        from inference.clip_inference import ClipInferenceError, extract_clip_embeddings
        from inference.color_inference import ColorInferenceError
        from inference.recommendation import match_inspiration

        try:
            items, _ = _wardrobe_items(rows)
            from ml_gate import run_heavy

            query = (await run_heavy(extract_clip_embeddings, [query_path]))[0]
        except (ClipInferenceError, ColorInferenceError) as exc:
            raise _ml_unavailable(exc) from exc
        result = match_inspiration(query, items)
        has_close = any(group["has_close_match"] for group in result["groups"])
        message = "" if has_close else (
            "No close match in your wardrobe; showing the most similar alternatives."
        )
        return InspirationResponse(**result, message=message)
    finally:
        query_path.unlink(missing_ok=True)


@router.post("/clothing/detect", response_model=CategoryDetectionResponse)
async def detect_clothing(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    image: Annotated[UploadFile, File()],
) -> CategoryDetectionResponse:
    """Analyse a photo without saving it (used by the manual add form)."""
    query_path = await _read_query_image(image)
    try:
        from inference.garment_analysis import analyse_photo

        try:
            names = [c.CategoryName for c in db.query(ClothingCategory).all()]
            from ml_gate import run_heavy

            analysis = await run_heavy(analyse_photo, query_path, available_categories=names)
        except Exception as exc:
            raise _ml_unavailable(exc) from exc
        ids = {
            c.CategoryName: c.CategoryId for c in db.query(ClothingCategory).all()
        }
        suggestions = [
            {"category_id": ids[name], "category_name": name, "confidence": float(conf)}
            for name, conf in analysis["alternatives"]
            if name in ids
        ]
        return CategoryDetectionResponse(
            suggestions=suggestions,
            color_hex=analysis["color_hex"],
            color_name=analysis["color_name"],
            item_name=analysis["item_name"],
            formality=analysis["formality"],
            needs_review=analysis["needs_review"],
            note=(
                "Detected by the Stylista garment model. Please confirm; brand, "
                "fabric and texture are not detected."
            ),
        )
    finally:
        query_path.unlink(missing_ok=True)
