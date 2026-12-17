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
from models.feedback import ItemPreferenceFeedback, OccasionFeedback, OutfitFeedback
from models.user import User
from schemas.recommendation import (
    CategoryDetectionResponse,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackStateEntry,
    FeedbackStateResponse,
    InspirationResponse,
    RecommendationRequest,
    RecommendationResponse,
    TasteSummaryResponse,
)
from security import get_current_user, get_db
from ml_gate import file_digest, gated
from services.season import item_is_eligible, parse_season, shortage_message

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Recommendations"])

ML_DIR = Path(__file__).resolve().parents[1] / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
UPLOAD_DIRECTORY = Path(__file__).resolve().parents[1] / "uploads"
CUTOUT_DIRECTORY = UPLOAD_DIRECTORY / "cutouts"
FEATURE_CACHE_DIRECTORY = UPLOAD_DIRECTORY / "features"
MAX_QUERY_IMAGE_BYTES = 5 * 1024 * 1024
INSPIRATION_FORMALITY_PROMPTS = (
    "a casual everyday outfit",
    "a smart casual or semi-formal outfit",
    "an elegant formal outfit",
    "a heavily embellished festive or bridal outfit",
)
INSPIRATION_STYLE_PROMPTS = (
    ("western", "a contemporary Western outfit"),
    ("desi", "a traditional South Asian Desi outfit"),
    ("fusion", "a fusion outfit mixing Western and South Asian styles"),
)


def _ml_unavailable(exc: Exception) -> HTTPException:
    logger.exception("ML service unavailable")
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=f"The AI service is unavailable: {exc}",
    )


def _item_key(item_ids: list[int]) -> str:
    return ",".join(str(i) for i in sorted(set(item_ids)))


def _parse_item_key(value: str) -> frozenset[int]:
    try:
        item_ids = [int(part) for part in value.split(",") if part]
    except ValueError:
        return frozenset()
    if any(item_id <= 0 for item_id in item_ids):
        return frozenset()
    return frozenset(item_ids)


def _user_items(db: Session, user_id: int) -> list[tuple[ClothingItem, str]]:
    return (
        db.query(ClothingItem, ClothingCategory.CategoryName)
        .join(ClothingCategory, ClothingCategory.CategoryId == ClothingItem.CategoryId)
        .filter(ClothingItem.UserId == user_id)
        .order_by(ClothingItem.ItemId)
        .all()
    )


def _available_user_items(
    rows: list[tuple[ClothingItem, str]],
) -> list[tuple[ClothingItem, str]]:
    return [
        row for row in rows
        if not getattr(row[0], "IsInLaundry", False)
    ]


def _image_path(item: ClothingItem) -> Path | None:
    if not item.ImagePath:
        return None
    path = UPLOAD_DIRECTORY / item.ImagePath.rsplit("/", maxsplit=1)[-1]
    return path if path.is_file() else None


FORMALITY_NAMES = ["casual", "semi-formal", "festive", "bridal"]


def _style_formality(style: str | None) -> int | None:
    value = (style or "").strip().lower()
    return FORMALITY_NAMES.index(value) if value in FORMALITY_NAMES else None


def _refresh_formality(item: ClothingItem, cache: Path, data) -> int:
    """Re-rate an item's formality with the current prompts, using its cached
    CLIP embedding (no image work), and update the cache file."""
    from inference.clip_inference import extract_text_embeddings
    from inference.garment_classifier import FORMALITY_VERSION, formality_level

    label = getattr(item, "ModelLabel", None) or ""
    try:
        level = formality_level(label, data["embedding"], extract_text_embeddings)
    except Exception:
        return int(data["formality"])
    try:
        values = dict(data)
        values["formality"] = np.array(level)
        values["formality_version"] = np.array(FORMALITY_VERSION)
        temporary = cache.with_suffix(".tmp.npz")
        np.savez(temporary, **values)
        temporary.replace(cache)
    except OSError:
        pass
    return level


def _wardrobe_items(rows: list[tuple[ClothingItem, str]]):
    """Build WardrobeItems with CLIP embeddings, dominant colours, pattern
    ("busy") and formality, cached on disk per item and image content so each
    photo is analysed only once."""
    from inference.clip_inference import extract_clip_embeddings, extract_text_embeddings
    from inference.color_inference import extract_dominant_color_records
    from inference.garment_classifier import FORMALITY_VERSION, busy_score, formality_level
    from inference.recommendation import WardrobeItem

    FEATURE_CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    ready: list[WardrobeItem] = []
    pending: list[tuple[ClothingItem, str, Path, Path, Path | None]] = []
    palette_pending: list[tuple[ClothingItem, Path, Path | None, Path]] = []
    skipped: list[int] = []

    def _palette_values(color_hex, color_name, color_record=None):
        record = color_record or {}

        def values(name):
            value = record.get(name, ())
            if isinstance(value, np.ndarray):
                value = value.tolist()
            return list(value) if isinstance(value, (list, tuple)) else [value]

        hexes = tuple(
            str(value) for value in values("color_palette_hexes") if value
        ) or (str(color_hex),)
        names = tuple(
            str(value) for value in values("color_palette_names") if value
        ) or ((str(color_name),) if color_name else ())
        rgb_values = values("color_palette_rgb")
        if len(rgb_values) != len(hexes):
            rgb_values = []
            for value in hexes:
                try:
                    rgb_values.append(tuple(
                        int(value.lstrip("#")[index:index + 2], 16)
                        for index in (0, 2, 4)
                    ))
                except ValueError:
                    rgb_values.append((128, 128, 128))
        rgb = tuple(tuple(int(channel) for channel in value) for value in rgb_values)
        weights = np.asarray(values("color_palette_weights"), dtype=np.float64)
        if weights.size != len(hexes) or float(weights.sum()) <= 0:
            weights = np.full(len(hexes), 1.0 / len(hexes))
        else:
            weights /= weights.sum()
        return hexes, names, rgb, tuple(float(value) for value in weights)

    def _build(
        item, category_name, embedding, color_hex, color_name, busy, auto_formality,
        palette,
    ):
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
            color_palette_hexes=palette[0],
            color_palette_names=palette[1],
            color_palette_rgb=palette[2],
            color_palette_weights=palette[3],
        )

    for item, category_name in rows:
        image = _image_path(item)
        if image is None:
            skipped.append(item.ItemId)
            continue
        digest = file_digest(image)
        cache = FEATURE_CACHE_DIRECTORY / f"{item.ItemId}-{digest[:16]}-v2.npz"
        cutout = CUTOUT_DIRECTORY / f"{item.ItemId}-{digest}.png"
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as npz:  # closed before any rewrite (Windows)
                data = {name: npz[name] for name in npz.files}
            formality = data["formality"]
            version = int(data["formality_version"]) if "formality_version" in data else 0
            if version < FORMALITY_VERSION:
                formality = _refresh_formality(item, cache, data)
            palette = _palette_values(data["color_hex"], data["color_name"], data)
            ready.append(_build(
                item, category_name, data["embedding"], data["color_hex"],
                data["color_name"], data["busy"], formality, palette,
            ))
            if "color_palette_hexes" not in data:
                palette_pending.append((
                    item, image, cutout if cutout.is_file() else None, cache,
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
            palette = _palette_values(
                color["color_1_hex"],
                color.get("color_1_name") or "",
                color,
            )
            np.savez(
                cache,
                embedding=embedding,
                color_hex=np.array(color["color_1_hex"]),
                color_name=np.array(color.get("color_1_name") or ""),
                color_palette_hexes=np.asarray(palette[0], dtype=str),
                color_palette_names=np.asarray(palette[1], dtype=str),
                color_palette_rgb=np.asarray(palette[2], dtype=np.int16),
                color_palette_weights=np.asarray(palette[3], dtype=np.float32),
                busy=np.array(busy),
                formality=np.array(auto_formality),
                formality_version=np.array(FORMALITY_VERSION),
            )
            ready.append(_build(
                item, category_name, embedding, color["color_1_hex"],
                color.get("color_1_name") or "", busy, auto_formality, palette,
            ))
    if palette_pending:
        images = [image for _, image, _, _ in palette_pending]
        cutouts = [cutout for _, _, cutout, _ in palette_pending]
        colors = extract_dominant_color_records(images, cutout_paths=cutouts)
        from dataclasses import replace

        for (item, _, _, cache), color in zip(palette_pending, colors):
            palette = _palette_values(
                color["color_1_hex"],
                color.get("color_1_name") or "",
                color,
            )
            ready = [
                replace(
                    wardrobe_item,
                    color_palette_hexes=palette[0],
                    color_palette_names=palette[1],
                    color_palette_rgb=palette[2],
                    color_palette_weights=palette[3],
                )
                if wardrobe_item.item_id == item.ItemId else wardrobe_item
                for wardrobe_item in ready
            ]
            with np.load(cache, allow_pickle=False) as npz:
                data = {name: npz[name] for name in npz.files}
            data.update({
                "color_palette_hexes": np.asarray(palette[0], dtype=str),
                "color_palette_names": np.asarray(palette[1], dtype=str),
                "color_palette_rgb": np.asarray(palette[2], dtype=np.int16),
                "color_palette_weights": np.asarray(palette[3], dtype=np.float32),
            })
            temporary = cache.with_suffix(".tmp.npz")
            np.savez(temporary, **data)
            temporary.replace(cache)
    ready.sort(key=lambda wardrobe_item: wardrobe_item.item_id)
    return ready, skipped


def _inspiration_wardrobe_embeddings(
    rows: list[tuple[ClothingItem, str]],
    wardrobe_items,
):
    """Embed tight, garment-aligned wardrobe crops against inspiration regions."""
    from dataclasses import replace

    from PIL import Image, ImageOps

    from inference.clip_inference import ClipInferenceError, extract_clip_embeddings_from_images
    from inference.outfit_composer import slot_for
    from preprocessing.extract_colors import extract_dominant_colors_from_rgba

    rows_by_id = {item.ItemId: item for item, _ in rows}
    image_ids = []
    images = []
    palettes_by_id = {}
    try:
        for wardrobe_item in wardrobe_items:
            row = rows_by_id[wardrobe_item.item_id]
            image_path = _image_path(row)
            if image_path is None:
                raise ClipInferenceError(
                    f"Image for wardrobe item {wardrobe_item.item_id} is unavailable."
                )
            digest = file_digest(image_path)
            slot = slot_for(wardrobe_item.category_name, row.ItemName or "")
            generated_cutout = (
                CUTOUT_DIRECTORY
                / f"{row.ItemId}-{digest[:16]}-{slot}-inspiration.png"
            )
            cutout_paths = (
                generated_cutout,
                CUTOUT_DIRECTORY
                / f"{row.ItemId}-{digest[:16]}-{slot}-garment3.png",
                CUTOUT_DIRECTORY
                / f"{row.ItemId}-{digest[:16]}-{slot}-garment2.png",
                CUTOUT_DIRECTORY / f"{row.ItemId}-{digest}-crop2.png",
                CUTOUT_DIRECTORY / f"{row.ItemId}-{digest}.png",
            )
            image = None
            for cutout_path in cutout_paths:
                if not cutout_path.is_file():
                    continue
                try:
                    with Image.open(cutout_path) as source:
                        image = ImageOps.exif_transpose(source).copy()
                    break
                except (OSError, ValueError) as exc:
                    logger.warning(
                        "Ignoring invalid inspiration cutout for item %s at %s: %s",
                        row.ItemId,
                        cutout_path.name,
                        exc,
                    )

            if image is None:
                try:
                    from inference.garment_extraction import extract_garment

                    image = extract_garment(
                        image_path.read_bytes(),
                        slot,
                        use_ai_fill=False,
                    )
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    logger.warning(
                        "Could not crop wardrobe item %s (%s) for inspiration "
                        "matching; using its original photo: %s",
                        row.ItemId,
                        wardrobe_item.category_name,
                        exc,
                    )
                    with Image.open(image_path) as source:
                        image = ImageOps.exif_transpose(source).copy()
                else:
                    temporary = generated_cutout.with_suffix(".tmp.png")
                    try:
                        CUTOUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
                        image.save(temporary, format="PNG")
                        temporary.replace(generated_cutout)
                    except OSError as exc:
                        logger.warning(
                            "Could not cache inspiration cutout for item %s: %s",
                            row.ItemId,
                            exc,
                        )
                    finally:
                        temporary.unlink(missing_ok=True)
            if "A" in image.getbands():
                alpha = image.getchannel("A")
                has_transparency = alpha.getextrema()[0] < 255
                alpha.close()
                if has_transparency:
                    try:
                        palettes_by_id[wardrobe_item.item_id] = (
                            extract_dominant_colors_from_rgba(image)
                        )
                    except ValueError as exc:
                        logger.warning(
                            "Could not extract foreground colors for inspiration "
                            "item %s: %s",
                            row.ItemId,
                            exc,
                        )
            images.append(image)
            image_ids.append(wardrobe_item.item_id)
        embeddings = extract_clip_embeddings_from_images(
            images,
            preserve_frame=True,
            trim_transparent=True,
        )
    finally:
        for image in images:
            image.close()

    by_id = dict(zip(image_ids, embeddings))
    updated = []
    for item in wardrobe_items:
        colors = palettes_by_id.get(item.item_id)
        if colors:
            weights = np.asarray(
                [max(0.0, float(color.get("percentage", 0.0))) for color in colors],
                dtype=np.float32,
            )
            if float(weights.sum()) <= 0:
                weights.fill(1.0 / len(weights))
            else:
                weights /= weights.sum()
            item = replace(
                item,
                color_hex=colors[0]["hex"],
                color_name=colors[0]["name"],
                color_palette_hexes=tuple(color["hex"] for color in colors),
                color_palette_names=tuple(color["name"] for color in colors),
                color_palette_rgb=tuple(
                    tuple(int(channel) for channel in color["rgb"])
                    for color in colors
                ),
                color_palette_weights=tuple(float(weight) for weight in weights),
            )
        updated.append(replace(item, embedding=by_id[item.item_id]))
    return updated


def _feedback_profile(
    db: Session,
    user_id: int,
    wardrobe_items=None,
    occasion: str | None = None,
    seed: int | None = None,
):
    from inference.category_inference import CategoryInferenceError, resolve_category
    from inference.recommendation import (
        FeedbackProfile,
        OccasionVote,
        PreferenceExample,
        normalize_occasion,
    )

    profile = FeedbackProfile()
    owned_rows = (
        db.query(ClothingItem, ClothingCategory.CategoryName)
        .join(ClothingCategory, ClothingCategory.CategoryId == ClothingItem.CategoryId)
        .filter(ClothingItem.UserId == user_id)
        .all()
    )
    owned_items = {item.ItemId: (item, category) for item, category in owned_rows}
    analyzed_items = {
        item.item_id: item for item in (wardrobe_items or [])
    }

    latest_outfit_feedback = {}
    for row in (
        db.query(OutfitFeedback)
        .filter(OutfitFeedback.UserId == user_id)
        .order_by(OutfitFeedback.FeedbackId)
        .all()
    ):
        key = _parse_item_key(row.ItemKey)
        if key and key <= owned_items.keys():
            latest_outfit_feedback[key] = row

    for key, row in latest_outfit_feedback.items():
        (profile.liked if row.Liked else profile.disliked).add(key)
        categories, colors, garment_styles = set(), set(), set()
        for item_id in key:
            item, category_name = owned_items[item_id]
            try:
                resolved_category = resolve_category(category_name)
            except CategoryInferenceError:
                resolved_category = category_name
            categories.update((resolved_category, category_name))
            analyzed = analyzed_items.get(item_id)
            color = (
                getattr(analyzed, "db_color", None)
                or getattr(analyzed, "color_name", None)
                or getattr(item, "Color", None)
            )
            style = (
                getattr(analyzed, "style_name", None)
                or getattr(item, "Style", None)
            )
            if color:
                colors.add(str(color))
            if style:
                garment_styles.add(str(style))
        profile.preference_examples.append(PreferenceExample(
            item_key=key,
            liked=bool(row.Liked),
            categories=frozenset(categories),
            colors=frozenset(colors),
            garment_styles=frozenset(garment_styles),
            template=row.Template,
            outfit_style=row.Style,
        ))
    from inference.recommendation import normalize_occasion

    latest_occasion_feedback = {}
    for row in (
        db.query(OccasionFeedback)
        .filter(OccasionFeedback.UserId == user_id)
        .order_by(OccasionFeedback.FeedbackId)
        .all()
    ):
        key = _parse_item_key(row.ItemKey)
        normalized_row_occasion = normalize_occasion(row.Occasion)
        if key and key <= owned_items.keys() and normalized_row_occasion:
            latest_occasion_feedback[(normalized_row_occasion, key)] = row

    for (normalized_row_occasion, key), row in latest_occasion_feedback.items():
        profile.occasion_votes.append(OccasionVote(
            occasion=normalized_row_occasion,
            item_key=key,
            suitable=bool(row.Suitable),
            template=row.Template,
            style=row.Style,
            category_key=row.CategoryKey,
        ))
    normalized_occasion = normalize_occasion(occasion)
    for row in (
        db.query(ItemPreferenceFeedback)
        .filter(ItemPreferenceFeedback.UserId == user_id)
        .all()
    ):
        if not row.Disliked:
            continue
        if row.Occasion is None or (
            normalized_occasion
            and normalize_occasion(row.Occasion) == normalized_occasion
        ):
            profile.item_dislikes.add(row.ItemId)
    from services.taste_learning import taste_scorer

    profile.taste = taste_scorer(db, user_id, seed)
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
@gated
def get_recommendations(
    payload: RecommendationRequest,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> RecommendationResponse:
    all_rows = _user_items(db, current_user.UserId)
    if not all_rows:
        return RecommendationResponse(
            recommendations=[],
            message="Your wardrobe is empty. Add some clothes first.",
            candidates_checked=0,
            skipped_item_ids=[],
            occasion=payload.occasion,
        )
    laundry_skipped = [
        item.ItemId for item, _ in all_rows
        if getattr(item, "IsInLaundry", False)
    ]
    rows = _available_user_items(all_rows)
    if not rows:
        return RecommendationResponse(
            recommendations=[],
            message="All wardrobe items are currently In Laundry. Mark items Available to get outfit recommendations.",
            candidates_checked=0,
            skipped_item_ids=laundry_skipped,
            occasion=payload.occasion,
        )
    try:
        season = parse_season(payload.season)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    eligible_rows = [
        row for row in rows
        if item_is_eligible(getattr(row[0], "Season", None), season)
    ]
    season_skipped = [
        row[0].ItemId for row in rows
        if not item_is_eligible(getattr(row[0], "Season", None), season)
    ]
    if not eligible_rows:
        return RecommendationResponse(
            recommendations=[],
            message=shortage_message(season, 0),
            candidates_checked=0,
            skipped_item_ids=list(dict.fromkeys([*laundry_skipped, *season_skipped])),
            occasion=payload.occasion,
        )
    try:
        from inference.clip_inference import ClipInferenceError, extract_text_embeddings
        from inference.color_inference import ColorInferenceError
        from inference.predictor import PredictionError, predict
        from inference.recommendation import (
            _is_funeral_accessory,
            _is_funeral_festive_item,
            _is_funeral_preferred_garment,
            _is_funeral_sober_item,
            _resolve,
            normalize_occasion,
            recommend_outfits,
        )

        items, photo_skipped = _wardrobe_items(eligible_rows)
        skipped = list(dict.fromkeys([
            *laundry_skipped,
            *season_skipped,
            *photo_skipped,
        ]))
        result = recommend_outfits(
            items,
            predict,
            occasion=payload.occasion,
            feedback=_feedback_profile(
                db, current_user.UserId, items, occasion=payload.occasion,
                seed=payload.variation_seed,
            ),
            text_embedder=extract_text_embeddings,
            max_results=payload.max_results,
            piece_counts=payload.piece_counts,
            recently_shown=[
                entry.model_dump() for entry in payload.recently_shown
            ],
            variation_seed=payload.variation_seed,
        )
        if normalize_occasion(payload.occasion) == "Funeral":
            funeral_accessory_ids = {
                item.item_id for item in items if _is_funeral_accessory(item)
            }
            funeral_ineligible_ids = {
                item.item_id
                for item in items
                if _resolve(item) in ("tops", "bottoms", "all-body", "outerwear")
                and (
                    not _is_funeral_sober_item(item)
                    or _is_funeral_festive_item(item)
                    or not _is_funeral_preferred_garment(item)
                )
            }
            if funeral_accessory_ids or funeral_ineligible_ids:
                result["recommendations"] = [
                    entry for entry in result["recommendations"]
                    if not (
                        (funeral_accessory_ids | funeral_ineligible_ids)
                        .intersection(entry["item_ids"])
                    )
                ]
                if not result["recommendations"]:
                    result["has_more"] = False
                    result["message"] = (
                        "No suitable simple, modest traditional clothing "
                        "combinations are available in your wardrobe."
                    )
    except (ClipInferenceError, ColorInferenceError, PredictionError) as exc:
        raise _ml_unavailable(exc) from exc
    response = RecommendationResponse(
        **result, skipped_item_ids=skipped, occasion=payload.occasion
    )
    return response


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
        if action == "remove_item":
            if payload.item_id not in set(payload.item_ids):
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "The removed item must belong to the selected suggestion.",
                )
            filters = [
                ItemPreferenceFeedback.UserId == current_user.UserId,
                ItemPreferenceFeedback.ItemId == payload.item_id,
            ]
            filters.append(
                ItemPreferenceFeedback.Occasion.is_(None)
                if payload.occasion is None
                else ItemPreferenceFeedback.Occasion == payload.occasion
            )
            row = db.query(ItemPreferenceFeedback).filter(*filters).first()
            if row is None:
                db.add(ItemPreferenceFeedback(
                    UserId=current_user.UserId,
                    ItemId=payload.item_id,
                    Occasion=payload.occasion,
                    Disliked=True,
                ))
            else:
                row.Disliked = True
        elif action in ("not_for_occasion", "good_for_occasion"):
            from inference.category_inference import CategoryInferenceError, resolve_category
            from inference.recommendation import category_key

            resolved = []
            for _, name in owned_rows:
                try:
                    resolved.append(resolve_category(name))
                except CategoryInferenceError:
                    resolved.append(name.lower())
            from inference.recommendation import normalize_occasion

            occasion = normalize_occasion(payload.occasion) or payload.occasion
            occasion = occasion[:50]
            target_items = frozenset(payload.item_ids)
            matching_rows = [
                candidate
                for candidate in db.query(OccasionFeedback).filter(
                    OccasionFeedback.UserId == current_user.UserId
                ).all()
                if normalize_occasion(candidate.Occasion) == occasion
                and _parse_item_key(candidate.ItemKey) == target_items
            ]
            row = max(matching_rows, key=lambda candidate: candidate.FeedbackId, default=None)
            for duplicate in matching_rows:
                if duplicate is not row:
                    db.delete(duplicate)
            if row is None:
                row = OccasionFeedback(
                    UserId=current_user.UserId, Occasion=occasion, ItemKey=key,
                    Suitable=False,
                )
                db.add(row)
            row.Suitable = action == "good_for_occasion"
            row.Occasion = occasion
            row.ItemKey = key
            row.Template = payload.template
            row.Style = payload.style
            row.CategoryKey = category_key(resolved)[:300]
        else:
            target_items = frozenset(payload.item_ids)
            matching_rows = [
                candidate
                for candidate in db.query(OutfitFeedback).filter(
                    OutfitFeedback.UserId == current_user.UserId
                ).all()
                if _parse_item_key(candidate.ItemKey) == target_items
            ]
            row = max(matching_rows, key=lambda candidate: candidate.FeedbackId, default=None)
            for duplicate in matching_rows:
                if duplicate is not row:
                    db.delete(duplicate)
            liked = {"like": True, "dislike": False}.get(action)
            if liked is None:
                if row is not None:
                    db.delete(row)
            elif row is None:
                db.add(OutfitFeedback(
                    UserId=current_user.UserId, ItemKey=key, Liked=liked,
                    Occasion=(payload.occasion or None) and payload.occasion[:50],
                    Template=payload.template,
                    Style=payload.style,
                ))
            else:
                row.Liked = liked
                row.ItemKey = key
                row.Occasion = (payload.occasion or None) and payload.occasion[:50]
                row.Template = payload.template
                row.Style = payload.style
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not save outfit feedback")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Feedback could not be saved."
        ) from exc
    # Reinforcement learning: this reaction is a reward for the user's taste model.
    from services.taste_learning import record_signal

    record_signal(
        db, current_user.UserId, payload.item_ids, action,
        occasion=payload.occasion, style=payload.style,
    )
    return FeedbackResponse(
        item_ids=sorted(set(payload.item_ids)),
        liked={"like": True, "dislike": False}.get(action),
        action=action,
    )


@router.get("/recommendations/feedback", response_model=FeedbackStateResponse)
def get_feedback_state(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> FeedbackStateResponse:
    owned_ids = {item.ItemId for item, _ in _user_items(db, current_user.UserId)}
    latest = {}
    for row in (
        db.query(OutfitFeedback)
        .filter(OutfitFeedback.UserId == current_user.UserId)
        .order_by(OutfitFeedback.FeedbackId)
        .all()
    ):
        item_ids = _parse_item_key(row.ItemKey)
        if item_ids and item_ids <= owned_ids:
            latest[("outfit", item_ids)] = FeedbackStateEntry(
                item_ids=sorted(item_ids),
                action="like" if row.Liked else "dislike",
            )

    from inference.recommendation import normalize_occasion

    for row in (
        db.query(OccasionFeedback)
        .filter(OccasionFeedback.UserId == current_user.UserId)
        .order_by(OccasionFeedback.FeedbackId)
        .all()
    ):
        item_ids = _parse_item_key(row.ItemKey)
        occasion = normalize_occasion(row.Occasion)
        if not item_ids or item_ids - owned_ids or not occasion:
            continue
        key = ("occasion", occasion, item_ids)
        if row.Suitable:
            latest.pop(key, None)
        else:
            latest[key] = FeedbackStateEntry(
                item_ids=sorted(item_ids),
                action="not_for_occasion",
                occasion=occasion,
            )
    return FeedbackStateResponse(feedback=list(latest.values()))


@router.delete("/recommendations/feedback", status_code=status.HTTP_204_NO_CONTENT)
def reset_feedback(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> None:
    db.query(OutfitFeedback).filter(OutfitFeedback.UserId == current_user.UserId).delete()
    db.query(OccasionFeedback).filter(OccasionFeedback.UserId == current_user.UserId).delete()
    db.query(ItemPreferenceFeedback).filter(
        ItemPreferenceFeedback.UserId == current_user.UserId
    ).delete()
    from services.taste_learning import reset as reset_taste

    reset_taste(db, current_user.UserId)
    db.commit()


@router.get("/recommendations/taste", response_model=TasteSummaryResponse)
def get_taste_summary(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> TasteSummaryResponse:
    """What the personal taste model has learned so far (for the app)."""
    from services.taste_learning import summary

    return TasteSummaryResponse(**summary(db, current_user.UserId))


@router.post("/recommendations/inspiration", response_model=InspirationResponse)
async def match_inspiration_photo(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    image: Annotated[UploadFile, File()],
) -> InspirationResponse:
    query_path = await _read_query_image(image)
    try:
        all_rows = _user_items(db, current_user.UserId)
        rows = _available_user_items(all_rows)
        laundry_item_ids = [
            row[0].ItemId
            for row in all_rows
            if getattr(row[0], "IsInLaundry", False)
        ]
        logger.debug(
            "Inspiration wardrobe loaded: total=%d available=%d "
            "filtered_in_laundry_item_ids=%s",
            len(all_rows),
            len(rows),
            laundry_item_ids,
        )
        if not rows:
            return InspirationResponse(
                groups=[], suggested_outfit_item_ids=[],
                message=(
                    "All wardrobe items are currently In Laundry. Mark items Available "
                    "to match inspiration."
                    if all_rows
                    else "Your wardrobe is empty. Add some clothes first."
                ),
            )
        from inference.clip_inference import ClipInferenceError, extract_text_embeddings
        from inference.recommendation import match_inspiration
        from inference.inspiration_features import (
            InspirationFeatureError,
            extract_inspiration_features,
            normalize_color_family,
        )

        try:
            items, skipped_items = _wardrobe_items(rows)
            if skipped_items:
                logger.debug(
                    "Inspiration wardrobe items skipped because their images are "
                    "unavailable: item_ids=%s",
                    skipped_items,
                )
            from ml_gate import run_heavy

            inspiration = await run_heavy(extract_inspiration_features, query_path)
            logger.debug(
                "Inspiration regions detected: regions=%s silhouette=%s "
                "layering_slots=%s",
                sorted(inspiration.embeddings),
                inspiration.silhouette,
                inspiration.layering_slots,
            )
            items = await run_heavy(
                _inspiration_wardrobe_embeddings,
                rows,
                items,
            )
            query = inspiration.embeddings.get("whole")
            if query is None:
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    "The inspiration photo did not contain a clear outfit. Try a photo with the full look visible.",
                )
            prompt_names = [
                prompt for _, prompt in INSPIRATION_STYLE_PROMPTS
            ]
            prompt_vectors = await run_heavy(
                extract_text_embeddings,
                [*INSPIRATION_FORMALITY_PROMPTS, *prompt_names],
            )
            text_scores = np.asarray(prompt_vectors) @ (
                query / max(float(np.linalg.norm(query)), 1e-12)
            )
            inspiration_formality = float(np.argmax(text_scores[:4]))
            inspiration_style = INSPIRATION_STYLE_PROMPTS[
                int(np.argmax(text_scores[4:]))
            ][0]
        except (ClipInferenceError, InspirationFeatureError) as exc:
            raise _ml_unavailable(exc) from exc
        except MemoryError as exc:
            raise _ml_unavailable(
                ClipInferenceError("Not enough memory to analyze this inspiration photo.")
            ) from exc
        query_colors = inspiration.palettes.get("whole", ())
        result = match_inspiration(
            query,
            items,
            inspiration_color_hex=query_colors[0] if query_colors else None,
            inspiration_color_hexes=query_colors,
            inspiration_region_embeddings=inspiration.embeddings,
            inspiration_region_palettes=inspiration.palettes,
            inspiration_region_palette_names=inspiration.palette_names,
            inspiration_region_palette_weights=inspiration.palette_weights,
            inspiration_silhouette=inspiration.silhouette,
            inspiration_structure=inspiration.structure,
            inspiration_garments=inspiration.garments,
            inspiration_formality=inspiration_formality,
            inspiration_style=inspiration_style,
            inspiration_layering_slots=inspiration.layering_slots,
            feedback=_feedback_profile(db, current_user.UserId, items),
        )
        diagnostics = result.pop("diagnostics", [])
        rows_by_id = {row.ItemId: (row, category) for row, category in rows}
        for entry in diagnostics:
            wardrobe_row = rows_by_id.get(entry["item_id"])
            if wardrobe_row is None:
                continue
            row, category_name = wardrobe_row
            entry.update({
                "name": row.ItemName,
                "database_category": category_name,
                "subcategory": getattr(row, "ModelLabel", None),
                "color": row.Color,
                "season": row.Season,
                "laundry_status": (
                    "in_laundry" if getattr(row, "IsInLaundry", False)
                    else "available"
                ),
            })
        detected_colors = {
            region: [
                {
                    "family": normalize_color_family(name),
                    "hex": color,
                }
                for color, name in zip(
                    inspiration.palettes.get(region, ()),
                    inspiration.palette_names.get(region, ()),
                )
            ]
            for region in inspiration.palettes
        }
        print(
            "Inspiration match "
            + json.dumps(
                {
                    "structure": inspiration.structure,
                    "structure_scores": {
                        key: round(value, 4)
                        for key, value in inspiration.structure_scores.items()
                    },
                    "garments": inspiration.garments,
                    "layers": inspiration.layering_slots,
                    "colors": detected_colors,
                    "wardrobe_scores": diagnostics,
                },
                separators=(",", ":"),
            ),
            flush=True,
        )
        message = ""
        if not result["groups"]:
            message = (
                "No wardrobe pieces met the close-match threshold. "
                "Try another inspiration photo or add more wardrobe items."
            )
        if result["missing_layering_slots"]:
            missing = ", ".join(result["missing_layering_slots"])
            message = f"{message} No close wardrobe match was found for the detected {missing} layer."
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
