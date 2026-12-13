import hashlib
import io
import logging
import re
import sys
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, Response
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from models.clothing import ClothingCategory, ClothingItem
from models.user import User
from schemas.clothing import (
    BulkClothingDeleteFailure,
    BulkClothingDeleteRequest,
    BulkClothingDeleteResponse,
    ClothingCategoryResponse,
    ClothingItemResponse,
    FavoriteStatusRequest,
    LaundryStatusRequest,
    SeasonSuggestionRequest,
    SeasonSuggestionResponse,
)
from schemas.recommendation import AutoClothingResponse, AutoDetection
from services.season import normalize_season, parse_season, suggest_season
from security import get_current_user, get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/clothing", tags=["Clothing"])

UPLOAD_DIRECTORY = Path(__file__).resolve().parents[1] / "uploads"
CUTOUT_DIRECTORY = UPLOAD_DIRECTORY / "cutouts"
MAX_IMAGE_SIZE_BYTES = 5 * 1024 * 1024
IMAGE_TYPES = {
    "image/jpeg": (b"\xff\xd8\xff", ".jpg"),
    "image/png": (b"\x89PNG\r\n\x1a\n", ".png"),
    "image/webp": (b"RIFF", ".webp"),
}
IMAGE_PATH_PATTERN = re.compile(r"^[0-9a-f]{32}\.(?:jpg|png|webp)$")

ML_DIR = Path(__file__).resolve().parents[1] / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
CUTOUT_DIRECTORY.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def _background_removal_session():
    from rembg import new_session

    return new_session("u2net")


def _commit(db: Session, failure_detail: str) -> None:
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        logger.info("Clothing operation conflicted with an existing database relation")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=failure_detail,
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not save clothing data")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The clothing data could not be saved. Please try again.",
        ) from exc


def _item_or_404(db: Session, item_id: int, user_id: int) -> ClothingItem:
    item = (
        db.query(ClothingItem)
        .filter(ClothingItem.ItemId == item_id, ClothingItem.UserId == user_id)
        .first()
    )
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Clothing item not found",
        )
    return item


def _item_response(
    db: Session, item: ClothingItem, request: Request
) -> ClothingItemResponse:
    category_name = (
        db.query(ClothingCategory.CategoryName)
        .filter(ClothingCategory.CategoryId == item.CategoryId)
        .scalar()
    )
    if category_name is None:
        logger.error("Clothing item %s references a missing category", item.ItemId)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The item's category could not be loaded.",
        )
    return ClothingItemResponse(
        ItemId=item.ItemId,
        CategoryId=item.CategoryId,
        CategoryName=category_name,
        ItemName=item.ItemName,
        Color=item.Color,
        Style=item.Style,
        ImagePath=item.ImagePath,
        ImageUrl=(
            str(request.url_for(
                "get_clothing_image",
                filename=item.ImagePath.rsplit("/", maxsplit=1)[-1],
            ))
            if item.ImagePath
            else None
        ),
        CreatedAt=item.CreatedAt,
        IsFavorite=item.IsFavorite,
        Season=normalize_season(getattr(item, "Season", None)),
        IsInLaundry=bool(getattr(item, "IsInLaundry", False)),
    )


def _validate_image_type(upload: UploadFile, content: bytes) -> str:
    declared_type = (upload.content_type or "").lower()
    image_type = IMAGE_TYPES.get(declared_type)
    if image_type is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Upload a JPEG, PNG, or WebP image.",
        )

    signature, extension = image_type
    valid_signature = content.startswith(signature)
    if declared_type == "image/webp":
        valid_signature = (
            valid_signature
            and len(content) >= 12
            and content[8:12] == b"WEBP"
        )
    if not valid_signature:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="The uploaded file content does not match its image type.",
        )

    return extension


async def _store_image(upload: UploadFile | None) -> str | None:
    if upload is None:
        return None

    contents = bytearray()
    while chunk := await upload.read(64 * 1024):
        contents.extend(chunk)
        if len(contents) > MAX_IMAGE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Images must be 5 MB or smaller.",
            )

    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded image is empty.",
        )

    extension = _validate_image_type(upload, bytes(contents))
    filename = f"{uuid.uuid4().hex}{extension}"
    destination = UPLOAD_DIRECTORY / filename
    try:
        with destination.open("xb") as image_file:
            image_file.write(contents)
    except OSError as exc:
        logger.exception("Could not store uploaded clothing image")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The image could not be stored.",
        ) from exc

    return f"/clothing/images/{filename}"


def _remove_image(image_path: str | None) -> None:
    if image_path is None:
        return

    filename = image_path.rsplit("/", maxsplit=1)[-1]
    if not IMAGE_PATH_PATTERN.fullmatch(filename):
        logger.warning("Skipped removal of an unmanaged clothing image path")
        return

    image_file = UPLOAD_DIRECTORY / filename
    try:
        image_file.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove clothing image %s", filename)


def _remove_image_if_unreferenced(db: Session, image_path: str | None) -> None:
    if image_path is None:
        return

    still_referenced = (
        db.query(ClothingItem.ItemId)
        .filter(ClothingItem.ImagePath == image_path)
        .first()
    )
    if still_referenced is None:
        _remove_image(image_path)


def _clean_text(value: str | None, field_name: str, max_length: int) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if len(cleaned) > max_length:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"{field_name} must be {max_length} characters or fewer.",
        )
    return cleaned or None


@router.get("/categories", response_model=list[ClothingCategoryResponse])
def get_clothing_categories(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> list[ClothingCategory]:
    del current_user
    return db.query(ClothingCategory).order_by(ClothingCategory.CategoryName).all()


@router.post(
    "/season-suggestion",
    response_model=SeasonSuggestionResponse,
)
def get_season_suggestion(
    payload: SeasonSuggestionRequest,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> SeasonSuggestionResponse:
    del current_user
    category_name = None
    if payload.category_id is not None:
        category_name = (
            db.query(ClothingCategory.CategoryName)
            .filter(ClothingCategory.CategoryId == payload.category_id)
            .scalar()
        )
        if category_name is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Select a valid clothing category.",
            )
    suggestion = suggest_season(
        item_name=payload.item_name,
        color=payload.color,
        style=payload.style,
        category_name=category_name,
    )
    return SeasonSuggestionResponse(
        season=suggestion.season,
        reason=suggestion.reason,
        needs_confirmation=suggestion.needs_confirmation,
    )


@router.get("", response_model=list[ClothingItemResponse])
def get_clothing_items(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> list[ClothingItemResponse]:
    items = (
        db.query(ClothingItem, ClothingCategory.CategoryName)
        .join(
            ClothingCategory,
            ClothingItem.CategoryId == ClothingCategory.CategoryId,
        )
        .filter(ClothingItem.UserId == current_user.UserId)
        .order_by(ClothingItem.CreatedAt.desc(), ClothingItem.ItemId.desc())
        .all()
    )
    return [
        ClothingItemResponse(
            ItemId=item.ItemId,
            CategoryId=item.CategoryId,
            CategoryName=category_name,
            ItemName=item.ItemName,
            Color=item.Color,
            Style=item.Style,
            ImagePath=item.ImagePath,
            ImageUrl=(
                str(request.url_for(
                    "get_clothing_image",
                    filename=item.ImagePath.rsplit("/", maxsplit=1)[-1],
                ))
                if item.ImagePath
                else None
            ),
            CreatedAt=item.CreatedAt,
            IsFavorite=item.IsFavorite,
            Season=normalize_season(getattr(item, "Season", None)),
            IsInLaundry=bool(getattr(item, "IsInLaundry", False)),
        )
        for item, category_name in items
    ]


@router.post(
    "",
    response_model=ClothingItemResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_clothing_item(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    category_id: Annotated[int, Form(gt=0)],
    item_name: Annotated[str | None, Form(max_length=100)] = None,
    color: Annotated[str | None, Form(max_length=50)] = None,
    style: Annotated[str | None, Form(max_length=50)] = None,
    season: Annotated[str | None, Form()] = None,
    image: Annotated[UploadFile | None, File()] = None,
) -> ClothingItemResponse:
    cleaned_item_name = _clean_text(item_name, "Item name", 100)
    cleaned_color = _clean_text(color, "Color", 50)
    cleaned_style = _clean_text(style, "Style", 50)
    try:
        cleaned_season = parse_season(season)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    if (
        cleaned_item_name is None
        and cleaned_color is None
        and cleaned_style is None
        and image is None
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Add an item name, colour, style, or image.",
        )

    category = (
        db.query(ClothingCategory)
        .filter(ClothingCategory.CategoryId == category_id)
        .first()
    )
    if category is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Select a valid clothing category.",
        )
    if season is None:
        suggestion = suggest_season(
            item_name=cleaned_item_name,
            color=cleaned_color,
            style=cleaned_style,
            category_name=category.CategoryName,
        )
        cleaned_season = suggestion.season

    image_path = await _store_image(image)
    item = ClothingItem(
        UserId=current_user.UserId,
        CategoryId=category_id,
        ItemName=cleaned_item_name,
        Color=cleaned_color,
        Style=cleaned_style,
        ImagePath=image_path,
        Season=cleaned_season,
    )
    db.add(item)
    try:
        _commit(db, "The selected category is no longer available.")
    except HTTPException:
        _remove_image(image_path)
        raise
    db.refresh(item)

    return ClothingItemResponse(
        ItemId=item.ItemId,
        CategoryId=item.CategoryId,
        CategoryName=category.CategoryName,
        ItemName=item.ItemName,
        Color=item.Color,
        Style=item.Style,
        ImagePath=item.ImagePath,
        ImageUrl=(
            str(request.url_for(
                "get_clothing_image",
                filename=item.ImagePath.rsplit("/", maxsplit=1)[-1],
            ))
            if item.ImagePath
            else None
        ),
        CreatedAt=item.CreatedAt,
        IsFavorite=item.IsFavorite,
        Season=normalize_season(getattr(item, "Season", None)),
        IsInLaundry=bool(getattr(item, "IsInLaundry", False)),
    )


FEATURE_CACHE_DIRECTORY = UPLOAD_DIRECTORY / "features"


def _model_categories() -> list[str]:
    from inference.garment_classifier import MODEL_CATEGORIES

    return list(MODEL_CATEGORIES)


def _reference_items(db: Session, user_id: int) -> list[tuple]:
    """(CLIP embedding, category) for this user's already-analysed items, so a
    category the user corrected once is remembered for similar photos."""
    import numpy as np

    rows = (
        db.query(ClothingItem.ItemId, ClothingCategory.CategoryName)
        .join(ClothingCategory, ClothingCategory.CategoryId == ClothingItem.CategoryId)
        .filter(ClothingItem.UserId == user_id)
        .all()
    )
    references = []
    for item_id, category_name in rows:
        for cache in FEATURE_CACHE_DIRECTORY.glob(f"{item_id}-*-v2.npz"):
            try:
                references.append((np.load(cache)["embedding"], category_name))
            except (OSError, KeyError, ValueError):
                pass
            break
    return references


def _write_feature_cache(item_id: int, source_hash: str, analysis: dict) -> None:
    import numpy as np

    embedding = analysis.get("embedding")
    if embedding is None or len(embedding) == 0:
        return
    FEATURE_CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    formality = ["casual", "semi-formal", "festive", "bridal"].index(analysis["formality"])
    np.savez(
        FEATURE_CACHE_DIRECTORY / f"{item_id}-{source_hash[:16]}-v2.npz",
        embedding=embedding,
        color_hex=np.array(analysis["color_hex"]),
        color_name=np.array(analysis["color_name"]),
        busy=np.array(analysis["busy"]),
        formality=np.array(formality),
    )


def _category_by_name(db: Session, name: str) -> ClothingCategory:
    category = (
        db.query(ClothingCategory).filter(ClothingCategory.CategoryName == name).first()
    )
    if category is None:  # older databases: add categories the model can produce
        category = ClothingCategory(CategoryName=name)
        db.add(category)
        db.flush()
    return category


MAX_CUTOUT_SIDE = 1280


def _downscaled(source_bytes: bytes) -> bytes:
    """Shrink very large phone photos before background removal. The remover
    works at 320 px internally, so a 4000 px photo only costs time and memory."""
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(source_bytes)) as image:
            if max(image.size) <= MAX_CUTOUT_SIDE:
                return source_bytes
            image = ImageOps.exif_transpose(image)
            image.thumbnail((MAX_CUTOUT_SIDE, MAX_CUTOUT_SIDE))
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=92)
            return buffer.getvalue()
    except Exception:
        return source_bytes


def _make_cutout(source_bytes: bytes) -> bytes | None:
    try:
        from rembg import remove

        from ml_gate import heavy

        with heavy():
            isolated = remove(
                _downscaled(source_bytes),
                session=_background_removal_session(),
                post_process_mask=True,
            )
        return isolated if isolated.startswith(b"\x89PNG\r\n\x1a\n") else None
    except Exception:  # background removal is a nice-to-have
        logger.info("Cutout could not be created for an automatic upload")
        return None


def _is_transparent_cutout(path: Path) -> bool:
    from PIL import Image

    try:
        with Image.open(path) as image:
            alpha = image.convert("RGBA").getchannel("A")
            histogram = alpha.histogram()
            pixels = sum(histogram)
            transparent = sum(histogram[:255])
            return pixels > 0 and transparent / pixels > 0.001 and histogram[255] > 0
    except (OSError, ValueError):
        return False


@router.post(
    "/auto",
    response_model=AutoClothingResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_clothing_item_from_photo(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    image: Annotated[UploadFile, File()],
) -> AutoClothingResponse:
    """Upload a photo only: the garment model fills in category, name, colour
    and style. The user can correct anything afterwards."""
    image_path = await _store_image(image)
    stored = UPLOAD_DIRECTORY / image_path.rsplit("/", maxsplit=1)[-1]
    source_bytes = stored.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    temp_cutout = CUTOUT_DIRECTORY / f".auto-{uuid.uuid4().hex}.png"
    categories = [c.CategoryName for c in db.query(ClothingCategory).all()]
    references = _reference_items(db, current_user.UserId)

    def analyse():
        # Runs in a worker thread, one AI job at a time (see ml_gate.py).
        from inference.garment_analysis import analyse_photo

        cut = _make_cutout(source_bytes)
        if cut:
            temp_cutout.write_bytes(cut)
        return cut, analyse_photo(
            stored,
            temp_cutout if cut else None,
            available_categories=sorted(set(categories) | set(_model_categories())),
            reference_items=references,
        )

    try:
        from ml_gate import run_heavy

        cutout_bytes, analysis = await run_heavy(analyse)
    except Exception as exc:
        temp_cutout.unlink(missing_ok=True)
        _remove_image(image_path)
        logger.exception("Automatic garment analysis failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"The photo could not be analysed: {exc}",
        ) from exc

    try:
        category = _category_by_name(db, analysis["category_name"])
        item = ClothingItem(
            UserId=current_user.UserId,
            CategoryId=category.CategoryId,
            ItemName=analysis["item_name"][:100],
            Color=analysis["color_name"][:50],
            Style=analysis["formality"][:50],
            ImagePath=image_path,
            ModelLabel=(analysis["model_label"] or None) and analysis["model_label"][:50],
            Season=suggest_season(
                item_name=analysis["item_name"],
                color=analysis["color_name"],
                style=analysis["formality"],
                category_name=category.CategoryName,
                model_label=analysis["model_label"],
            ).season,
        )
        db.add(item)
        alternatives = []
        for name, confidence in analysis["alternatives"]:
            alt = _category_by_name(db, name)
            alternatives.append({
                "category_id": alt.CategoryId,
                "category_name": name,
                "confidence": round(float(confidence), 4),
            })
        _commit(db, "The item could not be saved.")
    except HTTPException:
        temp_cutout.unlink(missing_ok=True)
        _remove_image(image_path)
        raise
    db.refresh(item)
    if cutout_bytes:
        temp_cutout.replace(CUTOUT_DIRECTORY / f"{item.ItemId}-{source_hash}.png")
    try:
        _write_feature_cache(item.ItemId, source_hash, analysis)
    except Exception:  # cache is an optimisation only
        logger.info("Feature cache not written for item %s", item.ItemId)

    return AutoClothingResponse(
        item=_item_response(db, item, request),
        detection=AutoDetection(
            model_label=analysis["model_label"],
            category_confidence=round(float(analysis["category_confidence"]), 4),
            needs_review=bool(analysis["needs_review"]),
            alternatives=alternatives,
            busy=round(float(analysis["busy"]), 3),
            formality=analysis["formality"],
        ),
    )


@router.get("/{item_id}", response_model=ClothingItemResponse)
def get_clothing_item(
    item_id: int,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> ClothingItemResponse:
    item = _item_or_404(db, item_id, current_user.UserId)
    return _item_response(db, item, request)


@router.put("/{item_id}", response_model=ClothingItemResponse)
async def update_clothing_item(
    item_id: int,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
    category_id: Annotated[int | None, Form(gt=0)] = None,
    item_name: Annotated[str | None, Form(max_length=100)] = None,
    color: Annotated[str | None, Form(max_length=50)] = None,
    style: Annotated[str | None, Form(max_length=50)] = None,
    season: Annotated[str | None, Form()] = None,
    image: Annotated[UploadFile | None, File()] = None,
) -> ClothingItemResponse:
    item = _item_or_404(db, item_id, current_user.UserId)
    cleaned_item_name = (
        _clean_text(item_name, "Item name", 100)
        if item_name is not None
        else item.ItemName
    )
    cleaned_color = (
        _clean_text(color, "Color", 50) if color is not None else item.Color
    )
    cleaned_style = (
        _clean_text(style, "Style", 50) if style is not None else item.Style
    )
    cleaned_season = None
    if season is not None:
        try:
            cleaned_season = parse_season(season, required=True)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    if (
        category_id is None
        and item_name is None
        and color is None
        and style is None
        and season is None
        and image is None
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least one field to update.",
        )
    if (
        cleaned_item_name is None
        and cleaned_color is None
        and cleaned_style is None
        and item.ImagePath is None
        and image is None
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Add an item name, colour, style, or image.",
        )

    category = None
    if category_id is not None:
        category = (
            db.query(ClothingCategory)
            .filter(ClothingCategory.CategoryId == category_id)
            .first()
        )
        if category is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Select a valid clothing category.",
            )
        item.CategoryId = category_id
    if item_name is not None:
            item.ItemName = cleaned_item_name
    if color is not None:
            item.Color = cleaned_color
    if style is not None:
            item.Style = cleaned_style
    if cleaned_season is not None:
        item.Season = cleaned_season

    new_image_path = await _store_image(image)
    old_image_path = item.ImagePath
    if new_image_path is not None:
        item.ImagePath = new_image_path
    try:
        _commit(db, "The selected category is no longer available.")
    except HTTPException:
        _remove_image(new_image_path)
        raise
    db.refresh(item)

    if new_image_path is not None:
        _remove_image_if_unreferenced(db, old_image_path)
    return _item_response(db, item, request)


@router.patch("/{item_id}/favorite", response_model=ClothingItemResponse)
def update_clothing_favorite(
    item_id: int,
    payload: FavoriteStatusRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> ClothingItemResponse:
    item = _item_or_404(db, item_id, current_user.UserId)
    item.IsFavorite = payload.isFavorite
    _commit(db, "The favourite status could not be saved.")
    db.refresh(item)
    return _item_response(db, item, request)


@router.patch("/{item_id}/laundry-status", response_model=ClothingItemResponse)
def update_clothing_laundry_status(
    item_id: int,
    payload: LaundryStatusRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> ClothingItemResponse:
    item = _item_or_404(db, item_id, current_user.UserId)
    item.IsInLaundry = payload.isInLaundry
    _commit(db, "The laundry status could not be saved.")
    db.refresh(item)
    return _item_response(db, item, request)


@router.delete("/bulk", response_model=BulkClothingDeleteResponse)
def bulk_delete_clothing_items(
    payload: BulkClothingDeleteRequest,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> BulkClothingDeleteResponse:
    if len(set(payload.item_ids)) != len(payload.item_ids):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Each clothing item can only be selected once.",
        )

    deleted_item_ids: list[int] = []
    failed_items: list[BulkClothingDeleteFailure] = []
    deleted_image_paths: list[str] = []

    for item_id in payload.item_ids:
        item = (
            db.query(ClothingItem)
            .filter(
                ClothingItem.ItemId == item_id,
                ClothingItem.UserId == current_user.UserId,
            )
            .first()
        )
        if item is None:
            failed_items.append(
                BulkClothingDeleteFailure(
                    item_id=item_id,
                    reason="Clothing item not found or not owned by this user.",
                )
            )
            continue

        image_path = item.ImagePath
        db.delete(item)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            failed_items.append(
                BulkClothingDeleteFailure(
                    item_id=item_id,
                    reason="This clothing item is used by an outfit and cannot be deleted yet.",
                )
            )
            continue
        except SQLAlchemyError:
            db.rollback()
            logger.exception(
                "Could not delete clothing item %s during bulk deletion",
                item_id,
            )
            failed_items.append(
                BulkClothingDeleteFailure(
                    item_id=item_id,
                    reason="The item could not be deleted because of a database error.",
                )
            )
            continue

        deleted_item_ids.append(item_id)
        if image_path:
            deleted_image_paths.append(image_path)

    for image_path in deleted_image_paths:
        _remove_image_if_unreferenced(db, image_path)

    return BulkClothingDeleteResponse(
        deleted_item_ids=deleted_item_ids,
        failed_items=failed_items,
    )


@router.delete("/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_clothing_item(
    item_id: int,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> Response:
    item = _item_or_404(db, item_id, current_user.UserId)
    image_path = item.ImagePath
    db.delete(item)
    _commit(
        db,
        "This clothing item is used by an outfit and cannot be deleted yet.",
    )
    _remove_image_if_unreferenced(db, image_path)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/images/{filename}", response_class=FileResponse)
def get_clothing_image(
    filename: str,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> FileResponse:
    if not IMAGE_PATH_PATTERN.fullmatch(filename):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found",
        )

    image_path = f"/clothing/images/{filename}"
    item = (
        db.query(ClothingItem.ItemId)
        .filter(
            ClothingItem.UserId == current_user.UserId,
            ClothingItem.ImagePath == image_path,
        )
        .first()
    )
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found",
        )

    image_file = (UPLOAD_DIRECTORY / filename).resolve()
    if image_file.parent != UPLOAD_DIRECTORY.resolve() or not image_file.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found",
        )

    media_type = {
        ".jpg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }[image_file.suffix.lower()]
    return FileResponse(
        image_file,
        media_type=media_type,
        headers={
            "Cache-Control": "private, max-age=300",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/{item_id}/cutout", response_class=FileResponse)
def get_clothing_cutout(
    item_id: int,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> FileResponse:
    item = _item_or_404(db, item_id, current_user.UserId)
    if not item.ImagePath:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="This clothing item has no image to isolate.",
        )

    filename = item.ImagePath.rsplit("/", maxsplit=1)[-1]
    if not IMAGE_PATH_PATTERN.fullmatch(filename):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The original clothing image is unavailable.",
        )
    source_path = (UPLOAD_DIRECTORY / filename).resolve()
    if source_path.parent != UPLOAD_DIRECTORY.resolve() or not source_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="The original clothing image is unavailable.",
        )

    try:
        from ml_gate import file_digest, heavy

        source_hash = file_digest(source_path)
        cutout_path = CUTOUT_DIRECTORY / f"{item_id}-{source_hash}.png"
        crop_ready = _is_transparent_cutout(
            CUTOUT_DIRECTORY / f"{item_id}-{source_hash}-crop2.png"
        )
        if not crop_ready and not _is_transparent_cutout(cutout_path):
            from rembg import remove

            # One background removal at a time (the app asks for many cut-outs
            # at once); re-check afterwards in case another request made it.
            with heavy():
                if _is_transparent_cutout(cutout_path):
                    isolated_image = cutout_path.read_bytes()
                else:
                    isolated_image = remove(
                        _downscaled(source_path.read_bytes()),
                        session=_background_removal_session(),
                        post_process_mask=True,
                    )
            if not isolated_image.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("The background remover did not return a PNG.")
            from PIL import Image

            with Image.open(io.BytesIO(isolated_image)) as processed_image:
                if "A" not in processed_image.getbands():
                    raise ValueError("The isolated image has no transparency.")
                alpha_min, alpha_max = processed_image.getchannel("A").getextrema()
                if alpha_min == 255 or alpha_max == 0:
                    raise ValueError("The background could not be separated.")

            temporary_path = CUTOUT_DIRECTORY / (
                f".{item_id}-{source_hash}-{uuid.uuid4().hex}.tmp"
            )
            try:
                temporary_path.write_bytes(isolated_image)
                temporary_path.replace(cutout_path)
            finally:
                temporary_path.unlink(missing_ok=True)
    except ModuleNotFoundError as exc:
        logger.info("Optional rembg package is unavailable for clothing cutouts")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Background isolation is not installed; the original photo is available.",
        ) from exc
    except Exception as exc:
        logger.exception("Could not isolate clothing image for item %s", item_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="This photo could not be isolated; the original photo is available.",
        ) from exc

    crop_path = CUTOUT_DIRECTORY / f"{item_id}-{source_hash}-crop2.png"
    if not _is_transparent_cutout(crop_path):
        try:
            import numpy as np
            from PIL import Image
            from scipy import ndimage

            with Image.open(cutout_path) as cutout:
                cutout = cutout.convert("RGBA")
                # Keep only the garment: drop small leftover blobs (hanger hooks,
                # table edges, bits of background the remover missed).
                rgba = np.asarray(cutout).copy()
                solid = rgba[..., 3] > 40
                labels, count = ndimage.label(solid)
                if count > 1:
                    sizes = ndimage.sum(solid, labels, range(1, count + 1))
                    keep = np.isin(labels, 1 + np.flatnonzero(sizes >= 0.12 * sizes.max()))
                    rgba[..., 3] = np.where(keep | (rgba[..., 3] <= 40) & ndimage.binary_dilation(keep, iterations=3), rgba[..., 3], 0)
                    cutout = Image.fromarray(rgba, "RGBA")
                alpha = cutout.getchannel("A").point(lambda value: 255 if value > 8 else 0)
                box = alpha.getbbox()
                if box:
                    margin = max(1, int(0.02 * max(cutout.size)))
                    box = (
                        max(box[0] - margin, 0),
                        max(box[1] - margin, 0),
                        min(box[2] + margin, cutout.width),
                        min(box[3] + margin, cutout.height),
                    )
                    cutout = cutout.crop(box)
                temporary = CUTOUT_DIRECTORY / f".{item_id}-{uuid.uuid4().hex}-crop.tmp"
                cutout.save(temporary, format="PNG")
                temporary.replace(crop_path)
        except Exception:  # cropping is cosmetic; serve the full cutout instead
            logger.info("Could not crop cutout for item %s", item_id)
            crop_path = cutout_path

    # Tightly cropped to the garment so the app can place it on the body.
    return FileResponse(
        crop_path,
        media_type="image/png",
        headers={
            "Cache-Control": "private, max-age=31536000, immutable",
            "X-Content-Type-Options": "nosniff",
        },
    )

def relabel_hijab_photos() -> int:
    """One-off: items saved as "Dupatta" whose photo is clearly a hijab (worn on a
    head / mannequin) are moved to the new "Hijab" category. Runs once."""
    marker = UPLOAD_DIRECTORY / ".hijab_relabel_v1"
    if marker.exists():
        return 0
    from database import SessionLocal
    from inference.clip_inference import extract_clip_embeddings, extract_text_embeddings
    from inference.garment_classifier import clip_category_probabilities

    changed = 0
    with SessionLocal() as db:
        dupatta = db.query(ClothingCategory).filter(ClothingCategory.CategoryName == "Dupatta").first()
        if dupatta is None:
            marker.write_text("no dupatta category")
            return 0
        hijab = _category_by_name(db, "Hijab")
        items = (
            db.query(ClothingItem)
            .filter(ClothingItem.CategoryId == dupatta.CategoryId, ClothingItem.ImagePath.isnot(None))
            .all()
        )
        for item in items:
            path = UPLOAD_DIRECTORY / item.ImagePath.rsplit("/", maxsplit=1)[-1]
            if not path.is_file():
                continue
            embedding = extract_clip_embeddings([path])[0]
            probs = clip_category_probabilities(embedding, ["Dupatta", "Hijab"], extract_text_embeddings)
            if probs.get("Hijab", 0.0) > 0.6:
                item.CategoryId = hijab.CategoryId
                if item.ItemName and item.ItemName.lower().endswith("dupatta"):
                    item.ItemName = item.ItemName[: -len("dupatta")] + "hijab"
                changed += 1
        db.commit()
    marker.write_text(f"relabelled {changed}")
    return changed
