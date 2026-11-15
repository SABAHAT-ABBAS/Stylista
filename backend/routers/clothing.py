import hashlib
import io
import logging
import re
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
)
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
    image: Annotated[UploadFile | None, File()] = None,
) -> ClothingItemResponse:
    cleaned_item_name = _clean_text(item_name, "Item name", 100)
    cleaned_color = _clean_text(color, "Color", 50)
    cleaned_style = _clean_text(style, "Style", 50)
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

    image_path = await _store_image(image)
    item = ClothingItem(
        UserId=current_user.UserId,
        CategoryId=category_id,
        ItemName=cleaned_item_name,
        Color=cleaned_color,
        Style=cleaned_style,
        ImagePath=image_path,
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
    if (
        category_id is None
        and item_name is None
        and color is None
        and style is None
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
        source_bytes = source_path.read_bytes()
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        cutout_path = CUTOUT_DIRECTORY / f"{item_id}-{source_hash}.png"
        if not cutout_path.is_file():
            from rembg import remove

            isolated_image = remove(
                source_bytes,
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

    return FileResponse(
        cutout_path,
        media_type="image/png",
        headers={
            "Cache-Control": "private, max-age=31536000, immutable",
            "X-Content-Type-Options": "nosniff",
        },
    )