"""Compose the user's own garment photos into a flat-lay board or layout preview."""
import hashlib
import logging
import sys
import uuid
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from models.clothing import ClothingCategory, ClothingItem
from models.user import User
from security import get_current_user, get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/outfits/styled-look", tags=["Styled looks"])

ML_DIR = Path(__file__).resolve().parents[1] / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
UPLOAD_DIRECTORY = Path(__file__).resolve().parents[1] / "uploads"
CUTOUT_DIRECTORY = UPLOAD_DIRECTORY / "cutouts"
LOOK_DIRECTORY = UPLOAD_DIRECTORY / "styled_looks"
COMPOSER_VERSION = "c12"


class StyledLookRequest(BaseModel):
    item_ids: list[int] = Field(min_length=1, max_length=24)
    # "board": composed flat-lay outfit (default); "body": local garment layout
    style: Literal["board", "body"] = "board"
    variation: Literal["editorial", "layered", "open", "front-tuck"] = "editorial"


class StyledLookResponse(BaseModel):
    image_url: str
    cached: bool


def _cutout(item: ClothingItem, category: str = ""):
    """Only the garment (no hanger, stand, legs or stickers), small gaps filled
    by a free local AI model. Created once per photo, then reused."""
    from PIL import Image

    source = UPLOAD_DIRECTORY / item.ImagePath.rsplit("/", maxsplit=1)[-1]
    if not source.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "A clothing photo is missing.")
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    from inference.outfit_composer import slot_for

    slot = slot_for(category, item.ItemName or "")
    garment = CUTOUT_DIRECTORY / f"{item.ItemId}-{digest[:16]}-{slot}-garment2.png"
    if garment.is_file() and _is_transparent_cutout(garment):
        with Image.open(garment) as image:
            return image.convert("RGBA"), digest
    try:
        from inference.garment_extraction import extract_garment

        from ml_gate import heavy

        with heavy():
            image = extract_garment(data, slot)
        CUTOUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        temporary = garment.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            image.save(temporary, format="PNG")
            temporary.replace(garment)
        finally:
            temporary.unlink(missing_ok=True)
        if not _is_transparent_cutout(garment):
            raise ValueError("Garment extraction returned an opaque image.")
        return image, digest
    except Exception:
        logger.exception("Garment extraction failed; trying background removal")
    path = CUTOUT_DIRECTORY / f"{item.ItemId}-{digest}.png"
    if not path.is_file() or not _is_transparent_cutout(path):
        from routers.clothing import _make_cutout

        cut = _make_cutout(data)
        if not cut:
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE,
                "Garment cut-out is unavailable because background removal failed.",
            )
        CUTOUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
        try:
            temporary.write_bytes(cut)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if not _is_transparent_cutout(path):
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The clothing photo could not be separated from its background.",
        )
    with Image.open(path) as image:
        return image.convert("RGBA"), digest


def _is_transparent_cutout(path: Path) -> bool:
    from PIL import Image

    try:
        with Image.open(path) as image:
            alpha = image.convert("RGBA").getchannel("A")
            minimum, maximum = alpha.getextrema()
            return minimum < 255 and maximum > 0
    except (OSError, ValueError):
        return False


@router.post("", response_model=StyledLookResponse)
def create_styled_look(
    payload: StyledLookRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> StyledLookResponse:
    ids = sorted(set(payload.item_ids))
    rows = (
        db.query(ClothingItem, ClothingCategory.CategoryName)
        .join(ClothingCategory, ClothingCategory.CategoryId == ClothingItem.CategoryId)
        .filter(ClothingItem.UserId == current_user.UserId, ClothingItem.ItemId.in_(ids))
        .all()
    )
    if len(rows) != len(ids) or any(not item.ImagePath for item, _ in rows):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "Every piece needs a photo in your wardrobe."
        )
    order = {item_id: index for index, item_id in enumerate(payload.item_ids)}
    rows.sort(key=lambda row: order.get(row[0].ItemId, 0))
    pieces, parts = [], [COMPOSER_VERSION, payload.style]
    for item, category in rows:
        image, digest = _cutout(item, category)
        pieces.append((category, item.ItemName or "", image))
        parts.append(f"{item.ItemId}:{category}:{digest[:12]}")
    parts.append(payload.variation)
    filename = f"{current_user.UserId}-{hashlib.sha256('|'.join(sorted(parts)).encode()).hexdigest()[:24]}.jpg"
    target = LOOK_DIRECTORY / filename
    url = str(request.url_for("get_styled_look", filename=filename))
    if target.is_file():
        return StyledLookResponse(image_url=url, cached=True)

    from inference.outfit_board import compose_board
    from inference.outfit_composer import compose_outfit

    try:
        from ml_gate import heavy

        with heavy():
            if payload.style == "board":
                composed = compose_board(pieces, variation=payload.variation)
            else:
                composed = compose_outfit(pieces)
    except Exception as exc:
        logger.exception("Outfit composition failed")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, "The look could not be composed."
        ) from exc
    LOOK_DIRECTORY.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    composed.save(temporary, format="JPEG", quality=90)
    temporary.replace(target)
    return StyledLookResponse(image_url=url, cached=False)


@router.get("/{filename}", name="get_styled_look")
def get_styled_look(
    filename: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> FileResponse:
    if not filename.startswith(f"{current_user.UserId}-") or "/" in filename or "\\" in filename:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Look not found.")
    path = LOOK_DIRECTORY / filename
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Look not found.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=31536000"})
