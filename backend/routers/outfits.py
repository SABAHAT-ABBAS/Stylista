import hashlib
import logging
import sys
from pathlib import Path
from typing import Annotated, get_args

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import delete, insert, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from models.clothing import ClothingCategory, ClothingItem
from models.outfit import Outfit, outfit_items, outfit_occasions
from models.user import User
from schemas.clothing import ClothingItemResponse
from schemas.outfit import (
    OutfitCompatibilityRequest,
    OutfitCompatibilityResponse,
    OutfitOccasion,
    OutfitFavoriteRequest,
    OutfitResponse,
    OutfitWriteRequest,
)
from security import get_current_user, get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/outfits", tags=["Outfits"])
KNOWN_OCCASIONS = frozenset(get_args(OutfitOccasion))
ML_DIR = Path(__file__).resolve().parents[1] / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))
UPLOAD_DIRECTORY = Path(__file__).resolve().parents[1] / "uploads"
CUTOUT_DIRECTORY = UPLOAD_DIRECTORY / "cutouts"


def _outfit_or_404(db: Session, outfit_id: int, user_id: int) -> Outfit:
    outfit = (
        db.query(Outfit)
        .filter(Outfit.OutfitId == outfit_id, Outfit.UserId == user_id)
        .first()
    )
    if outfit is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Outfit not found",
        )
    return outfit


def _owned_items(
    db: Session, item_ids: list[int], user_id: int
) -> list[ClothingItem]:
    if len(set(item_ids)) != len(item_ids):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Each clothing item can only be added once.",
        )

    items = (
        db.query(ClothingItem)
        .filter(
            ClothingItem.UserId == user_id,
            ClothingItem.ItemId.in_(item_ids),
        )
        .all()
    )
    if len(items) != len(item_ids):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="One or more selected clothing items are unavailable.",
        )
    return items


def _item_response(
    db: Session, item: ClothingItem, category_name: str, request: Request
) -> ClothingItemResponse:
    return ClothingItemResponse(
        ItemId=item.ItemId,
        CategoryId=item.CategoryId,
        CategoryName=category_name,
        ItemName=item.ItemName,
        Color=item.Color,
        Style=item.Style,
        ImagePath=item.ImagePath,
        ImageUrl=(
            str(
                request.url_for(
                    "get_clothing_image",
                    filename=item.ImagePath.rsplit("/", maxsplit=1)[-1],
                )
            )
            if item.ImagePath
            else None
        ),
        CreatedAt=item.CreatedAt,
        IsFavorite=item.IsFavorite,
    )


def _outfit_response(
    db: Session, outfit: Outfit, request: Request
) -> OutfitResponse:
    item_rows = (
        db.query(ClothingItem, ClothingCategory.CategoryName)
        .join(
            outfit_items,
            outfit_items.c.ItemId == ClothingItem.ItemId,
        )
        .join(
            ClothingCategory,
            ClothingCategory.CategoryId == ClothingItem.CategoryId,
        )
        .filter(
            outfit_items.c.OutfitId == outfit.OutfitId,
            ClothingItem.UserId == outfit.UserId,
        )
        .order_by(ClothingItem.ItemId)
        .all()
    )
    items = [
        _item_response(db, item, category_name, request)
        for item, category_name in item_rows
    ]
    occasion_rows = db.execute(
        select(outfit_occasions.c.Occasion)
        .where(outfit_occasions.c.OutfitId == outfit.OutfitId)
        .order_by(outfit_occasions.c.Occasion)
    ).scalars().all()
    occasions = list(occasion_rows) or (
        [outfit.Occasion] if outfit.Occasion else []
    )
    return OutfitResponse(
        OutfitId=outfit.OutfitId,
        UserId=outfit.UserId,
        OutfitName=outfit.OutfitName,
        Occasion=", ".join(occasions),
        Occasions=occasions,
        Description=outfit.Description,
        IsFavorite=outfit.IsFavorite,
        CreatedAt=outfit.CreatedAt,
        Items=items,
        PieceCount=len(items),
    )


def _commit_or_raise(db: Session, operation: str) -> None:
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        logger.info("Outfit operation conflicted with an existing relation")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The outfit could not be saved because its data changed.",
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not %s outfit data", operation)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The outfit could not be saved. Please try again.",
        ) from exc


def _set_occasions(
    db: Session, outfit_id: int, occasions: list[str]
) -> list[str]:
    existing_values = db.execute(
        select(outfit_occasions.c.Occasion).where(
            outfit_occasions.c.OutfitId == outfit_id
        )
    ).scalars().all()
    legacy_values = [
        value for value in existing_values if value not in KNOWN_OCCASIONS
    ]
    stored_values = list(dict.fromkeys([*occasions, *legacy_values]))
    if not stored_values:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Choose at least one occasion for this outfit.",
        )
    db.execute(
        delete(outfit_occasions).where(
            outfit_occasions.c.OutfitId == outfit_id
        )
    )
    db.execute(
        insert(outfit_occasions),
        [
            {"OutfitId": outfit_id, "Occasion": occasion}
            for occasion in stored_values
        ],
    )
    return stored_values


@router.get("/", response_model=list[OutfitResponse])
def get_outfits(
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> list[OutfitResponse]:
    outfits = (
        db.query(Outfit)
        .filter(Outfit.UserId == current_user.UserId)
        .order_by(Outfit.CreatedAt.desc(), Outfit.OutfitId.desc())
        .all()
    )
    return [_outfit_response(db, outfit, request) for outfit in outfits]


@router.post(
    "/compatibility",
    response_model=OutfitCompatibilityResponse,
)
def predict_outfit_compatibility(
    payload: OutfitCompatibilityRequest,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> OutfitCompatibilityResponse:
    items = _owned_items(db, payload.item_ids, current_user.UserId)

    image_paths: list[Path] = []
    cutout_paths: list[Path | None] = []
    category_names: list[str] = []
    item_ids: list[int] = []
    item_labels: list[str] = []
    for item in items:
        category_name = (
            db.query(ClothingCategory.CategoryName)
            .filter(ClothingCategory.CategoryId == item.CategoryId)
            .scalar()
        )
        if category_name is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Clothing item {item.ItemId} has no category.",
            )
        category_names.append(category_name)
        item_ids.append(item.ItemId)
        item_name = getattr(item, "ItemName", None)
        item_labels.append(
            f"{item_name} ({category_name})" if item_name else category_name
        )

        if not item.ImagePath:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Clothing item {item.ItemId} has no uploaded image.",
            )
        filename = item.ImagePath.rsplit("/", maxsplit=1)[-1]
        image_path = UPLOAD_DIRECTORY / filename
        if not image_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"The uploaded image for item {item.ItemId} is unavailable.",
            )
        image_paths.append(image_path)
        source_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
        cached_cutout = CUTOUT_DIRECTORY / f"{item.ItemId}-{source_hash}.png"
        cutout_paths.append(cached_cutout if cached_cutout.is_file() else None)

    try:
        from inference.category_inference import CategoryInferenceError
        from inference.clip_inference import ClipInferenceError
        from inference.color_inference import ColorInferenceError
        from inference.outfit_service import predict_uploaded_outfit
        from inference.predictor import PredictionError

        result = predict_uploaded_outfit(
            image_paths,
            category_names,
            cutout_paths=cutout_paths,
            item_ids=item_ids,
            item_labels=item_labels,
        )
    except (CategoryInferenceError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (ClipInferenceError, ColorInferenceError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except PredictionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return OutfitCompatibilityResponse(**result)


@router.get("/{outfit_id}", response_model=OutfitResponse)
def get_outfit(
    outfit_id: int,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> OutfitResponse:
    return _outfit_response(
        db,
        _outfit_or_404(db, outfit_id, current_user.UserId),
        request,
    )


@router.post(
    "/",
    response_model=OutfitResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_outfit(
    payload: OutfitWriteRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> OutfitResponse:
    if not payload.occasions:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Choose at least one occasion for this outfit.",
        )
    _owned_items(db, payload.item_ids, current_user.UserId)
    outfit = Outfit(
        UserId=current_user.UserId,
        OutfitName=payload.outfit_name,
        Occasion=", ".join(payload.occasions),
        Description=payload.description,
        IsFavorite=payload.is_favorite,
    )
    try:
        db.add(outfit)
        db.flush()
        _set_occasions(db, outfit.OutfitId, payload.occasions)
        db.execute(
            insert(outfit_items),
            [
                {"OutfitId": outfit.OutfitId, "ItemId": item_id}
                for item_id in payload.item_ids
            ],
        )
        db.commit()
        db.refresh(outfit)
    except IntegrityError as exc:
        db.rollback()
        logger.info("Outfit creation conflicted with an existing relation")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The outfit could not be saved because its data changed.",
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not create outfit")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The outfit could not be saved. Please try again.",
        ) from exc
    return _outfit_response(db, outfit, request)


@router.put("/{outfit_id}", response_model=OutfitResponse)
def update_outfit(
    outfit_id: int,
    payload: OutfitWriteRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> OutfitResponse:
    outfit = _outfit_or_404(db, outfit_id, current_user.UserId)
    _owned_items(db, payload.item_ids, current_user.UserId)
    outfit.OutfitName = payload.outfit_name
    outfit.Description = payload.description
    outfit.IsFavorite = payload.is_favorite
    try:
        saved_occasions = _set_occasions(
            db, outfit.OutfitId, payload.occasions
        )
        outfit.Occasion = ", ".join(saved_occasions)
        db.execute(
            delete(outfit_items).where(outfit_items.c.OutfitId == outfit.OutfitId)
        )
        db.execute(
            insert(outfit_items),
            [
                {"OutfitId": outfit.OutfitId, "ItemId": item_id}
                for item_id in payload.item_ids
            ],
        )
        db.commit()
        db.refresh(outfit)
    except IntegrityError as exc:
        db.rollback()
        logger.info("Outfit update conflicted with an existing relation")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The outfit could not be saved because its data changed.",
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not update outfit")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The outfit could not be saved. Please try again.",
        ) from exc
    return _outfit_response(db, outfit, request)


@router.delete("/{outfit_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_outfit(
    outfit_id: int,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> None:
    outfit = _outfit_or_404(db, outfit_id, current_user.UserId)
    try:
        db.execute(
            delete(outfit_occasions).where(
                outfit_occasions.c.OutfitId == outfit.OutfitId
            )
        )
        db.execute(
            delete(outfit_items).where(outfit_items.c.OutfitId == outfit.OutfitId)
        )
        db.delete(outfit)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        logger.info("Outfit deletion conflicted with an existing relation")
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The outfit could not be deleted because it is in use.",
        ) from exc
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not delete outfit")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The outfit could not be deleted. Please try again.",
        ) from exc


@router.patch("/{outfit_id}/favorite", response_model=OutfitResponse)
def update_outfit_favorite(
    outfit_id: int,
    payload: OutfitFavoriteRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> OutfitResponse:
    outfit = _outfit_or_404(db, outfit_id, current_user.UserId)
    outfit.IsFavorite = payload.is_favorite
    _commit_or_raise(db, "update favourite")
    db.refresh(outfit)
    return _outfit_response(db, outfit, request)
