"""Dedicated Mannequin Virtual Try-On API routes (/outfits/mannequin-tryon).

Preserves existing /outfits/styled-look (Board flat-lay preview), /outfits/*,
LightGBM compatibility, wardrobe, and authentication untouched.
"""
from __future__ import annotations

import hashlib
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from models.clothing import ClothingCategory, ClothingItem
from models.user import User
from schemas.mannequin_vton import (
    MannequinTryOnJobResponse,
    MannequinTryOnRequest,
    MannequinVtonServiceStatusResponse,
)
from security import get_current_user, get_db
from services import mannequin_vton as vton_service

router = APIRouter(prefix="/outfits/mannequin-tryon", tags=["Mannequin Try-On"])


def _image_url_builder(request: Request):
    def _build(filename: str) -> str:
        return str(request.url_for("get_mannequin_tryon_image", filename=filename))

    return _build


@router.get("/status", response_model=MannequinVtonServiceStatusResponse)
def get_mannequin_tryon_status(
    current_user: Annotated[User, Depends(get_current_user)],
) -> MannequinVtonServiceStatusResponse:
    _ = current_user
    configured, reachable = vton_service.check_worker_health()
    return MannequinVtonServiceStatusResponse(
        worker_configured=configured,
        worker_reachable=reachable,
        available_mannequins=vton_service.available_mannequins(),
        supported_roles=list(vton_service.SUPPORTED_ROLES),
        excluded_categories_note=vton_service.EXCLUDED_CATEGORIES_NOTE,
    )


@router.post("", response_model=MannequinTryOnJobResponse)
def create_mannequin_tryon(
    payload: MannequinTryOnRequest,
    request: Request,
    response: Response,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> MannequinTryOnJobResponse:
    unique_ids = list(dict.fromkeys(payload.item_ids))
    rows = (
        db.query(ClothingItem, ClothingCategory.CategoryName)
        .join(ClothingCategory, ClothingCategory.CategoryId == ClothingItem.CategoryId)
        .filter(
            ClothingItem.UserId == current_user.UserId,
            ClothingItem.ItemId.in_(unique_ids),
        )
        .all()
    )
    if len(rows) != len(unique_ids):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="One or more selected wardrobe items were not found.",
        )

    # Preserve caller selection order while building verified local image records
    row_by_id = {item.ItemId: (item, cat_name) for item, cat_name in rows}
    records: list[vton_service.OutfitGarmentRecord] = []
    for item_id in unique_ids:
        item, cat_name = row_by_id[item_id]
        if not item.ImagePath:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Every selected item needs a photo in your wardrobe.",
            )
        filename = item.ImagePath.rsplit("/", maxsplit=1)[-1]
        img_path = vton_service.UPLOAD_DIRECTORY / filename
        if not img_path.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="A wardrobe photo for one of the selected items is missing.",
            )
        digest = hashlib.sha256(img_path.read_bytes()).hexdigest()
        records.append(
            vton_service.OutfitGarmentRecord(
                item_id=item.ItemId,
                item_name=(item.ItemName or cat_name or "Garment").strip(),
                category_name=cat_name,
                model_label=item.ModelLabel,
                image_path=img_path,
                image_sha256=digest,
            )
        )

    # 1. Validate & plan core apparel vs excluded accessories
    steps_with_records, excluded_items = vton_service.plan_vton_garments(records)
    if not steps_with_records:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Select at least one core apparel item (top, trousers/skirt, dress, sweater, or jacket) "
                "for Mannequin try-on. Shoes, scarves, bags, and accessories are shown in Board view."
            ),
        )

    # 2. Resolve gender (explicit override, or inferred from garment categories/labels)
    resolved_gender, gender_source, gender_message = vton_service.infer_outfit_gender(
        records, explicit_gender=payload.gender
    )
    if resolved_gender is None:
        return MannequinTryOnJobResponse(
            status="needs_gender_selection",
            cached=False,
            mannequin_gender=None,
            gender_source="needs_selection",
            gender_message=gender_message,
            pipeline_steps=[s for s, _ in steps_with_records],
            included_item_ids=[s.item_id for s, _ in steps_with_records],
            excluded_items=excluded_items,
            progress_step=0,
            progress_total=len(steps_with_records),
            progress_message="Select Female or Male mannequin to continue.",
        )

    # 3. Never substitute female mannequin for male outfit or vice versa
    if vton_service.get_mannequin_path(resolved_gender) is None:
        return MannequinTryOnJobResponse(
            status="male_mannequin_unavailable" if resolved_gender == "male" else "unavailable",
            cached=False,
            mannequin_gender=resolved_gender,
            gender_source=gender_source,
            pipeline_steps=[s for s, _ in steps_with_records],
            included_item_ids=[s.item_id for s, _ in steps_with_records],
            excluded_items=excluded_items,
            progress_step=0,
            progress_total=len(steps_with_records),
            progress_message="Male mannequin is not yet available.",
            error=(
                "Male mannequin try-on is not enabled yet. A validated fixed male mannequin "
                "must be added before rendering male outfits. Use Board view in the meantime."
                if resolved_gender == "male"
                else "The requested mannequin asset is unavailable."
            ),
        )

    # 4. Submit / deduplicate / return cached job
    result = vton_service.submit_mannequin_tryon_job(
        user_id=current_user.UserId,
        mannequin_gender=resolved_gender,
        gender_source=gender_source,
        steps_with_records=steps_with_records,
        excluded_items=excluded_items,
        num_timesteps=payload.num_timesteps,
        image_url_builder=_image_url_builder(request),
    )
    if result.status in ("queued", "running"):
        response.status_code = status.HTTP_202_ACCEPTED
    return result


@router.get("/jobs/{job_id}", response_model=MannequinTryOnJobResponse)
def get_mannequin_tryon_job(
    job_id: str,
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
) -> MannequinTryOnJobResponse:
    job = vton_service.load_user_job(
        job_id=job_id,
        user_id=current_user.UserId,
        image_url_builder=_image_url_builder(request),
    )
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Mannequin try-on job not found.",
        )
    return job


@router.get("/images/{filename}", name="get_mannequin_tryon_image")
def get_mannequin_tryon_image(
    filename: str,
    current_user: Annotated[User, Depends(get_current_user)],
) -> FileResponse:
    if (
        not filename.startswith(f"{current_user.UserId}-")
        or "/" in filename
        or "\\" in filename
        or ".." in filename
    ):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")
    path = vton_service.VTON_IMAGES_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")
    return FileResponse(
        path,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=31536000"},
    )
