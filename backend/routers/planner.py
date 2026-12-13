from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from models.outfit import Outfit
from models.planner import OutfitDateAssignment
from models.user import User
from schemas.planner import DateAssignmentRequest, DateAssignmentResponse
from security import get_current_user, get_db

router = APIRouter(prefix="/planner", tags=["Outfit Planner"])


def _owned_outfit(db: Session, user_id: int, outfit_id: int) -> Outfit:
    outfit = db.query(Outfit).filter(
        Outfit.OutfitId == outfit_id,
        Outfit.UserId == user_id,
    ).first()
    if outfit is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Saved outfit not found.",
        )
    return outfit


@router.get("/dates", response_model=list[DateAssignmentResponse])
def list_date_assignments(
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> list[OutfitDateAssignment]:
    return (
        db.query(OutfitDateAssignment)
        .filter(OutfitDateAssignment.UserId == current_user.UserId)
        .order_by(OutfitDateAssignment.AssignedDate)
        .all()
    )


@router.put("/dates/{assigned_date}", response_model=DateAssignmentResponse)
def assign_date(
    assigned_date: date,
    payload: DateAssignmentRequest,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> OutfitDateAssignment:
    _owned_outfit(db, current_user.UserId, payload.outfit_id)
    assignment = (
        db.query(OutfitDateAssignment)
        .filter(
            OutfitDateAssignment.UserId == current_user.UserId,
            OutfitDateAssignment.AssignedDate == assigned_date,
        )
        .first()
    )
    if assignment:
        assignment.OutfitId = payload.outfit_id
    else:
        assignment = OutfitDateAssignment(
            UserId=current_user.UserId,
            OutfitId=payload.outfit_id,
            AssignedDate=assigned_date,
        )
        db.add(assignment)
    try:
        db.commit()
        db.refresh(assignment)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The date assignment could not be saved.",
        ) from exc
    return assignment


@router.delete(
    "/dates/{assigned_date}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def remove_date_assignment(
    assigned_date: date,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> None:
    assignment = (
        db.query(OutfitDateAssignment)
        .filter(
            OutfitDateAssignment.UserId == current_user.UserId,
            OutfitDateAssignment.AssignedDate == assigned_date,
        )
        .first()
    )
    if assignment:
        db.delete(assignment)
        db.commit()
