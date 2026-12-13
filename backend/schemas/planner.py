from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field


class DateAssignmentRequest(BaseModel):
    outfit_id: int = Field(gt=0)


class DateAssignmentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    AssignmentId: int
    UserId: int
    OutfitId: int
    AssignedDate: date
    CreatedAt: datetime | None = None
    UpdatedAt: datetime | None = None
