from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from schemas.clothing import ClothingItemResponse


OutfitOccasion = Literal[
    "Casual",
    "University",
    "Office",
    "Formal",
    "Party",
    "Wedding",
    "Daily Wear",
    "Festive",
    "Travel",
    "Other",
]


class OutfitWriteRequest(BaseModel):
    outfit_name: str = Field(min_length=1, max_length=100)
    occasions: list[OutfitOccasion] = Field(default_factory=list, max_length=10)
    occasion: OutfitOccasion | None = None
    description: str | None = Field(default=None, max_length=500)
    is_favorite: bool = False
    item_ids: list[int] = Field(min_length=1, max_length=100)

    @model_validator(mode="before")
    @classmethod
    def support_legacy_occasion(cls, value: object) -> object:
        if isinstance(value, dict) and not value.get("occasions"):
            legacy_occasion = value.get("occasion")
            if legacy_occasion:
                value = {**value, "occasions": [legacy_occasion]}
        return value

    @field_validator("outfit_name")
    @classmethod
    def trim_outfit_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Outfit name is required.")
        return cleaned

    @field_validator("occasions")
    @classmethod
    def validate_occasions(
        cls, value: list[OutfitOccasion]
    ) -> list[OutfitOccasion]:
        if len(set(value)) != len(value):
            raise ValueError("Each occasion can only be selected once.")
        return value

    @field_validator("description")
    @classmethod
    def trim_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class OutfitFavoriteRequest(BaseModel):
    is_favorite: bool


class OutfitCompatibilityRequest(BaseModel):
    item_ids: list[int] = Field(min_length=2, max_length=100)


class OutfitCompatibilityResponse(BaseModel):
    compatibility_class: int
    score: float


class OutfitResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    OutfitId: int
    UserId: int
    OutfitName: str | None
    Occasion: str
    Occasions: list[str]
    Description: str | None
    IsFavorite: bool
    CreatedAt: datetime | None
    Items: list[ClothingItemResponse]
    PieceCount: int
