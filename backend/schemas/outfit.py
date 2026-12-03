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


class OutfitStructuralValidationResponse(BaseModel):
    is_valid: bool
    issues: list[str]
    warnings: list[str]
    resolved_categories: list[str]


class OutfitColorItemAnalysisResponse(BaseModel):
    item_id: int | None = None
    dominant_hex: str
    color_name: str | None = None
    source: Literal["foreground_mask", "raw_image_fallback"]
    warning: str | None = None


class OutfitColorAnalysisResponse(BaseModel):
    foreground_extraction_status: Literal["complete", "partial", "fallback"]
    mean_compatibility_score: float | None = None
    mean_color_distance: float | None = None
    items: list[OutfitColorItemAnalysisResponse]
    warnings: list[str]


class OutfitModelPredictionResponse(BaseModel):
    compatibility_class: int
    raw_compatibility_probability: float
    note: str


class OutfitFinalAssessmentResponse(BaseModel):
    status: Literal["invalid_structure", "compatible", "not_compatible"]
    is_compatible: bool
    label: str
    summary: str
    gated_by_structure: bool


class OutfitCompatibilityResponse(BaseModel):
    compatibility_class: int
    score: float
    final_assessment: OutfitFinalAssessmentResponse | None = None
    structural_validation: OutfitStructuralValidationResponse | None = None
    color_analysis: OutfitColorAnalysisResponse | None = None
    model_prediction: OutfitModelPredictionResponse | None = None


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
