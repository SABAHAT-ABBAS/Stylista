from datetime import datetime

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ClothingCategoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    CategoryId: int
    CategoryName: str


class ClothingItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    ItemId: int
    CategoryId: int
    CategoryName: str
    ItemName: str | None
    Color: str | None
    Style: str | None
    ImagePath: str | None
    ImageUrl: str | None
    CreatedAt: datetime | None
    IsFavorite: bool
    Season: str = "all_seasons"
    IsInLaundry: bool = False


class SeasonSuggestionRequest(BaseModel):
    category_id: int | None = Field(default=None, gt=0)
    item_name: str | None = Field(default=None, max_length=100)
    color: str | None = Field(default=None, max_length=50)
    style: str | None = Field(default=None, max_length=50)


class SeasonSuggestionResponse(BaseModel):
    season: Literal["summer", "winter", "all_seasons"]
    reason: str
    needs_confirmation: bool


class FavoriteStatusRequest(BaseModel):
    isFavorite: bool


class LaundryStatusRequest(BaseModel):
    isInLaundry: bool


class BulkClothingDeleteRequest(BaseModel):
    item_ids: list[int] = Field(min_length=1, max_length=100)


class BulkClothingDeleteFailure(BaseModel):
    item_id: int
    reason: str


class BulkClothingDeleteResponse(BaseModel):
    deleted_item_ids: list[int]
    failed_items: list[BulkClothingDeleteFailure]