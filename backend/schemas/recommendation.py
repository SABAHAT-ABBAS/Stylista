from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from schemas.clothing import ClothingItemResponse
from schemas.outfit import OutfitOccasion, normalize_occasion_alias


class RecentlyShownOutfit(BaseModel):
    item_ids: list[int] = Field(min_length=1, max_length=10)
    style: str = Field(default="", max_length=40)


class RecommendationRequest(BaseModel):
    season: str = Field(default="all_seasons", max_length=20)
    # Built-in occasions or the user's own (e.g. "Mehndi", "Gym").
    occasion: str | None = Field(default=None, max_length=50)

    @field_validator("occasion")
    @classmethod
    def clean_occasion(cls, value: str | None) -> str | None:
        return normalize_occasion_alias(value)

    max_results: int = Field(default=20, ge=1, le=20)
    piece_counts: list[int] = Field(default_factory=lambda: [2, 3, 4])
    recently_shown: list[RecentlyShownOutfit] = Field(
        default_factory=list, max_length=1000
    )
    variation_seed: int | None = Field(
        default=None, ge=0, le=9_007_199_254_740_991
    )

    @field_validator("piece_counts")
    @classmethod
    def check_piece_counts(cls, value: list[int]) -> list[int]:
        cleaned = sorted(set(value))
        if not cleaned or any(count not in (2, 3, 4) for count in cleaned):
            raise ValueError("piece_counts may only contain 2, 3 and/or 4.")
        return cleaned


class RecommendationEntry(BaseModel):
    item_ids: list[int]
    labels: list[str]
    categories: list[str]
    piece_count: int
    template: str = ""
    style: str = ""
    model_class: int | None
    model_probability: float | None
    rule_score: float = 0.0
    category_key: str = ""
    rank_score: float
    taste_score: float = 0.0
    reasons: list[str]


class RecommendationResponse(BaseModel):
    recommendations: list[RecommendationEntry]
    message: str
    candidates_checked: int
    skipped_item_ids: list[int]
    has_more: bool = False
    occasion: str | None = None
    note: str = (
        "Stylista pairs your pieces by style and occasion. Match scores are estimates."
    )


FeedbackAction = Literal[
    "like", "dislike", "clear", "not_for_occasion", "good_for_occasion",
    "remove_item",
]


class FeedbackRequest(BaseModel):
    item_ids: list[int] = Field(min_length=1, max_length=10)
    liked: bool | None = Field(
        default=None, description="Legacy: true = like, false = dislike, null = clear"
    )
    action: FeedbackAction | None = None
    occasion: str | None = Field(default=None, max_length=50)
    item_id: int | None = Field(default=None, gt=0)
    template: str | None = Field(default=None, max_length=100)
    style: str | None = Field(default=None, max_length=20)

    @field_validator("occasion")
    @classmethod
    def normalize_feedback_occasion(cls, value: str | None) -> str | None:
        return normalize_occasion_alias(value)

    @model_validator(mode="after")
    def resolve_action(self) -> "FeedbackRequest":
        if self.action is None:
            self.action = (
                "clear" if self.liked is None else "like" if self.liked else "dislike"
            )
        if self.action in ("not_for_occasion", "good_for_occasion") and not (
            self.occasion and self.occasion.strip()
        ):
            raise ValueError("Choose the occasion this feedback is about.")
        if self.action == "remove_item" and self.item_id is None:
            raise ValueError("Choose the item to remove from this suggestion.")
        if self.action != "remove_item" and self.item_id is not None:
            raise ValueError("item_id is only valid for item removal feedback.")
        return self


class FeedbackResponse(BaseModel):
    item_ids: list[int]
    liked: bool | None = None
    action: str = ""


class FeedbackStateEntry(BaseModel):
    item_ids: list[int]
    action: Literal["like", "dislike", "not_for_occasion"]
    occasion: str | None = None


class FeedbackStateResponse(BaseModel):
    feedback: list[FeedbackStateEntry]


class InspirationMatch(BaseModel):
    item_id: int
    label: str
    category: str
    similarity: float
    match_type: str


class InspirationGroup(BaseModel):
    category: str
    best_similarity: float
    has_close_match: bool
    matches: list[InspirationMatch]


class InspirationResponse(BaseModel):
    groups: list[InspirationGroup]
    suggested_outfit_item_ids: list[int]
    detected_layering_slots: list[str] = Field(default_factory=list)
    missing_layering_slots: list[str] = Field(default_factory=list)
    message: str = ""
    note: str = (
        "Similarity compares overall look (colour, shape, style); it does not "
        "identify brand, fabric or texture."
    )


class CategorySuggestion(BaseModel):
    category_id: int
    category_name: str
    confidence: float


class CategoryDetectionResponse(BaseModel):
    suggestions: list[CategorySuggestion]
    color_hex: str
    color_name: str | None = None
    item_name: str | None = None
    formality: str | None = None
    needs_review: bool = False
    note: str


class AutoDetection(BaseModel):
    model_label: str
    category_confidence: float
    needs_review: bool
    alternatives: list[CategorySuggestion]
    busy: float
    formality: str


class AutoClothingResponse(BaseModel):
    item: ClothingItemResponse
    detection: AutoDetection


class TasteSummaryResponse(BaseModel):
    signals: int
    learning_progress: float
    likes: list[str]
    dislikes: list[str]
