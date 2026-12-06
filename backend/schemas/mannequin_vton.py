from typing import Literal

from pydantic import BaseModel, Field

MannequinGender = Literal["female", "male"]

MannequinJobStatus = Literal[
    "queued",
    "running",
    "completed",
    "failed",
    "unavailable",
    "needs_gender_selection",
    "male_mannequin_unavailable",
]

GenderSource = Literal["explicit", "inferred", "needs_selection"]


class MannequinTryOnRequest(BaseModel):
    item_ids: list[int] = Field(min_length=1, max_length=20)
    gender: MannequinGender | None = None
    num_timesteps: int = Field(default=30, ge=15, le=40)


class MannequinTryOnStep(BaseModel):
    step: int
    item_id: int
    role: Literal["base_top", "bottoms", "mid_layer", "outerwear", "one_piece"]
    vton_category: Literal["tops", "bottoms", "one-pieces"]
    item_name: str
    category_name: str


class MannequinExcludedItem(BaseModel):
    item_id: int
    item_name: str
    category_name: str
    reason: str


class MannequinTryOnJobResponse(BaseModel):
    job_id: str | None = None
    status: MannequinJobStatus
    cached: bool = False
    mannequin_gender: MannequinGender | None = None
    gender_source: GenderSource = "needs_selection"
    gender_message: str | None = None
    pipeline_steps: list[MannequinTryOnStep] = Field(default_factory=list)
    included_item_ids: list[int] = Field(default_factory=list)
    excluded_items: list[MannequinExcludedItem] = Field(default_factory=list)
    progress_step: int = 0
    progress_total: int = 0
    progress_message: str | None = None
    image_url: str | None = None
    inference_duration_sec: float | None = None
    error: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class MannequinVtonServiceStatusResponse(BaseModel):
    worker_configured: bool
    worker_reachable: bool
    available_mannequins: dict[str, bool]
    supported_roles: list[str]
    excluded_categories_note: str
