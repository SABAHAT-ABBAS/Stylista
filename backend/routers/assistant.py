"""Ask Stylista: describe where you're going and what you'd like to wear (typed
or spoken, English / Urdu / Hindi), get outfits from your own wardrobe.
Everything runs locally and free (keyword understanding + the recommender +
Whisper speech-to-text)."""
from __future__ import annotations

import logging
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from ml_gate import run_heavy
from models.user import User
from routers.recommendations import (
    _available_user_items,
    _feedback_profile,
    _ml_unavailable,
    _user_items,
    _wardrobe_items,
)
from schemas.recommendation import RecommendationEntry
from security import get_current_user, get_db
from ml_gate import gated
from services.season import item_is_eligible, parse_season, shortage_message

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/assistant", tags=["Ask Stylista"])

MAX_AUDIO_BYTES = 10 * 1024 * 1024  # ~10 minutes of compressed speech
WHISPER_MODEL = "base"  # multilingual, ~145 MB, fast on a laptop CPU


class StyleAskRequest(BaseModel):
    text: str = Field(min_length=2, max_length=500)
    season: str = Field(default="all_seasons", max_length=20)

    @field_validator("text")
    @classmethod
    def clean(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < 2:
            raise ValueError("Tell Stylista where you're going or what you'd like to wear.")
        return cleaned


class StyleAskResponse(BaseModel):
    reply: str
    understood: list[str]
    occasion: str | None
    recommendations: list[RecommendationEntry]


class TranscriptResponse(BaseModel):
    text: str
    language: str | None = None


@router.post("/style", response_model=StyleAskResponse)
@gated
def ask_stylist(
    payload: StyleAskRequest,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(get_current_user)],
) -> StyleAskResponse:
    from inference.stylist_assistant import build_reply, missing_pieces, parse_request, rerank

    request = parse_request(payload.text)
    all_rows = _user_items(db, current_user.UserId)
    if not all_rows:
        return StyleAskResponse(
            reply="Your wardrobe is empty. Add some clothes first and I'll style them for you.",
            understood=request.chips(),
            occasion=request.occasion,
            recommendations=[],
        )
    rows = _available_user_items(all_rows)
    if not rows:
        return StyleAskResponse(
            reply="All wardrobe items are currently In Laundry. Mark items Available to get outfit recommendations.",
            understood=request.chips(),
            occasion=request.occasion,
            recommendations=[],
        )
    try:
        season = parse_season(payload.season)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    eligible_rows = [
        row for row in rows
        if item_is_eligible(getattr(row[0], "Season", None), season)
    ]
    if not eligible_rows:
        return StyleAskResponse(
            reply=shortage_message(season, 0),
            understood=request.chips(),
            occasion=request.occasion,
            recommendations=[],
        )
    try:
        from inference.clip_inference import ClipInferenceError, extract_text_embeddings
        from inference.color_inference import ColorInferenceError
        from inference.predictor import PredictionError, predict
        from inference.recommendation import recommend_outfits

        items, _ = _wardrobe_items(eligible_rows)
        result = recommend_outfits(
            items,
            predict,
            occasion=request.occasion,
            feedback=_feedback_profile(db, current_user.UserId, items),
            text_embedder=extract_text_embeddings,
            max_results=20,
            strict_occasion=False,
        )
    except (ClipInferenceError, ColorInferenceError, PredictionError) as exc:
        raise _ml_unavailable(exc) from exc
    by_id = {item.item_id: item for item in items}
    missing = missing_pieces(request, items)
    picked = rerank(result["recommendations"], by_id, request, limit=5)
    return StyleAskResponse(
        reply=build_reply(request, len(picked), missing),
        understood=request.chips(),
        occasion=request.occasion,
        recommendations=[RecommendationEntry(**entry) for entry in picked],
    )


@lru_cache(maxsize=1)
def _whisper():
    from faster_whisper import WhisperModel

    return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")


def _transcribe(path: Path) -> tuple[str, str | None]:
    model = _whisper()
    # "translate" gives English text whether the user spoke English, Urdu,
    # Hindi or a mix, which is what the request parser understands best.
    segments, info = model.transcribe(str(path), task="translate", vad_filter=True, beam_size=1)
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return text, getattr(info, "language", None)


@router.post("/transcribe", response_model=TranscriptResponse)
async def transcribe_speech(
    current_user: Annotated[User, Depends(get_current_user)],
    audio: Annotated[UploadFile, File()],
) -> TranscriptResponse:
    content = await audio.read(MAX_AUDIO_BYTES + 1)
    if not content:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The recording is empty. Try again.")
    if len(content) > MAX_AUDIO_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "The recording is too long.")
    suffix = Path(audio.filename or "speech.m4a").suffix or ".m4a"
    handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    handle.write(content)
    handle.close()
    path = Path(handle.name)
    try:
        text, language = await run_heavy(_transcribe, path)
    except ImportError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Voice input isn't installed yet. Close the backend window and run START.bat again.",
        ) from exc
    except Exception as exc:
        logger.exception("Speech-to-text failed")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Couldn't understand the recording. Try again, or type your request.",
        ) from exc
    finally:
        path.unlink(missing_ok=True)
    if not text:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "I didn't catch that. Try speaking a bit closer."
        )
    return TranscriptResponse(text=text, language=language)
