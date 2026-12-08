"""Glue between the database and the per-user taste learner (ml/inference/taste_bandit.py).

* record_signal(): turn one piece of feedback into a reward and update the
  user's model (also logged to TasteEvents for offline training later).
* taste_scorer(): the function the recommenders add to each outfit's rank.

Learning is best-effort: if anything goes wrong the user's action still
succeeds and suggestions simply fall back to the existing ranking.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Iterable

from sqlalchemy.orm import Session

from models.clothing import ClothingCategory, ClothingItem
from models.feedback import TasteEvent, UserTasteModel

logger = logging.getLogger(__name__)

ML_DIR = Path(__file__).resolve().parents[1] / "ml"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))


def _load(db: Session, user_id: int):
    from inference.taste_bandit import TasteModel

    row = db.get(UserTasteModel, user_id)
    return row, TasteModel.from_json(row.State if row else None)


def taste_scorer(db: Session, user_id: int, seed: int | None = None):
    """Thompson-sampled taste function for one request, or None if nothing learned yet."""
    try:
        import numpy as np

        _, model = _load(db, user_id)
        if model.updates == 0:
            return None
        if seed is None:  # no refresh seed: stable ranking from the learned taste
            return model.scorer(explore=False)
        # A refresh explores: one Thompson sample per seed (repeatable per seed).
        return model.scorer(np.random.default_rng(seed + user_id))
    except Exception:
        logger.exception("Taste model unavailable for user %s", user_id)
        return None


def record_signal(
    db: Session,
    user_id: int,
    item_ids: Iterable[int],
    action: str,
    *,
    occasion: str | None = None,
    style: str | None = None,
) -> bool:
    """Reward the user's taste model for one outfit. Returns True if it learned."""
    from inference.taste_bandit import REWARDS, outfit_features

    reward = REWARDS.get(action)
    item_ids = sorted({int(i) for i in item_ids})
    if reward is None or len(item_ids) < 2:
        return False
    try:
        rows = (
            db.query(ClothingItem, ClothingCategory.CategoryName)
            .join(ClothingCategory, ClothingCategory.CategoryId == ClothingItem.CategoryId)
            .filter(ClothingItem.UserId == user_id, ClothingItem.ItemId.in_(item_ids))
            .all()
        )
        if len(rows) != len(item_ids):
            return False
        from ml_gate import heavy
        from routers.recommendations import _wardrobe_items

        with heavy():  # features are cached per photo; new photos need CLIP once
            combo, _ = _wardrobe_items(rows)
        if len(combo) < 2:
            return False
        if not style:
            style = _guess_style(combo)

        row, model = _load(db, user_id)
        model.update(outfit_features(combo, style, occasion), reward)
        if row is None:
            row = UserTasteModel(UserId=user_id)
            db.add(row)
        row.State = model.to_json()
        row.Updates = model.updates
        db.add(TasteEvent(
            UserId=user_id,
            ItemKey=",".join(map(str, item_ids))[:400],
            Action=action[:30],
            Reward=float(reward),
            Occasion=(occasion or None) and occasion[:50],
            Style=(style or None) and style[:20],
        ))
        db.commit()
        return True
    except Exception:
        db.rollback()
        logger.exception("Could not update taste model for user %s", user_id)
        return False


def _guess_style(combo) -> str | None:
    try:
        from inference.outfit_generator import score_combo_rules

        return score_combo_rules(combo)[2]
    except Exception:
        return None


def reset(db: Session, user_id: int) -> None:
    db.query(UserTasteModel).filter(UserTasteModel.UserId == user_id).delete()
    db.query(TasteEvent).filter(TasteEvent.UserId == user_id).delete()


def summary(db: Session, user_id: int) -> dict:
    """What Stylista has learned, in plain words, for the app."""
    from inference.taste_bandit import WARMUP_UPDATES

    _, model = _load(db, user_id)
    words = {
        "style_western": "Western looks", "style_desi": "Desi looks",
        "style_fusion": "fusion looks", "pieces_2": "simple two-piece outfits",
        "pieces_3": "three-piece outfits", "pieces_4": "fully layered outfits",
        "formality_mean": "dressier pieces", "formality_spread": "mixing casual and dressy",
        "busy_mean": "prints and patterns", "busy_max": "one bold printed piece",
        "neutral_share": "neutral colours", "hue_variety": "colourful mixes",
        "lightness": "light shades", "saturation": "bright, saturated colours",
        "formality_x_dressy_occasion": "dressing up for events",
        "formality_x_casual_occasion": "dressy pieces even on casual days",
    }
    likes, dislikes = [], []
    if model.updates:
        for name, weight in model.top_signals(8):
            label = words.get(name)
            if not label or abs(weight) < 0.08:
                continue
            (likes if weight > 0 else dislikes).append(label)
    return {
        "signals": model.updates,
        "learning_progress": round(min(1.0, model.updates / WARMUP_UPDATES), 2),
        "likes": likes[:3],
        "dislikes": dislikes[:3],
    }
