"""Per-user taste learning with reinforcement learning (contextual bandit).

Every user gets a small Bayesian linear model of their taste. Each outfit is
turned into a feature vector (style, formality, pattern, colour, number of
pieces, the occasion, and a compact projection of its CLIP look). Feedback is
the reward signal:

    like +1, dislike -1, saved outfit +0.8, favourite +1,
    good for occasion +0.6, not for occasion -0.6
(removing a single piece is an item-level dislike, handled separately, so it
does not change the user's taste for whole outfits)

Ranking uses Thompson sampling: each request draws one plausible taste vector
from the user's posterior and adds its score to the outfit's rank. While the
model is unsure it explores (varied suggestions); as evidence builds up it
exploits what the user likes. Old evidence slowly fades (DECAY) so the model
follows a user whose taste changes.

Pure numpy, no training job and no GPU: an update is a rank-one matrix update
that takes microseconds.
"""
from __future__ import annotations

import colorsys
import json
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

FEATURE_VERSION = 1
PROJECTION_DIM = 16
PRIOR_PRECISION = 1.0      # ridge prior: starts at "no opinion"
NOISE_SCALE = 0.35         # posterior sampling width (exploration)
DECAY = 0.985              # per update; ~ the last 60-70 signals dominate
MAX_BONUS = 0.35           # largest rank change taste can make
WARMUP_UPDATES = 8         # full influence after this many signals

REWARDS = {
    "like": 1.0,
    "dislike": -1.0,
    "outfit_saved": 0.8,
    "outfit_favorited": 1.0,
    "outfit_unfavorited": -0.3,
    "good_for_occasion": 0.6,
    "not_for_occasion": -0.6,
}

STYLES = ("western", "desi", "fusion")
OCCASION_GROUPS = ("casual", "formal", "festive", "party")
FEATURE_NAMES = (
    ["bias"]
    + [f"style_{name}" for name in STYLES]
    + ["pieces_2", "pieces_3", "pieces_4"]
    + ["formality_mean", "formality_spread", "busy_mean", "busy_max"]
    + ["neutral_share", "hue_variety", "lightness", "saturation"]
    + [f"occasion_{name}" for name in OCCASION_GROUPS]
    + ["formality_x_dressy_occasion", "formality_x_casual_occasion"]
    + [f"look_{index}" for index in range(PROJECTION_DIM)]
)
DIM = len(FEATURE_NAMES)

_PROJECTIONS: dict[int, np.ndarray] = {}


def _projection(embedding_dim: int) -> np.ndarray:
    """Fixed random projection of the CLIP look (same for every user/run)."""
    if embedding_dim not in _PROJECTIONS:
        rng = np.random.default_rng(20261208 + embedding_dim)
        _PROJECTIONS[embedding_dim] = rng.normal(
            size=(embedding_dim, PROJECTION_DIM)
        ).astype(np.float32) * np.sqrt(embedding_dim / PROJECTION_DIM) / np.sqrt(embedding_dim)
    return _PROJECTIONS[embedding_dim]


def _hex_to_hls(value: str | None) -> tuple[float, float, float] | None:
    text = (value or "").strip().lstrip("#")
    if len(text) != 6:
        return None
    try:
        red, green, blue = (int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return None
    return colorsys.rgb_to_hls(red, green, blue)


def occasion_group(occasion: str | None) -> str | None:
    """casual / formal / festive / party, or None (same words as the recommender)."""
    if not occasion:
        return None
    try:
        from inference.recommendation import _occasion_group

        group = _occasion_group(occasion)
    except Exception:  # keep this module usable on its own
        group = None
        text = occasion.lower()
        for name, words in (
            ("festive", ("wedding", "eid", "mehndi", "festive", "nikah", "walima")),
            ("party", ("party", "event", "concert")),
            ("formal", ("formal", "work", "office", "interview")),
            ("casual", ("casual", "everyday", "college", "university", "gym")),
        ):
            if any(word in text for word in words):
                group = name
                break
    return group if group in OCCASION_GROUPS else None


def outfit_features(
    combo: Sequence,
    style: str | None = None,
    occasion: str | None = None,
) -> np.ndarray:
    """Feature vector for one outfit (a sequence of WardrobeItem-like objects)."""
    x = np.zeros(DIM, dtype=np.float64)
    x[0] = 1.0
    style_name = (style or "").strip().lower()
    if style_name in STYLES:
        x[1 + STYLES.index(style_name)] = 1.0
    pieces = len(combo)
    if 2 <= pieces <= 4:
        x[4 + pieces - 2] = 1.0

    formality = np.array([float(getattr(item, "formality", 0) or 0) for item in combo]) / 3.0
    busy = np.array([float(getattr(item, "busy", 0) or 0) for item in combo])
    if formality.size:
        x[7] = formality.mean()
        x[8] = formality.max() - formality.min()
    if busy.size:
        x[9] = busy.mean()
        x[10] = busy.max()

    colours = [_hex_to_hls(getattr(item, "color_hex", None)) for item in combo]
    colours = [colour for colour in colours if colour is not None]
    if colours:
        neutral = [s < 0.18 or l < 0.12 or l > 0.92 for _, l, s in colours]
        hues = {int(h * 6) % 6 for (h, l, s), is_neutral in zip(colours, neutral) if not is_neutral}
        x[11] = float(np.mean(neutral))
        x[12] = len(hues) / 4.0
        x[13] = float(np.mean([l for _, l, _ in colours]))
        x[14] = float(np.mean([s for _, _, s in colours]))

    group = occasion_group(occasion)
    if group is not None:
        x[15 + OCCASION_GROUPS.index(group)] = 1.0
        if group in ("formal", "festive", "party"):
            x[19] = x[7]
        else:
            x[20] = x[7]

    embeddings = [getattr(item, "embedding", None) for item in combo]
    embeddings = [np.asarray(e, dtype=np.float32) for e in embeddings if e is not None]
    if embeddings and len({e.shape for e in embeddings}) == 1 and embeddings[0].ndim == 1:
        mean = np.mean(embeddings, axis=0)
        norm = float(np.linalg.norm(mean))
        if norm > 0:
            x[21:] = (mean / norm) @ _projection(mean.shape[0])
    return x


@dataclass
class TasteModel:
    """Bayesian linear regression posterior: precision A and vector b."""

    A: np.ndarray = field(default_factory=lambda: np.eye(DIM) * PRIOR_PRECISION)
    b: np.ndarray = field(default_factory=lambda: np.zeros(DIM))
    updates: int = 0

    # ----- learning -------------------------------------------------------
    def update(self, x: np.ndarray, reward: float) -> None:
        prior = np.eye(DIM) * PRIOR_PRECISION
        self.A = DECAY * self.A + (1.0 - DECAY) * prior + np.outer(x, x)
        self.b = DECAY * self.b + float(reward) * x
        self.updates += 1

    # ----- acting ---------------------------------------------------------
    def mean(self) -> np.ndarray:
        return np.linalg.solve(self.A, self.b)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """One Thompson sample of the user's taste weights."""
        rng = rng or np.random.default_rng()
        mean = self.mean()
        try:
            covariance = np.linalg.inv(self.A)
            chol = np.linalg.cholesky((covariance + covariance.T) / 2.0)
        except np.linalg.LinAlgError:
            return mean
        return mean + NOISE_SCALE * chol @ rng.standard_normal(DIM)

    def influence(self) -> float:
        return MAX_BONUS * min(1.0, self.updates / WARMUP_UPDATES)

    def scorer(
        self, rng: np.random.Generator | None = None, explore: bool = True
    ) -> Callable[[Sequence, str | None, str | None], float]:
        """A function that rates an outfit for this user (one draw per request)."""
        weights = self.sample(rng) if explore else self.mean()
        influence = self.influence()

        def score(combo, style=None, occasion=None) -> float:
            if influence <= 0:
                return 0.0
            value = float(weights @ outfit_features(combo, style, occasion))
            return influence * float(np.tanh(value))

        return score

    # ----- storage --------------------------------------------------------
    def to_json(self) -> str:
        return json.dumps({
            "version": FEATURE_VERSION,
            "dim": DIM,
            "A": np.round(self.A, 6).ravel().tolist(),
            "b": np.round(self.b, 6).tolist(),
            "updates": self.updates,
        }, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str | None) -> "TasteModel":
        if not text:
            return cls()
        try:
            data = json.loads(text)
            if data.get("version") != FEATURE_VERSION or data.get("dim") != DIM:
                return cls()  # features changed: start fresh rather than misread
            return cls(
                A=np.asarray(data["A"], dtype=np.float64).reshape(DIM, DIM),
                b=np.asarray(data["b"], dtype=np.float64),
                updates=int(data.get("updates", 0)),
            )
        except (ValueError, KeyError, TypeError):
            return cls()

    def top_signals(self, count: int = 5) -> list[tuple[str, float]]:
        """The strongest learned likes (+) and dislikes (-), for explanations."""
        weights = self.mean()
        order = np.argsort(-np.abs(weights[1:21]))[:count] + 1
        return [(FEATURE_NAMES[i], float(weights[i])) for i in order]
