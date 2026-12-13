"""Season eligibility and rule-based season suggestions.

Seasons are stored on each clothing item (`summer`, `winter`, `all_seasons`).
Suggestions use fabric, material, thickness and garment attributes — never
category alone — so kurtis and jackets are not assumed seasonal.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, Sequence

SEASONS = ("summer", "winter", "all_seasons")
DEFAULT_SEASON = "all_seasons"

# Strong fabric / material / construction cues. Category names are not listed
# here on purpose (kurti, jacket, outerwear, dress, etc.).
_SUMMER_FABRIC = (
    "cotton lawn", "lawn", "linen", "chiffon", "georgette", "organza", "voile",
    "seersucker", "cambric", "muslin", "gauze", "rayon", "viscose", "tencel",
    "silk", "satin", "crepe",
)
_SUMMER_WEIGHT = (
    "lightweight", "light weight", "light-weight", "thin", "sheer",
    "breathable", "airy", "unlined", "summer", "hot weather", "tropical",
)
_SUMMER_GARMENT = (
    "shorts", "short", "sandals", "sandal", "flip flop", "flipflop",
    "slippers", "slides", "tank top", "tank", "camisole", "cami",
    "sleeveless", "capri", "bermuda",
)
_WINTER_FABRIC = (
    "wool", "woolen", "woollen", "cashmere", "fleece", "pashmina", "tweed",
    "flannel", "velvet", "corduroy", "khaddar", "karandi", "felt", "shearling",
    "faux fur", "fur", "down",
)
_WINTER_WEIGHT = (
    "heavyweight", "heavy weight", "heavy-weight", "thick", "quilted",
    "padded", "insulated", "lined", "thermal", "winter", "cold weather",
)
_WINTER_GARMENT = (
    "puffer", "parka", "overcoat", "duffle", "duffel", "anorak",
    "sweater", "jumper", "hoodie", "sweatshirt", "cardigan", "knitwear",
    "boots", "boot", "beanie", "gloves", "muffler", "shawl",
)
# Everyday materials that are usually wearable year-round.
_ALL_SEASON_FABRIC = (
    "denim", "jeans", "chambray", "jersey", "cotton", "poplin", "twill",
    "polyester", "nylon",
)


@dataclass(frozen=True)
class SeasonSuggestion:
    season: str
    reason: str
    needs_confirmation: bool
    evidence: tuple[str, ...]


def normalize_season(value: str | None, default: str = DEFAULT_SEASON) -> str:
    cleaned = (value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "all": DEFAULT_SEASON,
        "allseason": DEFAULT_SEASON,
        "all_season": DEFAULT_SEASON,
        "year_round": DEFAULT_SEASON,
        "yearround": DEFAULT_SEASON,
        "any": DEFAULT_SEASON,
    }
    cleaned = aliases.get(cleaned, cleaned)
    return cleaned if cleaned in SEASONS else default


def parse_season(value: str | None, *, required: bool = False) -> str:
    if value is None or not str(value).strip():
        if required:
            raise ValueError("Choose summer, winter, or all seasons.")
        return DEFAULT_SEASON
    season = normalize_season(value, default="")
    if season not in SEASONS:
        raise ValueError("Season must be summer, winter, or all_seasons.")
    return season


def item_is_eligible(item_season: str | None, target_season: str | None) -> bool:
    """Whether a stored item may be used for the requested planning season."""
    target = normalize_season(target_season)
    item = normalize_season(item_season)
    if target == DEFAULT_SEASON:
        return True
    return item in (target, DEFAULT_SEASON)


def filter_ids_for_season(
    items: Sequence[object],
    target_season: str | None,
    *,
    id_attr: str = "item_id",
    season_attr: str = "season",
) -> tuple[list[object], list[int]]:
    eligible: list[object] = []
    excluded: list[int] = []
    for item in items:
        item_id = int(getattr(item, id_attr))
        if item_is_eligible(getattr(item, season_attr, None), target_season):
            eligible.append(item)
        else:
            excluded.append(item_id)
    return eligible, excluded


def shortage_message(target_season: str | None, eligible_count: int) -> str:
    season = normalize_season(target_season)
    label = {
        "summer": "summer",
        "winter": "winter",
        "all_seasons": "your wardrobe",
    }[season]
    if eligible_count == 0:
        return (
            f"There are not enough {label} pieces in your wardrobe to build outfits. "
            "Add more clothing, or mark some items as All Seasons."
        )
    return (
        f"Your {label} wardrobe does not contain enough complementary pieces "
        "to generate complete outfits. Add more eligible items, or switch season."
    )


def _blob(*parts: str | None) -> str:
    return " ".join(part.strip().lower() for part in parts if part and part.strip())


def _hits(text: str, phrases: Iterable[str]) -> list[str]:
    found: list[str] = []
    for phrase in phrases:
        if re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", text):
            found.append(phrase)
    return found


def suggest_season(
    *,
    item_name: str | None = None,
    color: str | None = None,
    style: str | None = None,
    category_name: str | None = None,
    model_label: str | None = None,
) -> SeasonSuggestion:
    """Suggest a season from attributes. Category is context only, never decisive."""
    text = _blob(item_name, color, style, model_label)
    garment_identity = _blob(item_name, category_name, model_label)
    coat_evidence = re.search(
        r"(^|[^a-z])[a-z]*coats?($|[^a-z])",
        garment_identity,
    )
    if coat_evidence:
        return SeasonSuggestion(
            "winter",
            "Coats are classified as Winter.",
            False,
            ("coat",),
        )
    # Category is searched only together with fabric/weight/garment cues already
    # present in the name/style — never as the sole signal.
    summer = (
        _hits(text, _SUMMER_FABRIC)
        + _hits(text, _SUMMER_WEIGHT)
        + _hits(text, _SUMMER_GARMENT)
    )
    winter = (
        _hits(text, _WINTER_FABRIC)
        + _hits(text, _WINTER_WEIGHT)
        + _hits(text, _WINTER_GARMENT)
    )
    all_season = _hits(text, _ALL_SEASON_FABRIC)

    # Cotton lawn / linen beat generic "cotton". Generic cotton without lawn is
    # treated as all-seasons unless a weight cue is also present.
    if "cotton lawn" in summer or "lawn" in summer:
        all_season = [cue for cue in all_season if cue != "cotton"]
    if winter and "cotton" in all_season:
        all_season = [cue for cue in all_season if cue != "cotton"]

    unique_summer = tuple(dict.fromkeys(summer))
    unique_winter = tuple(dict.fromkeys(winter))
    unique_all = tuple(dict.fromkeys(all_season))

    if unique_summer and unique_winter:
        return SeasonSuggestion(
            DEFAULT_SEASON,
            "This piece has both warm-weather and cold-weather cues, so All Seasons is safest.",
            True,
            unique_summer + unique_winter,
        )
    if unique_summer and not unique_winter:
        reason = f"Suggested Summer from {', '.join(unique_summer[:3])}."
        return SeasonSuggestion("summer", reason, False, unique_summer)
    if unique_winter and not unique_summer:
        reason = f"Suggested Winter from {', '.join(unique_winter[:3])}."
        return SeasonSuggestion("winter", reason, False, unique_winter)
    if unique_all:
        return SeasonSuggestion(
            DEFAULT_SEASON,
            f"Everyday materials ({', '.join(unique_all[:3])}) are treated as All Seasons.",
            False,
            unique_all,
        )

    category = (category_name or "").strip()
    if category:
        return SeasonSuggestion(
            DEFAULT_SEASON,
            f"Not enough fabric or weight detail to assign a season to this {category.lower()}. Confirm All Seasons, or choose Summer / Winter.",
            True,
            (),
        )
    return SeasonSuggestion(
        DEFAULT_SEASON,
        "Not enough fabric or weight detail to assign a season. All Seasons was used; you can change it.",
        True,
        (),
    )
