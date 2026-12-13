"""Outfit recommendation engine.

Builds candidate two- and three-piece outfits from ONE user's wardrobe, rejects
anything that fails structural validation, scores the survivors with the
trained LightGBM compatibility model, and re-ranks them with occasion and
per-user feedback signals.

The module is pure: embeddings, colours and the model are passed in, so the
logic can be unit tested without CLIP, rembg or a database.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, islice, product, zip_longest
import logging
from math import ceil
import random
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from inference.aggregation import aggregate_outfit_features
from inference.category_inference import CategoryInferenceError, resolve_category
from inference.structural_validation import validate_outfit_structure

logger = logging.getLogger(__name__)

# Pieces that can be added on top of a complete base outfit.
EXTRA_CATEGORIES = ("shoes", "outerwear", "scarves", "bags")
MAX_CANDIDATES = 1200
MAX_ITEM_REPEATS = 2
MIN_INSPIRATION_MATCH_SIMILARITY = 0.55
MAX_INSPIRATION_MATCHES_PER_SLOT = 3
MAX_INSPIRATION_MATCHES_TOTAL = 8
MIN_INSPIRATION_OUTFIT_SCORE = 0.56

OCCASION_PROMPTS: dict[str, str] = {
    "Casual": "a casual everyday outfit",
    "University": "a comfortable casual outfit for university classes",
    "Office": "a smart professional office outfit",
    "Formal": "an elegant formal outfit",
    "Party": "a stylish party outfit",
    "Party/Event": "a stylish party or special-event outfit",
    "Wedding": "a festive embellished wedding outfit",
    "Funeral": (
        "a respectful funeral or condolence outfit with modest, understated "
        "clothing in white, cream, black, charcoal, navy or muted neutrals; "
        "not bridal, flashy partywear or neon"
    ),
    "Daily Wear": "a simple everyday outfit",
    "Festive": "a festive traditional Pakistani outfit for Eid",
    "Travel": "a comfortable travel outfit",
    "Work": "a smart professional work outfit",
    "Other": "a stylish outfit",
}
DESI_NAMES = frozenset(
    {"kurti", "kameez", "shalwar", "dupatta", "shalwar kameez", "traditional wear"}
)
DESI_FRIENDLY_OCCASIONS = frozenset({"Festive", "Wedding"})
DESI_OCCASION_WORDS = (
    "festive", "wedding", "eid", "mehndi", "mayun", "dholki", "shaadi", "shadi",
    "barat", "baraat", "walima", "nikah", "milad", "jummah", "jumma", "dawat",
)
CASUAL_OCCASION_WORDS = ("travel", "university", "uni", "college", "gym", "casual", "class")
FESTIVE_ITEM_CUES = (
    "festive", "wedding", "bridal", "partywear", "party wear", "embroidered",
    "embellished", "traditional", "ethnic", "formal", "occasionwear",
    "occasion wear", "lehenga", "saree", "sherwani", "gown",
)
CASUAL_ITEM_CUES = (
    "casual", "everyday", "daily wear", "basic", "jeans", "denim", "t shirt",
    "tshirt", "tee", "sneaker", "trainer", "flip flop", "sports shoe",
)
# Garments that read as loungewear/knitwear: never right for weddings, funerals
# or formal events, however the photo was rated.
EVENT_UNSUITABLE_CUES = (
    "jogger", "sweatpant", "track pant", "trackpant", "hoodie", "hooded",
    "sweatshirt", "sweater", "jumper", "crochet", "knit", "ripped", "distressed",
    "graphic", "shorts", "pyjama", "pajama", "lounge", "sports", "gym",
)
FUNERAL_BRIGHT_COLOR_CUES = (
    "pink", "red", "magenta", "fuchsia", "orange", "yellow", "mustard", "purple",
    "lavender", "lilac", "peach", "coral", "neon", "gold", "turquoise", "lime",
)
FUNERAL_DESI_PLAIN_CATEGORIES = frozenset({
    "kurti", "kameez", "shalwar", "shalwar kameez", "palazzo", "dupatta",
    "kurta (men)", "hijab",
})
DESI_CORE_CATEGORIES = frozenset({
    "kurti", "kameez", "shalwar", "shalwar kameez", "dupatta", "lehenga",
    "saree", "saree blouse", "gown", "sherwani", "kurta (men)",
    "traditional wear", "palazzo",
})
FINISHING_CATEGORIES = frozenset({
    "shoes", "khussa", "outerwear", "scarves", "scarf", "dupatta",
    "bags", "bag", "accessories", "accessory", "hijab", "waistcoat",
})
OUTERWEAR_CUES = (
    "jacket", "coat", "blazer", "cardigan", "shrug", "vest",
    "overshirt",
)
SCARF_CUES = ("dupatta", "scarf", "stole", "shawl", "muffler", "hijab", "headscarf")
ONE_PIECE_CUES = ("dress", "frock", "maxi", "jumpsuit", "anarkali", "gown")
OPTIONAL_INSPIRATION_CATEGORIES = FINISHING_CATEGORIES | {"outerwear"}
TOP_INSPIRATION_CATEGORIES = frozenset({
    "tops", "kurti", "kameez", "kurta (men)", "saree blouse",
})
BOTTOM_INSPIRATION_CATEGORIES = frozenset({
    "bottoms", "shalwar", "palazzo", "lehenga", "petticoat",
})


def _is_one_piece_item(item: WardrobeItem) -> bool:
    text = _normalize(
        f"{item.category_name} {item.label} {item.model_label or ''}"
    )
    text = text.replace("dress shirt", "")
    return (
        _resolve(item) in {"all-body", "tops"}
        and any(cue in text for cue in ONE_PIECE_CUES)
    )


def _inspiration_role(item: WardrobeItem) -> str | None:
    if _is_one_piece_item(item):
        return "one-piece"
    category = _resolve(item)
    if category in TOP_INSPIRATION_CATEGORIES:
        return "top"
    if category in BOTTOM_INSPIRATION_CATEGORIES:
        return "bottom"
    if _inspiration_layer_slot(item) == "outerwear":
        return "outerwear"
    if _inspiration_layer_slot(item) == "scarf":
        return "scarf"
    if category in OPTIONAL_INSPIRATION_CATEGORIES:
        return "optional"
    return None


def _inspiration_layer_slot(item: WardrobeItem) -> str | None:
    if _is_one_piece_item(item):
        return None
    category = _resolve(item) or ""
    text = _normalize(f"{item.category_name} {item.label} {item.model_label or ''}")
    if category == "outerwear" or any(cue in text for cue in OUTERWEAR_CUES):
        return "outerwear"
    if category in {"scarves", "scarf", "dupatta", "hijab"} or any(
        cue in text for cue in SCARF_CUES
    ):
        return "scarf"
    return None


def _inspiration_category(item: WardrobeItem) -> str | None:
    if _is_one_piece_item(item):
        return "all-body"
    layer_slot = _inspiration_layer_slot(item)
    if layer_slot == "outerwear":
        return "outerwear"
    if layer_slot == "scarf":
        return "scarves"
    return _resolve(item)


def _matches_inspiration_structure(
    combo: Sequence[WardrobeItem],
    structure: str,
    detected_layers: set[str] | None = None,
) -> bool:
    detected_layers = detected_layers or set()
    roles = [_inspiration_role(item) for item in combo]
    if any(
        role == "outerwear" and "outerwear" not in detected_layers
        for role in roles
    ):
        return False
    if structure not in {"one-piece", "two-piece"}:
        return True
    core = [role for role in roles if role in {"one-piece", "top", "bottom"}]
    extras = [role for role in roles if role not in {"one-piece", "top", "bottom"}]
    if any(role not in {"outerwear", "scarf", "optional"} for role in extras):
        return False
    if structure == "one-piece":
        return len(core) == 1 and core[0] == "one-piece"
    return core.count("top") == 1 and core.count("bottom") == 1 and len(core) == 2


def _item_allowed_for_inspiration_structure(
    item: WardrobeItem,
    structure: str,
    detected_layers: set[str] | None = None,
) -> bool:
    detected_layers = detected_layers or set()
    role = _inspiration_role(item)
    if role == "outerwear" and "outerwear" not in detected_layers:
        return False
    if structure == "one-piece":
        return role == "one-piece" or role in {"outerwear", "scarf", "optional"}
    if structure == "two-piece":
        return role in {"top", "bottom", "outerwear", "scarf", "optional"}
    return True


def occasion_kind(occasion: str | None) -> str | None:
    """'desi' / 'casual' / None for built-in and custom (user-typed) occasions."""
    if not occasion:
        return None
    normalized_occasion = normalize_occasion(occasion) or occasion
    if normalized_occasion == "Funeral":
        return "formal"
    text = normalized_occasion.lower()
    if _normalize(occasion) in {_normalize(name) for name in DESI_FRIENDLY_OCCASIONS} or any(
        w in text for w in DESI_OCCASION_WORDS
    ):
        return "desi"
    if any(w in text for w in CASUAL_OCCASION_WORDS):
        return "casual"
    return None


def category_key(categories: Sequence[str]) -> str:
    return ",".join(sorted(categories))


@dataclass(frozen=True)
class WardrobeItem:
    item_id: int
    category_name: str
    label: str
    embedding: np.ndarray
    color_hex: str
    color_name: str | None = None
    model_label: str | None = None  # fine V4 classifier class, e.g. "women_kurta"
    busy: float = 0.3  # 0 plain .. 1 heavily patterned
    formality: int = 0  # 0 casual, 1 semi-formal, 2 festive, 3 bridal
    db_color: str | None = None
    style_name: str | None = None
    color_palette_hexes: tuple[str, ...] = ()
    color_palette_names: tuple[str, ...] = ()
    color_palette_rgb: tuple[tuple[int, int, int], ...] = ()
    color_palette_weights: tuple[float, ...] = ()


@dataclass
class OccasionVote:
    occasion: str
    item_key: frozenset[int]
    suitable: bool
    template: str | None = None
    style: str | None = None
    category_key: str | None = None


@dataclass(frozen=True)
class PreferenceExample:
    item_key: frozenset[int]
    liked: bool
    categories: frozenset[str] = frozenset()
    colors: frozenset[str] = frozenset()
    garment_styles: frozenset[str] = frozenset()
    template: str | None = None
    outfit_style: str | None = None


@dataclass
class FeedbackProfile:
    liked: set[frozenset[int]] = field(default_factory=set)
    disliked: set[frozenset[int]] = field(default_factory=set)
    item_dislikes: set[int] = field(default_factory=set)
    occasion_votes: list[OccasionVote] = field(default_factory=list)
    preference_examples: list[PreferenceExample] = field(default_factory=list)
    # Per-user reinforcement-learning taste score: f(combo, style, occasion) -> bonus.
    taste: Callable | None = None

    def taste_bonus(self, combo, style=None, occasion=None) -> float:
        if self.taste is None:
            return 0.0
        try:
            return float(self.taste(combo, style, occasion))
        except Exception:
            return 0.0

    def item_affinity(self) -> dict[int, float]:
        affinity: dict[int, float] = {}
        for combo in self.liked:
            for item_id in combo:
                affinity[item_id] = affinity.get(item_id, 0.0) + 1.0
        for combo in self.disliked:
            for item_id in combo:
                affinity[item_id] = affinity.get(item_id, 0.0) - 1.0
        return affinity


def preference_adjustment(
    combo: Sequence[WardrobeItem],
    template: str,
    outfit_style: str,
    resolved_categories: Sequence[str],
    feedback: FeedbackProfile,
) -> float:
    """Return a bounded, gradual adjustment from similar past outfit feedback."""
    item_dislike_penalty = -min(
        0.6,
        0.3 * sum(item.item_id in feedback.item_dislikes for item in combo),
    )
    examples = feedback.preference_examples
    if not examples:
        examples = [
            *(PreferenceExample(key, True) for key in feedback.liked),
            *(PreferenceExample(key, False) for key in feedback.disliked),
        ]
    if not examples:
        return item_dislike_penalty

    def normalized(values: Iterable[str | None]) -> frozenset[str]:
        return frozenset(value for item in values if (value := _normalize(item or "")))

    candidate_ids = frozenset(item.item_id for item in combo)
    candidate_categories = normalized([
        *resolved_categories,
        *(item.category_name for item in combo),
    ])
    candidate_colors = normalized(
        item.db_color or item.color_name or item.color_hex for item in combo
    )
    candidate_styles = normalized(item.style_name for item in combo)

    def overlap(first: frozenset[str | int], second: frozenset[str | int]) -> float:
        union = first | second
        return len(first & second) / len(union) if union else 0.0

    evidence = 0.0
    exact_adjustment = 0.0
    for example in examples:
        if candidate_ids == example.item_key:
            exact_adjustment = 0.28 if example.liked else -0.30
        similarity = (
            0.35 * overlap(candidate_ids, example.item_key)
            + 0.20 * overlap(candidate_categories, example.categories)
            + 0.18 * overlap(candidate_colors, example.colors)
            + 0.10 * overlap(candidate_styles, example.garment_styles)
            + 0.10 * (
                float(_normalize(template) == _normalize(example.template or ""))
                if example.template else 0.0
            )
            + 0.07 * (
                float(_normalize(outfit_style) == _normalize(example.outfit_style or ""))
                if example.outfit_style else 0.0
            )
        )
        evidence += similarity if example.liked else -similarity
    return float(np.clip(
        item_dislike_penalty + exact_adjustment + 0.15 * np.tanh(evidence / 1.5),
        -0.6,
        0.45,
    ))


def _normalize(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("-", " ").split())


def normalize_occasion(occasion: str | None) -> str | None:
    cleaned = " ".join((occasion or "").split())
    words = set(_normalize(cleaned.replace("/", " ")).split())
    if words.intersection({"funeral", "condolence", "janaza", "janazah", "memorial"}):
        return "Funeral"
    canonical = {
        "casual": "Casual",
        "university": "University",
        "office": "Office",
        "formal": "Formal",
        "party": "Party",
        "party event": "Party/Event",
        "wedding": "Wedding",
        "daily wear": "Daily Wear",
        "festive": "Festive",
        "travel": "Travel",
        "other": "Other",
    }
    return canonical.get(_normalize(cleaned), cleaned.casefold() or None)


def _resolve(item: WardrobeItem) -> str | None:
    try:
        return resolve_category(item.category_name)
    except CategoryInferenceError:
        return None


# ---------------------------------------------------------------------------
# Outfit templates from the Stylista V4 recommender (stylista_recommender.py),
# extended with shalwar kameez sets and shoes for every look.
# ---------------------------------------------------------------------------
# App category -> (recommender role, a V4 label that role_of() maps to that role)
CATEGORY_ROLE_LABEL: dict[str, tuple[str, str]] = {
    "tops": ("w_top", "WOMEN-Tees_Tanks"),
    "bottoms": ("bottom_pants", "WOMEN-Pants"),
    "dresses": ("w_dress", "WOMEN-Dresses"),
    "outerwear": ("w_layer", "WOMEN-Jackets_Coats"),
    "shoes": ("w_shoes", "mojaris_women"),
    "khussa": ("w_shoes", "mojaris_women"),
    "kurti": ("kurta", "women_kurta"),
    "kameez": ("kurta", "women_kurta"),
    "shalwar": ("bottom_salwar", "leggings_and_salwars"),
    "dupatta": ("dupatta", "dupattas"),
    "shalwar kameez": ("suit_desi", "shalwar kameez"),
    "lehenga": ("lehenga", "lehenga"),
    "saree": ("saree", "saree"),
    "saree blouse": ("blouse", "blouse"),
    "gown": ("gown", "gowns"),
    "sherwani": ("m_sherwani", "sherwanis"),
    "kurta (men)": ("m_kurta", "kurta_men"),
    "waistcoat": ("m_jacket", "nehru_jackets"),
    "petticoat": ("petticoat", "petticoats"),
    "palazzo": ("bottom_palazzo", "palazzos"),
    "suit": ("m_suit", "MEN-Suiting"),
    "hijab": ("hijab", "hijab"),
    "scarf": ("hijab", "hijab"),
    "scarves": ("hijab", "hijab"),
    "bags": ("bag", "bags"),
    "bag": ("bag", "bags"),
    "accessories": ("accessory", "accessories"),
    "accessory": ("accessory", "accessories"),
    "traditional wear": ("suit_desi", "shalwar kameez"),
}

_EXTRA_TEMPLATES = [
    {"name": "Shalwar kameez (+ dupatta)", "style": "desi", "gender": "women",
     "required": [("suit", ["suit_desi"])],
     "optional": [("dupatta", ["dupatta"]), ("shoes", ["w_shoes"])],
     "pref": {}, "ensemble": True, "key": ["dupatta"]},
    {"name": "Lehenga + top (+ dupatta)", "style": "desi", "gender": "women",
     "required": [("lehenga", ["lehenga"]), ("top", ["w_top"])],
     "optional": [("dupatta", ["dupatta"]), ("shoes", ["w_shoes"])],
     "pref": {}, "ensemble": True, "key": ["dupatta"]},
    {"name": "Gown (+ finishing pieces)", "style": "desi", "gender": "women",
     "required": [("gown", ["gown"])],
     "optional": [("dupatta", ["dupatta"]), ("shoes", ["w_shoes"])],
     "pref": {}, "ensemble": True, "key": []},
]


def _templates() -> list[dict]:
    from copy import deepcopy

    from inference.stylista_recommender import TEMPLATES

    templates = deepcopy(TEMPLATES) + deepcopy(_EXTRA_TEMPLATES)
    for template in templates:
        slots = {slot for slot, _ in template["required"] + template["optional"]}
        if template["gender"] == "women" and "hijab" not in slots:
            template["optional"].append(("hijab", ["hijab"]))
        if "shoes" not in slots:
            shoe = "m_shoes" if template["gender"] == "men" else "w_shoes"
            template["optional"].append(("shoes", [shoe]))
        for slot, role in (("bag", "bag"), ("accessory", "accessory")):
            if slot not in slots:
                template["optional"].append((slot, [role]))
    return templates


def role_and_label(item: WardrobeItem) -> tuple[str | None, str]:
    """The V4 role for an item. The classifier's fine label is used when it still
    agrees with the item's (possibly user-edited) category."""
    from inference.stylista_recommender import role_of

    category = _normalize(item.category_name)
    if item.model_label:
        try:
            from inference.garment_classifier import CLASS_TO_CATEGORY

            agrees = _normalize(CLASS_TO_CATEGORY.get(item.model_label, ("",))[0]) == category
        except ImportError:  # pragma: no cover
            agrees = False
        if agrees and role_of(item.model_label):
            return role_of(item.model_label), item.model_label
    role, label = CATEGORY_ROLE_LABEL.get(category, (None, item.category_name))
    return role, label


def _hex_rgb(hex_color: str) -> tuple[int, int, int]:
    value = str(hex_color).lstrip("#")
    try:
        return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        return (128, 128, 128)


def _as_v4_item(item: WardrobeItem) -> dict:
    _, label = role_and_label(item)
    return {
        "id": item.item_id,
        "label": label,
        "color_rgb": _hex_rgb(item.color_hex),
        "busy": float(item.busy),
        "formality": int(item.formality),
        "emb": item.embedding,
        "_item": item,
    }


def _is_valid(combo: Sequence[WardrobeItem]) -> bool:
    names = [item.category_name for item in combo]
    resolved = [_resolve(item) or "" for item in combo]
    labels = [item.label for item in combo]
    return validate_outfit_structure(
        names,
        resolved,
        item_labels=labels,
        require_complete=True,
        item_styles=[item.style_name for item in combo],
        item_formality=[item.formality for item in combo],
        model_labels=[item.model_label for item in combo],
    )["is_valid"]


def _is_valid_inspiration_combo(
    combo: Sequence[WardrobeItem],
    inspiration_style: str | None,
) -> bool:
    categories = [_inspiration_category(item) or "" for item in combo]
    names = [
        "Dresses" if _is_one_piece_item(item)
        else "Outerwear" if category == "outerwear"
        else item.category_name
        for item, category in zip(combo, categories)
    ]
    valid = validate_outfit_structure(
        names,
        categories,
        item_labels=[item.label for item in combo],
        require_complete=True,
        item_styles=[item.style_name for item in combo],
        item_formality=[item.formality for item in combo],
        model_labels=[item.model_label for item in combo],
    )["is_valid"]
    if valid:
        return True
    if _normalize(inspiration_style or "") != "fusion":
        return False

    return validate_outfit_structure(
        names,
        categories,
        item_labels=[item.label for item in combo],
        require_complete=True,
        item_styles=["fusion"] * len(combo),
        item_formality=[item.formality for item in combo],
        model_labels=[item.model_label for item in combo],
    )["is_valid"]


def _sample_product(options: Sequence[Sequence], budget: int, rng) -> list[tuple]:
    """All combinations when they fit in the budget, else an even random sample
    (stable for the same wardrobe) instead of only the first few garments."""
    total = 1
    for choices in options:
        total *= len(choices)
    if total <= budget:
        return list(product(*options))
    picked: list[tuple] = []
    seen: set[tuple[int, ...]] = set()
    # Coverage first: every garment appears in at least one look (paired with
    # random partners), so no item in a big wardrobe is silently skipped.
    for slot, choices in enumerate(options):
        for position in range(len(choices)):
            if len(picked) >= budget:
                break
            index = tuple(
                position if other == slot else int(rng.integers(len(options[other])))
                for other in range(len(options))
            )
            if index not in seen:
                seen.add(index)
                picked.append(tuple(c[i] for c, i in zip(options, index)))
    attempts = 0
    while len(picked) < budget and attempts < budget * 20:
        attempts += 1
        index = tuple(int(rng.integers(len(choices))) for choices in options)
        if index in seen:
            continue
        seen.add(index)
        picked.append(tuple(choices[i] for choices, i in zip(options, index)))
    return picked


def generate_candidates(
    items: Sequence[WardrobeItem],
    piece_counts: Iterable[int] = (2, 3, 4),
) -> tuple[list[dict], dict[str, list[WardrobeItem]]]:
    """Template-based outfits (desi, western, fusion) that also pass structural
    validation. Returns candidates as {template, style, parts, items} and the
    items grouped by resolved category."""
    from inference.stylista_recommender import score_outfit

    wanted = set(piece_counts)
    groups: dict[str, list[WardrobeItem]] = {}
    by_role: dict[str, list[dict]] = {}
    for item in items:
        resolved = _resolve(item)
        if resolved is not None:
            groups.setdefault(resolved, []).append(item)
        role, _ = role_and_label(item)
        if role:
            by_role.setdefault(role, []).append(_as_v4_item(item))

    candidates: list[dict] = []
    seen: set[frozenset[int]] = set()

    def _add(template: dict, parts: dict) -> None:
        combo = tuple(part["_item"] for part in parts.values())
        key = frozenset(item.item_id for item in combo)
        if len(key) != len(combo) or key in seen or len(combo) not in wanted:
            return
        if not _is_valid(combo):
            return
        seen.add(key)
        candidates.append({"template": template, "parts": dict(parts), "items": combo})

    # Every outfit type gets a fair share of the candidate budget. (Before, a
    # wardrobe with many kurtis filled all slots with kurti looks, so dresses and
    # gowns were never even considered.)
    active = []
    for template in _templates():
        required = [
            [entry for role in roles for entry in by_role.get(role, [])]
            for _, roles in template["required"]
        ]
        if not any(not options for options in required):
            active.append((template, required))
    base_budget = max(40, (MAX_CANDIDATES // 2) // max(1, len(active)))
    rng = np.random.default_rng(sum(item.item_id for item in items) % (2**32))
    per_template: list[list[tuple[dict, dict]]] = []
    for template, required in active:
        bases = []
        for chosen in _sample_product(required, base_budget, rng):
            parts = {slot: entry for (slot, _), entry in zip(template["required"], chosen)}
            _add(template, parts)
            bases.append((template, parts))
        per_template.append(bases)
    # Round-robin across templates so finishing pieces are added fairly too.
    base_specs: list[tuple[dict, dict]] = [
        spec
        for group in zip_longest(*per_template)
        for spec in group
        if spec is not None
    ]
    if len(candidates) >= MAX_CANDIDATES:
        return candidates[:MAX_CANDIDATES], groups

    optional_bases: list[tuple[dict, dict, list[tuple[str, list[dict]]]]] = []
    for template, parts in base_specs:
        optional_options: list[tuple[str, list[dict]]] = []
        for slot, roles in template["optional"]:
            options = [entry for role in roles for entry in by_role.get(role, [])]
            valid_options = []
            for option in options:
                trial = {**parts, slot: option}
                if _is_valid(tuple(p["_item"] for p in trial.values())):
                    valid_options.append(option)
                    _add(template, trial)
                if len(candidates) >= MAX_CANDIDATES:
                    return candidates, groups
            if valid_options:
                optional_options.append((slot, valid_options))
        optional_bases.append((template, parts, optional_options))

    # Add pairs of compatible finishing pieces after every base and single-piece
    # alternative has been considered, so optional variants cannot crowd out cores.
    for template, parts, optional_options in optional_bases:
        if len(parts) + 2 not in wanted:
            continue
        for (first_slot, first_options), (second_slot, second_options) in combinations(
            optional_options, 2
        ):
            for first, second in product(first_options, second_options):
                trial = {**parts, first_slot: first, second_slot: second}
                if _is_valid(tuple(part["_item"] for part in trial.values())):
                    _add(template, trial)
                if len(candidates) >= MAX_CANDIDATES:
                    return candidates, groups
    return candidates, groups


def missing_pieces_message(groups: Mapping[str, list[WardrobeItem]]) -> str:
    has_tops = bool(groups.get("tops"))
    has_bottoms = bool(groups.get("bottoms"))
    if groups.get("all-body"):
        return "Add shoes, a dupatta or a jacket to go with your dress / suit to get suggestions."
    if has_tops and not has_bottoms:
        return "Add at least one bottom (jeans, trousers, shalwar…) or a dress / shalwar kameez to get outfit suggestions."
    if has_bottoms and not has_tops:
        return "Add at least one top (shirt, kurti, kameez…) or a dress / shalwar kameez to get outfit suggestions."
    return "Add a top and a bottom, or a dress / shalwar kameez, to get outfit suggestions."


def _target_formality(occasion: str) -> float:
    normalized = _normalize(normalize_occasion(occasion) or occasion)
    if normalized in OCCASION_FORMALITY:
        return OCCASION_FORMALITY[normalized]
    if any(word in normalized for word in ("work", "office", "business", "interview")):
        return 1.0
    if any(word in normalized for word in ("party", "event", "celebration", "concert")):
        return 1.5
    if "travel" in normalized:
        return 0.5
    kind = occasion_kind(occasion)
    return 2.0 if kind == "desi" else 0.0 if kind == "casual" else 1.0


def _occasion_group(occasion: str | None) -> str | None:
    normalized = _normalize(normalize_occasion(occasion) or "")
    if normalized == "funeral":
        return "funeral"
    if any(word in normalized for word in (
        "wedding", "festive", "eid", "mehndi", "mayun", "dholki", "shaadi",
        "shadi", "barat", "baraat", "walima", "nikah",
    )):
        return "festive"
    if any(word in normalized for word in (
        "party", "event", "celebration", "concert",
    )):
        return "party"
    if any(word in normalized for word in (
        "formal", "work", "office", "business", "interview",
    )):
        return "formal"
    if any(word in normalized for word in CASUAL_OCCASION_WORDS):
        return "casual"
    return None


def _item_description(item: WardrobeItem) -> str:
    return _normalize(" ".join(filter(None, (
        item.category_name, item.label, item.model_label, item.style_name,
    ))))


def _has_item_cue(item: WardrobeItem, cues: Sequence[str]) -> bool:
    description = _item_description(item)
    return any(cue in description for cue in cues)


def _is_festive_item(item: WardrobeItem) -> bool:
    category = _normalize(item.category_name)
    return (
        item.formality >= 2
        or _has_item_cue(item, FESTIVE_ITEM_CUES)
        or (category in DESI_CORE_CATEGORIES and item.formality >= 1)
    )


def _is_formal_item(item: WardrobeItem) -> bool:
    return item.formality >= 1 or _has_item_cue(
        item,
        ("formal", "business", "office", "professional", "dressy", *FESTIVE_ITEM_CUES),
    )


def _is_event_unsuitable(item: WardrobeItem) -> bool:
    return _has_item_cue(item, EVENT_UNSUITABLE_CUES)


def _is_statement_item(item: WardrobeItem) -> bool:
    """Clearly dressy: what makes a look wedding / party worthy."""
    return item.formality >= 2 or _has_item_cue(item, (
        "sequin", "embellish", "embroider", "zari", "bridal", "gown", "lehenga",
        "saree", "sherwani", "festive", "party", "glitter", "shimmer", "velvet",
    ))


def _funeral_formal_enough(item: WardrobeItem) -> bool:
    # A plain kurta / shalwar is what people actually wear to a funeral.
    return _is_formal_item(item) or _normalize(item.category_name) in FUNERAL_DESI_PLAIN_CATEGORIES


def _is_funeral_sober_item(item: WardrobeItem) -> bool:
    description = _item_description(item)
    if _resolve(item) in ("shoes", "khussa") and _is_casual_staple(item):
        return False
    category = _normalize(item.category_name)
    if category == "lehenga" or item.formality >= 2 or item.busy >= 0.7:
        return False
    if any(cue in description for cue in (
        "bridal", "wedding", "party", "festive", "occasionwear", "occasion wear",
        "glitter", "sequins", "sequined", "embellished", "embroidered",
        "sparkle", "neon", "fluorescent", "hot pink", "bright red", "lehenga",
        "gown",
    )):
        return False

    color_description = _normalize(" ".join(filter(None, (
        item.color_name, item.db_color,
    ))))
    if any(cue in color_description for cue in FUNERAL_BRIGHT_COLOR_CUES):
        return False
    if _is_event_unsuitable(item):
        return False

    red, green, blue = _hex_rgb(item.color_hex)
    high = max(red, green, blue) / 255.0
    saturation = (
        (max(red, green, blue) - min(red, green, blue)) / max(red, green, blue)
        if max(red, green, blue)
        else 0.0
    )
    if saturation >= 0.7 and high >= 0.62:
        return False

    sober_color_cues = (
        "white", "off white", "ivory", "cream", "black", "charcoal", "navy",
        "gray", "grey", "neutral", "beige", "taupe", "brown", "muted",
    )
    return saturation <= 0.32 or any(
        cue in color_description for cue in sober_color_cues
    )


def _is_funeral_festive_item(item: WardrobeItem) -> bool:
    if item.formality >= 2 or item.busy >= 0.7:
        return True
    category = _normalize(item.category_name)
    if category == "lehenga":
        return True
    return _has_item_cue(item, (
        "wedding", "bridal", "party", "festive", "occasionwear", "occasion wear",
        "glitter", "sequins", "sequined", "embellished", "embroidered", "sparkle",
        "neon", "fluorescent", "lehenga",
    ))


def funeral_style_adjustment(combo: Sequence[WardrobeItem]) -> float:
    if not all(
        _is_funeral_sober_item(item) and not _is_funeral_festive_item(item)
        for item in combo
    ):
        return -0.8
    core = [
        item for item in combo
        if _resolve(item) in ("tops", "bottoms", "all-body")
    ]
    if not core or not all(_funeral_formal_enough(item) for item in core):
        return 0.1
    bonus = 0.3
    colors = " ".join(_normalize(" ".join(filter(None, (i.color_name, i.db_color)))) for i in core)
    if any(word in colors for word in ("white", "off white", "ivory", "cream", "black")):
        bonus += 0.1  # the traditional mourning colours
    return bonus


def _is_casual_staple(item: WardrobeItem) -> bool:
    if _resolve(item) not in ("tops", "bottoms", "shoes", "khussa"):
        return False
    return _has_item_cue(item, CASUAL_ITEM_CUES)


def _occasion_core_items(candidate: Mapping) -> list[WardrobeItem]:
    core = [
        item for item in candidate["items"]
        if _resolve(item) in ("tops", "bottoms", "all-body")
    ]
    if not core:
        core = [
            item for item in candidate["items"]
            if _resolve(item) == "outerwear"
        ]
    return core


def _scope_candidates_to_occasion(
    candidates: Sequence[dict],
    occasion: str | None,
    wardrobe_items: Sequence[WardrobeItem] = (),
    *,
    strict: bool = True,
) -> list[dict]:
    group = _occasion_group(occasion)
    if not strict:
        if group in ("festive", "party", "formal"):
            matching = [
                candidate for candidate in candidates
                if (core := _occasion_core_items(candidate))
                and all(item.formality >= 1 for item in core)
            ]
            if matching:
                return matching
            anchored = [
                candidate for candidate in candidates
                if any(item.formality >= 1 for item in _occasion_core_items(candidate))
            ]
            return anchored or list(candidates)
        if group == "casual":
            matching = [
                candidate for candidate in candidates
                if (core := _occasion_core_items(candidate))
                and (
                    all(item.formality == 0 for item in core)
                    or (
                        len(core) > 1
                        and any(item.formality == 0 for item in core)
                        and all(item.formality <= 1 for item in core)
                    )
                )
            ]
            if matching:
                return matching
            matching = [
                candidate for candidate in candidates
                if (core := _occasion_core_items(candidate))
                and all(item.formality <= 1 for item in core)
            ]
            return matching or list(candidates)
        return list(candidates)

    if group in ("festive", "party", "formal"):
        core_items = [
            item
            for item in (wardrobe_items or [
                item for candidate in candidates
                for item in _occasion_core_items(candidate)
            ])
            if _resolve(item) in ("tops", "bottoms", "all-body")
        ]
        has_occasion_items = any(
            _is_formal_item(item)
            for item in core_items
        )
        if not has_occasion_items:
            return list(candidates)

        def suits_event(candidate: dict) -> bool:
            core = _occasion_core_items(candidate)
            if not core or any(_is_casual_staple(item) for item in candidate["items"]):
                return False
            if any(_is_event_unsuitable(item) for item in candidate["items"]):
                return False
            if group in ("festive", "party") and any(
                _has_item_cue(item, ("cardigan", "fleece", "puffer", "parka"))
                for item in candidate["items"]
            ):
                return False  # no everyday knits over wedding / party looks
            if not all(_is_formal_item(item) for item in core):
                return False
            return True

        suitable = [candidate for candidate in candidates if suits_event(candidate)]
        return suitable or [
            candidate for candidate in candidates
            if not any(_is_event_unsuitable(item) for item in candidate["items"])
            and all(_is_formal_item(item) for item in _occasion_core_items(candidate))
        ] or list(candidates)
    if group == "funeral":
        core_items = [
            item
            for item in (wardrobe_items or [
                item for candidate in candidates
                for item in _occasion_core_items(candidate)
            ])
            if _resolve(item) in ("tops", "bottoms", "all-body")
        ]
        has_sober_formal_options = any(
            _is_funeral_sober_item(item)
            and _funeral_formal_enough(item)
            and not _is_funeral_festive_item(item)
            for item in core_items
        )
        has_sober_options = any(
            _is_funeral_sober_item(item) and not _is_funeral_festive_item(item)
            for item in core_items
        )
        if not has_sober_options:
            return list(candidates)

        def suits_funeral(candidate: dict) -> bool:
            core = _occasion_core_items(candidate)
            if not core or not all(_is_funeral_sober_item(item) for item in candidate["items"]):
                return False
            if any(
                _is_casual_staple(item) or _has_item_cue(item, ("floral", "denim", "jeans"))
                for item in candidate["items"]
            ):
                return False
            if any(_is_funeral_festive_item(item) for item in candidate["items"]):
                return False
            return not has_sober_formal_options or all(
                _funeral_formal_enough(item) for item in core
            )

        return [candidate for candidate in candidates if suits_funeral(candidate)]
    if group == "casual":
        core_items = [
            item
            for item in (wardrobe_items or [
                item for candidate in candidates
                for item in _occasion_core_items(candidate)
            ])
            if _resolve(item) in ("tops", "bottoms", "all-body")
        ]
        has_casual_items = any(
            item.formality == 0 or _is_casual_staple(item)
            for item in core_items
        )
        if not has_casual_items:
            return [
                candidate for candidate in candidates
                if (core := _occasion_core_items(candidate))
                and all(item.formality <= 1 for item in core)
                and not any(_is_festive_item(item) for item in candidate["items"])
            ]
        return [
            candidate for candidate in candidates
            if (core := _occasion_core_items(candidate))
            and (
                all(item.formality == 0 for item in core)
                or (
                    len(core) > 1
                    and any(item.formality == 0 for item in core)
                    and all(item.formality <= 1 for item in core)
                )
            )
            and not any(_is_festive_item(item) for item in core)
            and not any(_is_festive_item(item) for item in candidate["items"])
        ]
    return list(candidates)


OCCASION_FORMALITY: dict[str, float] = {
    "casual": 0, "university": 0, "daily wear": 0, "travel": 0.5,
    "office": 1, "work": 1, "formal": 1.5, "party": 1.5,
    "party/event": 1.5, "event": 1.5, "festive": 2, "wedding": 2.5,
    "funeral": 1, "other": 1,
}


def _occasion_scores(
    combos: Sequence[Sequence[WardrobeItem]],
    occasion: str | None,
    text_embedder: Callable[[Sequence[str]], np.ndarray] | None,
) -> np.ndarray:
    """Relative occasion fit in [-1, 1] per combo (0 when no occasion)."""
    if not occasion or not combos:
        return np.zeros(len(combos))
    normalized_occasion = normalize_occasion(occasion) or occasion
    scores = np.zeros(len(combos))
    if text_embedder is not None:
        prompt = next(
            (
                value for name, value in OCCASION_PROMPTS.items()
                if _normalize(name) == _normalize(normalized_occasion)
            ),
            f"an outfit for {normalized_occasion}",
        )
        text = text_embedder([prompt])[0]
        sims = []
        for combo in combos:
            mean = np.mean([item.embedding for item in combo], axis=0)
            norm = float(np.linalg.norm(mean))
            sims.append(float(np.dot(mean / norm, text)) if norm > 0 else 0.0)
        sims_arr = np.asarray(sims)
        spread = float(sims_arr.max() - sims_arr.min())
        if spread > 1e-6:
            scores += 0.5 * ((sims_arr - sims_arr.min()) / spread * 2 - 1)
    target = _target_formality(normalized_occasion)
    for index, combo in enumerate(combos):
        level = float(np.mean([item.formality for item in combo]))
        scores[index] += 0.5 * (1 - min(abs(level - target), 2) )
    return np.clip(scores, -1.0, 1.0)


def _occasion_learning(
    occasion: str | None,
    candidate_key: frozenset[int],
    template: str,
    style: str,
    cat_key: str,
    votes: Sequence[OccasionVote],
) -> tuple[float, bool]:
    """Bonus/penalty from the user's 'suitable / not suitable for <occasion>'
    votes, generalised to similar outfits. Returns (adjustment, excluded)."""
    if not occasion:
        return 0.0, False
    adjustment = 0.0
    for vote in votes:
        if normalize_occasion(vote.occasion) != normalize_occasion(occasion):
            continue
        if vote.item_key == candidate_key:
            if not vote.suitable:
                return -1.0, True
            adjustment += 0.3
            continue
        similarity = 0.0
        if vote.category_key and vote.category_key == cat_key:
            similarity += 0.35
        if vote.template and vote.template == template:
            similarity += 0.2
        if vote.style and vote.style == style:
            similarity += 0.1
        adjustment += similarity if vote.suitable else -similarity
    return float(np.clip(adjustment, -0.8, 0.5)), False


def predict_all(predict_fn, feature_rows):
    """Score every candidate in one batch when the predictor supports it."""
    batch = getattr(predict_fn, "many", None)
    if batch is not None:
        return batch(feature_rows)
    return [predict_fn(row) for row in feature_rows]


def recommend_outfits(
    items: Sequence[WardrobeItem],
    predict_fn: Callable[[Mapping[str, float | int | None]], dict],
    *,
    occasion: str | None = None,
    feedback: FeedbackProfile | None = None,
    text_embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
    max_results: int = 20,
    piece_counts: Iterable[int] = (2, 3, 4),
    recently_shown: Sequence[Mapping[str, object]] = (),
    variation_seed: int | None = None,
    strict_occasion: bool = True,
) -> dict:
    from inference.stylista_recommender import score_outfit

    feedback = feedback or FeedbackProfile()
    candidates, groups = generate_candidates(items, piece_counts)
    generated_candidate_count = len(candidates)
    if not candidates:
        message = missing_pieces_message(groups) or (
            "No valid combinations are available. Add more clothes to create "
            "additional outfit options."
        )
        return {"recommendations": [], "message": message, "candidates_checked": 0}

    candidates = _scope_candidates_to_occasion(
        candidates, occasion, items, strict=strict_occasion
    )
    combos = [candidate["items"] for candidate in candidates]
    occasion_fit = _occasion_scores(combos, occasion, text_embedder)
    kind = occasion_kind(occasion)
    has_desi_option = any(c["template"]["style"] == "desi" for c in candidates)
    is_wedding_occasion = _occasion_group(occasion) in ("festive", "party")
    has_statement_option = is_wedding_occasion and any(
        _is_statement_item(item)
        for candidate in candidates
        for item in _occasion_core_items(candidate)
    )

    resolved_by_candidate = [
        [_resolve(item) or "" for item in candidate["items"]] for candidate in candidates
    ]
    feature_rows = [
        aggregate_outfit_features(
            np.stack([item.embedding for item in candidate["items"]]),
            [{"color_1_hex": item.color_hex} for item in candidate["items"]],
            resolved,
        )
        for candidate, resolved in zip(candidates, resolved_by_candidate)
    ]
    predictions = predict_all(predict_fn, feature_rows)

    scored = []
    for index, candidate in enumerate(candidates):
        combo = candidate["items"]
        template = candidate["template"]
        rule_score, _, rule_reasons = score_outfit(candidate["parts"], template)
        resolved = resolved_by_candidate[index]
        prediction = predictions[index]
        probability = float(prediction["score"])
        key = frozenset(item.item_id for item in combo)
        preference_score = preference_adjustment(
            combo,
            template["name"],
            template["style"],
            resolved,
            feedback,
        )
        style = template["style"]
        taste_score = feedback.taste_bonus(combo, style, occasion)
        learned, excluded = _occasion_learning(
            occasion, key, template["name"], style, category_key(resolved),
            feedback.occasion_votes,
        )
        if excluded:
            continue
        dress_code = 0.0
        if kind == "desi" and has_desi_option:
            dress_code = 0.2 if style == "desi" else -0.4 if style == "western" else 0.0
            if style == "western" and is_wedding_occasion and any(
                _is_statement_item(item) for item in _occasion_core_items(candidate)
            ):
                dress_code = 0.1  # party gowns and sequins are worn to Pakistani weddings
        festive_bonus = (
            0.12
            if _occasion_group(occasion) in ("festive", "party")
            and any(word in _normalize(occasion or "") for word in ("wedding", "festive", "eid", "mehndi"))
            and any(item.formality >= 2 for item in _occasion_core_items(candidate))
            else 0.0
        )
        # Weddings / parties: looks with a clearly dressy piece come first.
        if is_wedding_occasion and has_statement_option and not any(
            _is_statement_item(item) for item in _occasion_core_items(candidate)
        ):
            festive_bonus -= 0.25
        funeral_bonus = (
            funeral_style_adjustment(combo)
            if normalize_occasion(occasion) == "Funeral"
            else 0.0
        )
        rank = (
            0.5 * rule_score
            + 0.2 * probability
            + 0.35 * float(occasion_fit[index])
            + dress_code
            + festive_bonus
            + funeral_bonus
            + learned
            + preference_score
            + taste_score
        )
        reasons = [reason[0].upper() + reason[1:] + "." for reason in rule_reasons[:3]]
        if taste_score > 0.05:
            reasons.append("Matches the taste Stylista has learned from you.")
        if prediction["compatibility_class"] == 1:
            reasons.append("Compatibility model predicts these pieces work together.")
        if occasion and occasion_fit[index] > 0.3:
            reasons.append(f"Looks like a good fit for {occasion}.")
        if preference_score > 0.025:
            reasons.append("Aligned with preferences learned from your feedback.")
        elif preference_score < -0.025:
            reasons.append("Your previous feedback lowers this match.")
        if learned > 0.05:
            reasons.append(f"Similar to looks you picked for {occasion}.")
        scored.append({
            "item_ids": [item.item_id for item in combo],
            "labels": [item.label for item in combo],
            "categories": resolved,
            "piece_count": len(combo),
            "template": template["name"],
            "style": template["style"],
            "model_class": int(prediction["compatibility_class"]),
            "model_probability": probability,
            "rule_score": float(rule_score),
            "category_key": category_key(resolved),
            "rank_score": rank,
            "taste_score": taste_score,
            "reasons": reasons,
        })

    is_wedding = "wedding" in _normalize(occasion or "")
    if kind == "desi" and not is_wedding and any(
        e["style"] != "western" for e in scored
    ):
        scored = [e for e in scored if e["style"] != "western"]
    if not scored:
        return {
            "recommendations": [],
            "message": (
                f"You've ruled out every current combination for {occasion}. "
                "Add more clothes or reset your feedback."
            ),
            "candidates_checked": generated_candidate_count,
        }

    unique_scored: dict[frozenset[int], dict] = {}
    for entry in scored:
        key = frozenset(entry["item_ids"])
        existing = unique_scored.get(key)
        if existing is None or entry["rank_score"] > existing["rank_score"]:
            unique_scored[key] = entry
    scored = list(unique_scored.values())
    variation_scores: dict[frozenset[int], float] = {}
    if variation_seed is not None:
        variation_random = random.Random(variation_seed)
        variation_scores = {
            frozenset(entry["item_ids"]): variation_random.random()
            for entry in scored
        }

    alternatives = [
        entry for entry in scored
        if frozenset(entry["item_ids"]) not in feedback.disliked
    ]
    if alternatives:
        scored = alternatives

    def core_key(entry: dict) -> frozenset[int]:
        return frozenset(
            item_id
            for item_id, category in zip(entry["item_ids"], entry["categories"])
            if category in ("tops", "bottoms", "all-body")
        ) or frozenset(entry["item_ids"])

    item_category = {item.item_id: _resolve(item) for item in items}
    recent_by_items: dict[frozenset[int], str] = {}
    recent_core_keys: set[frozenset[int]] = set()
    for shown in recently_shown:
        item_ids = frozenset(int(item_id) for item_id in shown["item_ids"])
        if not item_ids:
            continue
        recent_by_items[item_ids] = str(shown.get("style") or "")
        core = frozenset(
            item_id
            for item_id in item_ids
            if item_category.get(item_id) in ("tops", "bottoms", "all-body")
        )
        recent_core_keys.add(core or item_ids)

    if recent_by_items:
        fresh_cores = [
            entry for entry in scored
            if core_key(entry) not in recent_core_keys
        ]
        if fresh_cores:
            scored = fresh_cores
        else:
            recent_item_keys = set(recent_by_items)
            fresh_outfits = [
                entry for entry in scored
                if frozenset(entry["item_ids"]) not in recent_item_keys
            ]
            if fresh_outfits:
                scored = fresh_outfits

    style_usage: dict[str, int] = {}
    for style in recent_by_items.values():
        if style:
            style_usage[style] = style_usage.get(style, 0) + 1

    picked: list[dict] = []
    usage: dict[int, int] = {}
    limit = max(1, max_results)
    item_reuse_limits = {
        item.item_id: (
            limit
            if category in FINISHING_CATEGORIES
            else max(MAX_ITEM_REPEATS, ceil(limit / len(category_items)))
        )
        for category, category_items in groups.items()
        for item in category_items
    }
    picked_keys: set[frozenset[int]] = set()
    picked_cores: set[frozenset[int]] = set()
    category_by_item = {
        item.item_id: category
        for category, category_items in groups.items()
        for item in category_items
    }
    shoe_cores = {
        core_key(entry)
        for entry in scored
        if any(category in ("shoes", "khussa") for category in entry["categories"])
    }
    accessory_cores = {
        core_key(entry)
        for entry in scored
        if any(category in FINISHING_CATEGORIES for category in entry["categories"])
    }

    def can_pick(entry: dict) -> bool:
        key = frozenset(entry["item_ids"])
        core = core_key(entry)
        return not (
            key in picked_keys
            or core in picked_cores
            or any(
                usage.get(item_id, 0) >= item_reuse_limits[item_id]
                for item_id in entry["item_ids"]
            )
        )

    def try_pick(entry: dict) -> None:
        key = frozenset(entry["item_ids"])
        core = core_key(entry)
        picked.append(entry)
        picked_keys.add(key)
        picked_cores.add(core)
        for item_id in entry["item_ids"]:
            usage[item_id] = usage.get(item_id, 0) + 1
        style = entry["style"]
        style_usage[style] = style_usage.get(style, 0) + 1

    def pick_with_exposure_balance() -> None:
        while len(picked) < limit:
            eligible = [
                entry for entry in scored
                if can_pick(entry)
            ]
            if not eligible:
                return

            def priority(entry: dict) -> tuple[float, ...]:
                core_ids = [
                    item_id for item_id, category in zip(
                        entry["item_ids"], entry["categories"]
                    )
                    if category in ("tops", "bottoms", "all-body")
                ]
                if not core_ids:
                    core_ids = list(core_key(entry))
                exposures = [
                    (usage.get(item_id, 0) + 1)
                    / max(1, len(groups.get(category_by_item.get(item_id, ""), ())))
                    for item_id in core_ids
                ]
                unseen = sum(usage.get(item_id, 0) == 0 for item_id in core_ids)
                entry_core = core_key(entry)
                categories = set(entry["categories"])
                shoe_gap = float(
                    entry_core in shoe_cores
                    and not categories.intersection(("shoes", "khussa"))
                )
                accessory_gap = float(
                    entry_core in accessory_cores
                    and not categories.intersection(FINISHING_CATEGORIES - {"shoes", "khussa"})
                )
                finishing_count = sum(
                    category in FINISHING_CATEGORIES for category in categories
                )
                finishing_items = [
                    item_id for item_id, category in zip(
                        entry["item_ids"], entry["categories"]
                    )
                    if category in FINISHING_CATEGORIES
                ]
                unseen_finishing = sum(
                    usage.get(item_id, 0) == 0 for item_id in finishing_items
                )
                finishing_exposures = [
                    (usage.get(item_id, 0) + 1)
                    / max(1, len(groups.get(category_by_item.get(item_id, ""), ())))
                    for item_id in finishing_items
                ]
                return (
                    shoe_gap,
                    accessory_gap,
                    -float(finishing_count),
                    -float(unseen_finishing),
                    max(finishing_exposures, default=0.0),
                    sum(finishing_exposures),
                    -float(unseen),
                    float(style_usage.get(entry["style"], 0)),
                    max(exposures, default=0.0),
                    sum(exposures),
                    -float(entry["rank_score"]),
                    -variation_scores.get(frozenset(entry["item_ids"]), 0.0),
                )

            try_pick(min(eligible, key=priority))

    pick_with_exposure_balance()

    message = ""
    if kind == "desi" and len(picked) < limit:
        message = f"Add more desi pieces (shalwar, dupatta, khussa…) for more {occasion} options."
    return {
        "recommendations": picked,
        "message": message,
        "candidates_checked": generated_candidate_count,
    }


def match_inspiration(
    inspiration_embedding: np.ndarray,
    items: Sequence[WardrobeItem],
    *,
    inspiration_color_hex: str | None = None,
    inspiration_color_hexes: Sequence[str] = (),
    inspiration_region_embeddings: Mapping[str, np.ndarray] | None = None,
    inspiration_region_palettes: Mapping[str, Sequence[str]] | None = None,
    inspiration_region_palette_names: Mapping[str, Sequence[str]] | None = None,
    inspiration_region_palette_weights: Mapping[str, Sequence[float]] | None = None,
    inspiration_silhouette: str = "unknown",
    inspiration_structure: str = "unknown",
    inspiration_garments: Mapping[str, str] | None = None,
    inspiration_formality: float | None = None,
    inspiration_style: str | None = None,
    inspiration_layering_slots: Sequence[str] = (),
    feedback: FeedbackProfile | None = None,
    per_category: int = 3,
    close_match_threshold: float = MIN_INSPIRATION_MATCH_SIMILARITY,
) -> dict:
    """Rank pieces and structurally valid outfits against an inspiration look."""
    from inference.inspiration_features import normalize_color_family

    query = inspiration_embedding / max(float(np.linalg.norm(inspiration_embedding)), 1e-12)
    region_embeddings = {
        name: embedding / max(float(np.linalg.norm(embedding)), 1e-12)
        for name, embedding in (inspiration_region_embeddings or {}).items()
    }
    region_palettes = inspiration_region_palettes or {}
    region_palette_names = inspiration_region_palette_names or {}
    region_palette_weights = inspiration_region_palette_weights or {}
    detected_layers = set(inspiration_layering_slots)
    detected_garments = inspiration_garments or {}
    palette = list(dict.fromkeys(
        color for color in [*inspiration_color_hexes, inspiration_color_hex]
        if color
    ))

    def lab(hex_color: str) -> tuple[float, float, float]:
        red, green, blue = (channel / 255.0 for channel in _hex_rgb(hex_color))

        def linear(channel: float) -> float:
            return ((channel + 0.055) / 1.055) ** 2.4 if channel > 0.04045 else channel / 12.92

        red, green, blue = linear(red), linear(green), linear(blue)
        x = (0.4124564 * red + 0.3575761 * green + 0.1804375 * blue) / 0.95047
        y = 0.2126729 * red + 0.7151522 * green + 0.0721750 * blue
        z = (0.0193339 * red + 0.1191920 * green + 0.9503041 * blue) / 1.08883

        def pivot(value: float) -> float:
            return value ** (1 / 3) if value > 0.008856 else 7.787 * value + 16 / 116

        x, y, z = pivot(x), pivot(y), pivot(z)
        return 116 * y - 16, 500 * (x - y), 200 * (y - z)

    def color_fit(item: WardrobeItem, region: str) -> float:
        target_palette = list(region_palettes.get(region, ()))
        if not target_palette:
            target_palette = list(region_palettes.get("whole", ())) or palette
        if not target_palette:
            return 0.5
        weights = np.asarray(
            region_palette_weights.get(region, ()),
            dtype=np.float64,
        )
        if weights.size != len(target_palette) or float(weights.sum()) <= 0:
            weights = np.full(len(target_palette), 1.0 / len(target_palette))
        else:
            weights = weights / weights.sum()
        item_palette = list(item.color_palette_hexes) or [item.color_hex]
        item_weights = np.asarray(item.color_palette_weights, dtype=np.float64)
        if item_weights.size != len(item_palette) or float(item_weights.sum()) <= 0:
            item_weights = np.full(len(item_palette), 1.0 / len(item_palette))
        else:
            item_weights = item_weights / item_weights.sum()
        distances = np.asarray([
            [
                float(np.linalg.norm(np.asarray(lab(item_hex)) - lab(target_hex)))
                for item_hex in item_palette
            ]
            for target_hex in target_palette
        ])
        color_similarities = np.exp(-distances / 35.0)
        target_to_item = np.max(color_similarities, axis=1)
        item_to_target = np.max(color_similarities, axis=0)
        palette_fit = 0.5 * float(np.dot(weights, target_to_item))
        palette_fit += 0.5 * float(np.dot(item_weights, item_to_target))
        target_dominant_index = int(np.argmax(weights))
        item_dominant_index = int(np.argmax(item_weights))
        dominant_fit = float(
            color_similarities[target_dominant_index, item_dominant_index]
        )

        target_names = list(region_palette_names.get(region, ()))
        if not target_names:
            target_names = list(region_palette_names.get("whole", ()))
        item_names = [
            *item.color_palette_names,
            item.color_name or "",
            item.db_color or "",
        ]
        if target_names and any(item_names):
            target_families = {
                family
                for name in target_names
                for family in normalize_color_family(name)
            }
            item_families = {
                family
                for name in item_names
                for family in normalize_color_family(name)
            }
            name_fit = float(bool(target_families & item_families))
            score = 0.60 * palette_fit + 0.30 * dominant_fit + 0.10 * name_fit
        else:
            score = 0.65 * palette_fit + 0.35 * dominant_fit

        if region == "upper" and _inspiration_role(item) == "top":
            target_names = list(region_palette_names.get(region, ()))
            if not target_names:
                target_names = list(region_palette_names.get("whole", ()))
            if target_names:
                dominant_index = int(np.argmax(weights))
                if dominant_index < len(target_names) and weights[dominant_index] >= 0.30:
                    target_families = set(
                        normalize_color_family(target_names[dominant_index])
                    )
                    item_families = set(normalize_color_family(
                        " ".join((
                            item.db_color or "",
                            item.color_name or "",
                            item.label,
                        ))
                    ))
                    if target_families & item_families:
                        score = max(score, 0.94)
                    elif item.db_color or item.color_name:
                        score = min(score, 0.36)
        return score

    def category_fit(item: WardrobeItem) -> float:
        role = _inspiration_role(item)
        text = _normalize(
            f"{item.category_name} {item.label} {item.model_label or ''}"
        )
        target = _normalize(detected_garments.get(role or "", ""))
        target_terms = target.split()
        item_terms = text.split()
        target_is_phrase = bool(target_terms) and any(
            item_terms[index:index + len(target_terms)] == target_terms
            for index in range(len(item_terms) - len(target_terms) + 1)
        )
        if inspiration_structure == "one-piece":
            target = _normalize(detected_garments.get("one-piece", ""))
            target_terms = target.split()
            item_terms = text.split()
            target_is_phrase = bool(target_terms) and any(
                item_terms[index:index + len(target_terms)] == target_terms
                for index in range(len(item_terms) - len(target_terms) + 1)
            )
            if target and target_is_phrase:
                return 1.0
            return 0.85 if _is_one_piece_item(item) else 0.0
        if role in {"outerwear", "scarf", "optional"}:
            return 0.8
        if not target:
            return 0.75
        if target not in {"top", "tops", "bottom", "bottoms"} and target_is_phrase:
            return 1.0
        if role == "top":
            if target in {"top", "tops"}:
                if "shirt" in text.split():
                    return 0.80
                if "blouse" in text.split():
                    return 0.58
            shirt_target = any(
                cue in target for cue in ("shirt", "collar", "button")
            )
            if shirt_target:
                traditional_top = any(cue in text for cue in (
                    "kurti", "kameez", "kurta", "anarkali", "traditional",
                    "ethnic",
                ))
                if traditional_top:
                    return 0.0
                if any(cue in text for cue in (
                    "button down", "button up", "dress shirt", "collared shirt",
                    "formal shirt", "oxford shirt",
                )):
                    return 0.96
                if "shirt" in text.split():
                    return 0.82
                if "blouse" in text.split():
                    return 0.58
                if any(cue in text for cue in ("t shirt", "tshirt", "tee", "polo")):
                    return 0.18
                return 0.42
            if any(cue in target for cue in ("sweater", "cardigan")):
                if any(cue in text for cue in ("kurti", "kameez", "kurta", "dress")):
                    return 0.0
            if any(cue in target for cue in ("kurta", "kurti", "kameez")):
                if any(cue in text for cue in (
                    "button down", "dress shirt", "collared shirt", "t shirt",
                    "tshirt", "tee",
                )):
                    return 0.0
        if role == "bottom":
            if any(cue in target for cue in ("pant", "trouser")):
                if any(cue in text for cue in ("trouser", "pant", "slack")):
                    return 0.98
                if any(cue in text for cue in ("jean", "denim")):
                    return 0.82
                return 0.18
            if "skirt" in target:
                return 0.98 if "skirt" in text else 0.18
        return 0.55

    def item_region(item: WardrobeItem) -> str:
        role = _inspiration_role(item)
        if role in {"outerwear", "top"}:
            return "upper"
        if role == "bottom":
            return "lower"
        if role in {"scarf", "optional"}:
            if (
                role == "scarf"
                and "scarf" in detected_layers
                and "finishing" not in region_embeddings
                and "finishing" not in region_palettes
            ):
                return "upper"
            return "finishing"
        return "whole"

    def visual_fit(item: WardrobeItem, region: str) -> float:
        target = region_embeddings.get(region, query)
        embedding = item.embedding / max(float(np.linalg.norm(item.embedding)), 1e-12)
        return float(np.clip((float(np.dot(target, embedding)) + 1.0) / 2.0, 0.0, 1.0))

    def item_style_fit(item: WardrobeItem) -> float:
        target = _normalize(inspiration_style or "")
        if not target:
            return 0.5
        item_style = _normalize(item.style_name or "")
        if item_style in {"desi", "western", "fusion"}:
            if item_style == target:
                return 1.0
            if target == "fusion" and item_style in {"desi", "western"}:
                return 0.7
            return 0.15
        category = _normalize(item.category_name)
        ethnic = category in DESI_CORE_CATEGORIES or any(
            cue in _normalize(f"{item.label} {item.model_label or ''}")
            for cue in ("ethnic", "traditional", "kurta", "kameez", "shalwar", "lehenga", "saree")
        )
        if target == "desi":
            return 1.0 if ethnic else 0.25
        if target == "western":
            return 0.25 if ethnic else 1.0
        return 0.75 if ethnic else 0.65

    def item_formality_fit(item: WardrobeItem) -> float:
        if inspiration_formality is None:
            return 0.5
        return 1.0 - min(abs(float(item.formality) - inspiration_formality) / 3.0, 1.0)

    by_category: dict[str, list[dict]] = {}
    item_similarity_scores: dict[int, float] = {}
    for item in items:
        resolved = _inspiration_category(item)
        if not _item_allowed_for_inspiration_structure(
            item,
            inspiration_structure,
            detected_layers,
        ):
            continue
        if resolved is None:
            logger.debug(
                "Inspiration wardrobe item filtered before scoring: item_id=%s "
                "category=%r reason=unsupported_category",
                item.item_id,
                item.category_name,
            )
            continue
        item_embedding = item.embedding / max(
            float(np.linalg.norm(item.embedding)), 1e-12
        )
        region = item_region(item)
        clip_similarity = float(np.dot(
            region_embeddings.get(region, query), item_embedding
        ))
        color_score = color_fit(item, region)
        clip_score = float(np.clip((clip_similarity + 1.0) / 2.0, 0.0, 1.0))
        category_score = category_fit(item)
        if category_score <= 0.0:
            continue
        similarity = (
            0.28 * clip_score
            + 0.53 * color_score
            + 0.15 * category_score
            + 0.02 * item_formality_fit(item)
            + 0.02 * item_style_fit(item)
        )
        item_similarity_scores[item.item_id] = similarity
        by_category.setdefault(resolved, []).append({
            "item_id": item.item_id,
            "label": item.label,
            "category": resolved,
            "similarity": similarity,
            "color_score": color_score,
            "category_score": category_score,
            "clip_score": clip_score,
        })

    for entries in by_category.values():
        best_color_score = max(entry["color_score"] for entry in entries)
        for entry in entries:
            entry["color_eligible"] = (
                best_color_score < 0.72 or entry["color_score"] >= 0.20
            )

    candidates, _ = generate_candidates(items, (2, 3, 4))
    if len(candidates) >= MAX_CANDIDATES:
        logger.debug(
            "Inspiration generic candidate generation reached its cap (%d); "
            "all valid top-bottom pairs will also be evaluated directly.",
            MAX_CANDIDATES,
        )
    outfit_options = [
        (candidate["items"], candidate["template"]["style"])
        for candidate in candidates
        if _is_valid_inspiration_combo(candidate["items"], inspiration_style)
        and _matches_inspiration_structure(
            candidate["items"],
            inspiration_structure,
            detected_layers,
        )
    ]
    seen_option_keys = {
        frozenset(item.item_id for item in combo)
        for combo, _ in outfit_options
    }

    def add_inspiration_option(combo: Sequence[WardrobeItem]) -> None:
        key = frozenset(item.item_id for item in combo)
        if key in seen_option_keys:
            return
        if not _matches_inspiration_structure(
            combo,
            inspiration_structure,
            detected_layers,
        ):
            return
        if not _is_valid_inspiration_combo(combo, inspiration_style):
            logger.debug(
                "Inspiration outfit candidate rejected by structural validation: "
                "item_ids=%s style=%s",
                sorted(key),
                inspiration_style,
            )
            return
        is_desi = any(
            _normalize(item.category_name) in DESI_CORE_CATEGORIES
            for item in combo
        )
        style = (
            _normalize(inspiration_style)
            if _normalize(inspiration_style or "") in {"desi", "western", "fusion"}
            else next(
                (
                    _normalize(item.style_name)
                    for item in combo
                    if _normalize(item.style_name or "") in {"desi", "western", "fusion"}
                ),
                "desi" if is_desi else "western",
            )
        )
        outfit_options.append((tuple(combo), style))
        seen_option_keys.add(key)

    for item in items:
        if _is_one_piece_item(item) and _is_valid_inspiration_combo(
            [item],
            inspiration_style,
        ):
            add_inspiration_option((item,))

    tops = [item for item in items if _inspiration_role(item) == "top"]
    bottoms = [item for item in items if _inspiration_role(item) == "bottom"]
    for top in tops:
        for bottom in bottoms:
            add_inspiration_option((top, bottom))

    base_combinations = [
        (item,) for item in items if _is_one_piece_item(item)
    ]
    base_combinations.extend((top, bottom) for top in tops for bottom in bottoms)
    available_layer_options: dict[str, list[WardrobeItem]] = {}
    for layer_slot in detected_layers:
        layer_options = sorted(
            (
                item for item in items
                if _inspiration_layer_slot(item) == layer_slot
                and item_similarity_scores.get(item.item_id, 0.0)
                >= close_match_threshold
            ),
            key=lambda item: item_similarity_scores[item.item_id],
            reverse=True,
        )[:MAX_INSPIRATION_MATCHES_PER_SLOT]
        if layer_options:
            available_layer_options[layer_slot] = layer_options
        else:
            logger.debug(
                "Detected inspiration layer has no close wardrobe candidate: "
                "slot=%s threshold=%.2f",
                layer_slot,
                close_match_threshold,
            )
    required_layer_slots = set(available_layer_options)
    missing_layering_slots = sorted(detected_layers - required_layer_slots)
    for base in base_combinations:
        for selected_layers in product(
            *(available_layer_options[slot] for slot in sorted(required_layer_slots))
        ) if required_layer_slots else [()]:
            add_inspiration_option((*base, *selected_layers))

    if "finishing" in region_embeddings or "finishing" in region_palettes:
        finishing_items = [
            item for item in items
            if _inspiration_category(item) in FINISHING_CATEGORIES
            and _inspiration_category(item) != "outerwear"
        ]
        if inspiration_silhouette == "full_body":
            base_combinations = [
                (item,) for item in items if _is_one_piece_item(item)
            ]
        elif inspiration_silhouette == "separates":
            base_combinations = [
                (top, bottom)
                for top in tops
                for bottom in bottoms
            ]
        else:
            base_combinations = []
        for base in base_combinations:
            for finishing_item in finishing_items:
                add_inspiration_option((*base, finishing_item))

    feedback = feedback or FeedbackProfile()

    def score_combo(combo: Sequence[WardrobeItem], style: str) -> float:
        core_items = [
            item for item in combo
            if _inspiration_role(item) in {"top", "bottom", "one-piece", "outerwear"}
        ] or list(combo)
        finishing_items = [
            item for item in combo
            if _inspiration_category(item) in FINISHING_CATEGORIES
            and _inspiration_category(item) != "outerwear"
        ]
        mean_embedding = np.mean([item.embedding for item in core_items], axis=0)
        norm = float(np.linalg.norm(mean_embedding))
        whole_look_fit = (
            (float(np.dot(query, mean_embedding / norm)) + 1.0) / 2.0
            if norm > 0 else 0.0
        )
        slot_visual_fit = float(np.mean([
            visual_fit(item, item_region(item)) for item in core_items
        ]))
        palette_fit = float(np.mean([
            color_fit(item, item_region(item)) for item in core_items
        ]))
        finishing_fit = (
            float(np.mean([
                0.5 * (
                    visual_fit(item, "finishing")
                    + color_fit(item, "finishing")
                )
                for item in finishing_items
            ]))
            if finishing_items and "finishing" in region_palettes
            else 0.0
        )
        formality_fit = (
            1.0 - min(abs(float(np.mean([item.formality for item in combo]))
                          - inspiration_formality) / 3.0, 1.0)
            if inspiration_formality is not None else 0.5
        )
        roles = {_inspiration_role(item) for item in combo}
        has_full_body = "one-piece" in roles
        has_separates = "top" in roles and "bottom" in roles
        if inspiration_structure == "one-piece":
            silhouette_fit = 1.0 if has_full_body else 0.0
        elif inspiration_structure == "two-piece":
            silhouette_fit = 1.0 if has_separates else 0.0
        elif inspiration_silhouette == "full_body":
            silhouette_fit = 1.0 if has_full_body else 0.15 if has_separates else 0.35
        elif inspiration_silhouette == "separates":
            silhouette_fit = (
                1.0 if has_separates and not has_full_body
                else 0.15 if has_full_body
                else 0.35
            )
        else:
            silhouette_fit = 0.5
        normalized_style = _normalize(style)
        normalized_inspiration_style = _normalize(inspiration_style or "")
        style_fit = (
            1.0 if normalized_style == normalized_inspiration_style
            else 0.7 if normalized_inspiration_style == "fusion"
            and normalized_style in {"desi", "western"}
            else 0.0 if normalized_inspiration_style and normalized_style
            else 0.5
        )
        reference_score = (
            0.10 * whole_look_fit
            + 0.24 * slot_visual_fit
            + 0.24 * palette_fit
            + 0.08 * formality_fit
            + 0.10 * style_fit
            + 0.12 * silhouette_fit
            + 0.12 * finishing_fit
        )
        from inference.fashion_compatibility import assess_fashion_compatibility
        from inference.stylista_recommender import harmony

        resolved_categories = [
            _inspiration_category(item) or "" for item in combo
        ]
        category_names = [
            "Outerwear" if category == "outerwear" else item.category_name
            for item, category in zip(combo, resolved_categories)
        ]
        fashion_fit = assess_fashion_compatibility(
            category_names,
            resolved_categories,
            item_labels=[item.label for item in combo],
            item_styles=[item.style_name for item in combo],
            model_labels=[item.model_label for item in combo],
        )
        fusion_inspiration = _normalize(inspiration_style or "") == "fusion"
        if fashion_fit.hard_issues and not fusion_inspiration:
            return 0.0
        fashion_score = 0.62 if fashion_fit.hard_issues else fashion_fit.score
        pairs = list(combinations(combo, 2))
        color_harmony = float(np.mean([
            harmony(
                _hex_rgb((first.color_palette_hexes or (first.color_hex,))[0]),
                _hex_rgb((second.color_palette_hexes or (second.color_hex,))[0]),
            )[0]
            for first, second in pairs
        ])) if pairs else 0.75
        pair_embedding_fit = float(np.mean([
            (float(np.dot(
                first.embedding / max(float(np.linalg.norm(first.embedding)), 1e-12),
                second.embedding / max(float(np.linalg.norm(second.embedding)), 1e-12),
            )) + 1.0) / 2.0
            for first, second in pairs
        ])) if pairs else 0.5
        internal_compatibility = (
            0.45 * color_harmony
            + 0.45 * fashion_score
            + 0.10 * pair_embedding_fit
        )
        score = 0.72 * reference_score + 0.28 * internal_compatibility
        item_ids = frozenset(item.item_id for item in combo)
        if item_ids in feedback.disliked:
            score -= 0.35
        score -= min(
            0.6,
            0.3 * sum(item.item_id in feedback.item_dislikes for item in combo),
        )
        score += float(np.clip(
            preference_adjustment(
                combo,
                "",
                style,
                [_inspiration_category(item) or "" for item in combo],
                feedback,
            ),
            -0.04,
            0.04,
        ))
        return score

    ranked_outfits = []
    for combo, style in outfit_options:
        combo_layers = {
            layer_slot
            for item in combo
            if (layer_slot := _inspiration_layer_slot(item)) is not None
        }
        if not required_layer_slots.issubset(combo_layers):
            continue
        score = score_combo(combo, style)
        if score >= MIN_INSPIRATION_OUTFIT_SCORE:
            ranked_outfits.append((
                score,
                [item.item_id for item in combo],
                style,
            ))

    not_disliked = [
        option for option in ranked_outfits
        if frozenset(option[1]) not in feedback.disliked
        and not any(item_id in feedback.item_dislikes for item_id in option[1])
    ]
    if not_disliked:
        ranked_outfits = not_disliked
    best_option = max(ranked_outfits, default=(0.0, [], ""), key=lambda option: option[0])
    suggested = best_option[1]
    suggested_style = best_option[2]
    ranked_groups: list[tuple[str, list[dict]]] = []
    for category, entries in by_category.items():
        ranked_entries = sorted(
            (entry for entry in entries if entry["color_eligible"]),
            key=lambda entry: entry["similarity"],
            reverse=True,
        )
        if not ranked_entries:
            continue
        ranked_groups.append((category, ranked_entries))

    def match_slot(category: str) -> str:
        if category in TOP_INSPIRATION_CATEGORIES | {"outerwear"}:
            return "upper"
        if category in BOTTOM_INSPIRATION_CATEGORIES:
            return "lower"
        if category in {"all-body", "dresses", "gown", "suit"}:
            return "whole"
        return "finishing"

    per_slot_limit = min(
        max(1, per_category),
        MAX_INSPIRATION_MATCHES_PER_SLOT,
    )
    selected_by_category: dict[str, set[int]] = {}
    selected_by_slot: dict[str, int] = {}
    ranked_matches = sorted(
        (
            (entry["similarity"], category, entry)
            for category, entries in ranked_groups
            for entry in entries
            if entry["similarity"] >= close_match_threshold
        ),
        key=lambda candidate: candidate[0],
        reverse=True,
    )
    selected_total = 0
    for _, category, entry in ranked_matches:
        if selected_total >= MAX_INSPIRATION_MATCHES_TOTAL:
            break
        slot = match_slot(category)
        if selected_by_slot.get(slot, 0) >= per_slot_limit:
            continue
        selected_by_category.setdefault(category, set()).add(entry["item_id"])
        selected_by_slot[slot] = selected_by_slot.get(slot, 0) + 1
        selected_total += 1

    groups = []
    for category, ranked_entries in ranked_groups:
        selected_ids = selected_by_category.get(category)
        if not selected_ids:
            continue
        matches = [
            {**entry, "match_type": "close_match"}
            for entry in ranked_entries
            if entry["item_id"] in selected_ids
        ]
        if not matches:
            continue
        best_similarity = max(entry["similarity"] for entry in matches)
        groups.append({
            "category": category,
            "best_similarity": best_similarity,
            "has_close_match": True,
            "matches": matches,
        })
    groups.sort(key=lambda group: group["best_similarity"], reverse=True)
    return {
        "groups": groups,
        "suggested_outfit_item_ids": suggested,
        "detected_layering_slots": sorted(detected_layers),
        "missing_layering_slots": missing_layering_slots,
        "diagnostics": [
            {
                "item_id": entry["item_id"],
                "label": entry["label"],
                "category": category,
                "color_score": round(entry["color_score"], 4),
                "category_score": round(entry["category_score"], 4),
                "clip_score": round(entry["clip_score"], 4),
                "total_score": round(entry["similarity"], 4),
                "eligible": bool(entry["color_eligible"]),
            }
            for category, entries in by_category.items()
            for entry in entries
        ],
    }


def zero_shot_category(
    image_embedding: np.ndarray,
    category_names: Sequence[str],
    text_embedder: Callable[[Sequence[str]], np.ndarray],
) -> list[dict]:
    """Rank category names for one image with CLIP zero-shot prompts."""
    prompts = [f"a photo of a {name.lower()}, a piece of clothing" for name in category_names]
    text = text_embedder(prompts)
    logits = 100.0 * text @ (image_embedding / max(float(np.linalg.norm(image_embedding)), 1e-12))
    logits = logits - logits.max()
    probs = np.exp(logits) / np.exp(logits).sum()
    ranked = sorted(zip(category_names, probs), key=lambda pair: pair[1], reverse=True)
    return [{"category_name": name, "confidence": float(p)} for name, p in ranked]
