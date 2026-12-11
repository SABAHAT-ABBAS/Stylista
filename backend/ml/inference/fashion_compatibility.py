"""Explainable compatibility rules for garment types and styling context."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence


TRADITIONAL_CUES = (
    "anarkali", "churidar", "desi", "dhoti", "dupatta", "ethnic", "kameez",
    "khussa", "kurta", "kurtas", "kurti", "kurtis", "lehenga", "nehru",
    "pakistani", "saree", "salwar", "salwars", "shalwar", "shalwars",
    "sherwani", "traditional",
)
WESTERN_CUES = (
    "blazer", "button down", "cardigan", "chino", "coat", "denim", "dress shirt",
    "jacket", "jean", "jeans", "oxford", "pant", "pants", "shorts", "sneaker",
    "t shirt", "tee", "trouser", "trousers", "western",
)
FUSION_CUES = (
    "desi western", "fusion", "indo western", "traditional western",
)
FORMAL_CUES = (
    "business", "dress shirt", "formal", "office", "smart casual", "tailored",
)

MODEL_TOP_CUES = {
    "western_shirt": ("men shirts polos", "women blouses shirts"),
    "casual_top": (
        "men tees tanks", "women graphic tees", "women tees tanks",
        "men sweatshirts hoodies", "women sweatshirts hoodies",
        "men sweaters", "women sweaters",
    ),
}
MODEL_BOTTOM_CUES = {
    "western_bottom": ("men pants", "women pants"),
    "casual_bottom": (
        "men denim", "women denim", "men shorts", "women shorts",
        "women leggings", "women skirts",
    ),
}
MODEL_TRADITIONAL_BOTTOM_CUES = (
    "leggings and salwars", "palazzos", "petticoats",
)
MODEL_WESTERN_LAYER_CUES = (
    "men jackets vests", "women cardigans", "women jackets coats",
)


@dataclass(frozen=True)
class GarmentProfile:
    role: str
    kind: str
    context: str
    explicit_fusion: bool


@dataclass(frozen=True)
class PairRule:
    top_kinds: frozenset[str]
    bottom_kinds: frozenset[str]
    score: float
    hard_reject: bool = False
    message: str = ""


@dataclass(frozen=True)
class CompatibilityAssessment:
    score: float
    hard_issues: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


PAIR_RULES = (
    PairRule(
        frozenset({"western_shirt", "formal_shirt"}),
        frozenset({"traditional_bottom"}),
        0.0,
        hard_reject=True,
        message=(
            "A Western button-down or formal shirt is not a suitable default "
            "match for traditional bottoms. Choose a Western bottom or an "
            "explicitly fusion-styled piece."
        ),
    ),
    PairRule(
        frozenset({"blouse", "formal_blouse"}),
        frozenset({"traditional_bottom"}),
        0.96,
    ),
    PairRule(
        frozenset({"formal_blouse"}),
        frozenset({"formal_bottom", "western_bottom"}),
        0.94,
    ),
    PairRule(
        frozenset({"formal_blouse"}),
        frozenset({"casual_bottom"}),
        0.72,
        message="The formal blouse and casual bottom differ in dress level.",
    ),
    PairRule(
        frozenset({"traditional_top"}),
        frozenset({"traditional_bottom"}),
        1.0,
    ),
    PairRule(
        frozenset({"formal_shirt"}),
        frozenset({"formal_bottom"}),
        1.0,
    ),
    PairRule(
        frozenset({"western_shirt", "formal_shirt"}),
        frozenset({"western_bottom", "formal_bottom"}),
        0.97,
    ),
    PairRule(
        frozenset({"western_shirt", "casual_top"}),
        frozenset({"casual_bottom"}),
        0.94,
    ),
    PairRule(
        frozenset({"casual_top"}),
        frozenset({"western_bottom"}),
        0.92,
    ),
    PairRule(
        frozenset({"formal_top"}),
        frozenset({"formal_bottom"}),
        0.96,
    ),
    PairRule(
        frozenset({"traditional_top"}),
        frozenset({"formal_bottom", "western_bottom"}),
        0.82,
        message="A traditional top can work with tailored trousers; check the cut and length for a cohesive look.",
    ),
    PairRule(
        frozenset({"traditional_top"}),
        frozenset({"casual_bottom"}),
        0.72,
        message="This mixes traditional and casual pieces; a clear fusion style helps it feel intentional.",
    ),
    PairRule(
        frozenset({"casual_top"}),
        frozenset({"traditional_bottom"}),
        0.58,
        message="A casual Western top with a traditional bottom is a fusion look; prefer a clearly styled fusion pairing.",
    ),
    PairRule(
        frozenset({"formal_shirt", "formal_top"}),
        frozenset({"casual_bottom"}),
        0.66,
        message="The formal top and casual bottom differ in dress level.",
    ),
    PairRule(
        frozenset({"casual_top"}),
        frozenset({"formal_bottom"}),
        0.72,
        message="The casual top and formal bottom differ in dress level.",
    ),
    PairRule(
        frozenset({"generic_top"}),
        frozenset({"traditional_bottom"}),
        0.72,
        message="The top's style is unclear for a traditional bottom; prefer a traditional or explicitly fusion-styled top.",
    ),
    PairRule(
        frozenset({"generic_top"}),
        frozenset({"formal_bottom"}),
        0.78,
    ),
    PairRule(
        frozenset({"generic_top"}),
        frozenset({"western_bottom", "casual_bottom"}),
        0.86,
    ),
)


def _normalize(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _has_any(text: str, cues: Sequence[str]) -> bool:
    padded = f" {_normalize(text)} "
    return any(f" {_normalize(cue)} " in padded for cue in cues)


def classify_garment(
    category_name: str,
    resolved_category: str,
    item_label: str = "",
    item_style: str | None = None,
    model_label: str | None = None,
) -> GarmentProfile:
    category = _normalize(category_name)
    item_text = " ".join(
        _normalize(value) for value in (category_name, item_label, item_style) if value
    )
    text = " ".join(
        part
        for part in (item_text, _normalize(model_label))
        if part
    )
    fusion = _has_any(text, FUSION_CUES)
    traditional = _has_any(text, TRADITIONAL_CUES) or category in {
        "kurti", "kameez", "shalwar", "shalwar kameez", "lehenga", "saree",
        "saree blouse", "sherwani", "khussa", "palazzo", "dhoti pants",
    }
    western = _has_any(text, WESTERN_CUES) or (
        resolved_category == "outerwear"
        and any(_has_any(model_label or "", (cue,)) for cue in MODEL_WESTERN_LAYER_CUES)
    )
    formal = _has_any(item_text, FORMAL_CUES)

    if resolved_category == "tops":
        if _has_any(text, ("kurti", "kameez", "kurta", "anarkali", "traditional", "ethnic")):
            kind = "traditional_top"
        elif _has_any(item_text, ("blouse", "blouses")):
            kind = "formal_blouse" if formal else "blouse"
        elif formal and _has_any(item_text, ("shirt", "shirts")):
            kind = "formal_shirt"
        elif _has_any(
            item_text,
            ("t shirt", "tshirt", "tee", "tees", "polo", "polos", "hoodie", "sweatshirt"),
        ):
            kind = "casual_top"
        elif _has_any(
            item_text,
            ("button down", "oxford shirt", "western shirt", "collared shirt"),
        ):
            kind = "western_shirt"
        elif any(
            _has_any(model_label or "", (cue,))
            for cue in MODEL_TOP_CUES["western_shirt"]
        ):
            kind = "western_shirt"
        elif any(
            _has_any(model_label or "", (cue,))
            for cue in MODEL_TOP_CUES["casual_top"]
        ):
            kind = "casual_top"
        elif _has_any(item_text, ("sweater", "cardigan", "knitwear")):
            kind = "casual_top"
        elif formal:
            kind = "formal_top"
        else:
            kind = "generic_top"
        context = "traditional" if kind == "traditional_top" else (
            "western" if western or kind in {"western_shirt", "formal_shirt", "casual_top", "formal_top"}
            else "neutral"
        )
        return GarmentProfile("top", kind, "fusion" if fusion else context, fusion)

    if resolved_category == "bottoms":
        if (
            _has_any(
                text,
                (
                    "shalwar", "shalwars", "salwar", "salwars", "churidar",
                    "dhoti", "lehenga", "petticoat", "petticoats",
                ),
            )
            or any(
                _has_any(model_label or "", (cue,))
                for cue in MODEL_TRADITIONAL_BOTTOM_CUES
            )
        ):
            kind = "traditional_bottom"
        elif formal and _has_any(
            item_text,
            (
                "trouser", "trousers", "slack", "slacks", "pant", "pants",
                "chino", "chinos", "skirt",
            ),
        ):
            kind = "formal_bottom"
        elif _has_any(
            item_text,
            (
                "jean", "jeans", "denim", "shorts", "jogger", "joggers",
                "legging", "leggings", "cargo", "cargos", "skirt",
            ),
        ):
            kind = "casual_bottom"
        elif _has_any(
            item_text,
            ("trouser", "trousers", "slack", "slacks", "chino", "chinos", "pant", "pants"),
        ):
            kind = "western_bottom"
        elif any(
            _has_any(model_label or "", (cue,))
            for cue in MODEL_BOTTOM_CUES["casual_bottom"]
        ):
            kind = "casual_bottom"
        elif any(
            _has_any(model_label or "", (cue,))
            for cue in MODEL_BOTTOM_CUES["western_bottom"]
        ):
            kind = "western_bottom"
        else:
            kind = "generic_bottom"
        context = "traditional" if kind == "traditional_bottom" else (
            "western" if western or kind in {"formal_bottom", "western_bottom", "casual_bottom"}
            else "neutral"
        )
        return GarmentProfile("bottom", kind, "fusion" if fusion else context, fusion)

    context = "fusion" if fusion else (
        "traditional" if traditional else "western" if western else "neutral"
    )
    return GarmentProfile(resolved_category, resolved_category, context, fusion)


def assess_fashion_compatibility(
    category_names: Sequence[str],
    resolved_categories: Sequence[str],
    item_labels: Sequence[str] | None = None,
    item_styles: Sequence[str | None] | None = None,
    model_labels: Sequence[str | None] | None = None,
) -> CompatibilityAssessment:
    """Assess garment type and context; dress-level consistency is scored separately."""
    labels = item_labels or category_names
    styles = item_styles or [None] * len(category_names)
    models = model_labels or [None] * len(category_names)
    profiles = [
        classify_garment(category, resolved, label, style, model)
        for category, resolved, label, style, model in zip(
            category_names, resolved_categories, labels, styles, models
        )
    ]
    tops = [profile for profile in profiles if profile.role == "top"]
    bottoms = [profile for profile in profiles if profile.role == "bottom"]
    score = 1.0
    hard_issues: list[str] = []
    notes: list[str] = []
    for top in tops:
        for bottom in bottoms:
            rule = next(
                (
                    candidate
                    for candidate in PAIR_RULES
                    if top.kind in candidate.top_kinds
                    and bottom.kind in candidate.bottom_kinds
                ),
                None,
            )
            if rule is None:
                pair_score = (
                    0.68
                    if top.context != "neutral"
                    and bottom.context != "neutral"
                    and top.context != bottom.context
                    else 0.84
                )
                message = ""
                hard_reject = False
            else:
                pair_score = rule.score
                message = rule.message
                hard_reject = rule.hard_reject

            explicit_fusion = top.explicit_fusion or bottom.explicit_fusion
            if hard_reject and explicit_fusion:
                pair_score = 0.62
                hard_reject = False
                message = (
                    "This is a cross-cultural pairing; keep the fusion styling "
                    "intentional and cohesive."
                )

            score = min(score, pair_score)
            if hard_reject and message:
                hard_issues.append(message)
            elif pair_score < 0.8 and message:
                notes.append(message)

    core_profiles = [
        profile
        for profile in profiles
        if profile.role in {"top", "bottom", "all-body"}
        and profile.context not in {"neutral", "fusion"}
    ]
    layer_profiles = [profile for profile in profiles if profile.role == "outerwear"]
    for layer in layer_profiles:
        if layer.context not in {"traditional", "western"}:
            continue
        if any(core.context != layer.context for core in core_profiles):
            explicit_fusion = layer.explicit_fusion or any(
                profile.explicit_fusion
                for profile in profiles
                if profile.role in {"top", "bottom", "all-body"}
            )
            layer_score = 0.86 if explicit_fusion else 0.76
            score = min(score, layer_score)
            notes.append(
                "The outer layer and main outfit use different fashion contexts; "
                "check the layer's cut and formality so it feels intentional."
            )

    if not tops or not bottoms:
        score = min(score, 0.82)

    return CompatibilityAssessment(
        score=max(0.0, min(1.0, score)),
        hard_issues=tuple(dict.fromkeys(hard_issues)),
        notes=tuple(dict.fromkeys(notes)),
    )
