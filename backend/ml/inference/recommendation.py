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
from itertools import combinations, islice, product
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from inference.aggregation import aggregate_outfit_features
from inference.category_inference import CategoryInferenceError, resolve_category
from inference.structural_validation import validate_outfit_structure

# Pieces that can be added on top of a complete base outfit.
EXTRA_CATEGORIES = ("shoes", "outerwear", "scarves", "bags")
MAX_CANDIDATES = 600
MAX_ITEM_REPEATS = 2

OCCASION_PROMPTS: dict[str, str] = {
    "Casual": "a casual everyday outfit",
    "University": "a comfortable casual outfit for university classes",
    "Office": "a smart professional office outfit",
    "Formal": "an elegant formal outfit",
    "Party": "a stylish party outfit",
    "Wedding": "a festive embellished wedding outfit",
    "Daily Wear": "a simple everyday outfit",
    "Festive": "a festive traditional Pakistani outfit for Eid",
    "Travel": "a comfortable travel outfit",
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
CASUAL_OCCASION_WORDS = ("travel", "university", "uni", "college", "gym", "casual", "office", "work", "class")


def occasion_kind(occasion: str | None) -> str | None:
    """'desi' / 'casual' / None for built-in and custom (user-typed) occasions."""
    if not occasion:
        return None
    text = occasion.lower()
    if occasion in DESI_FRIENDLY_OCCASIONS or any(w in text for w in DESI_OCCASION_WORDS):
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


@dataclass
class OccasionVote:
    occasion: str
    item_key: frozenset[int]
    suitable: bool
    template: str | None = None
    style: str | None = None
    category_key: str | None = None


@dataclass
class FeedbackProfile:
    liked: set[frozenset[int]] = field(default_factory=set)
    disliked: set[frozenset[int]] = field(default_factory=set)
    occasion_votes: list[OccasionVote] = field(default_factory=list)

    def item_affinity(self) -> dict[int, float]:
        affinity: dict[int, float] = {}
        for combo in self.liked:
            for item_id in combo:
                affinity[item_id] = affinity.get(item_id, 0.0) + 1.0
        for combo in self.disliked:
            for item_id in combo:
                affinity[item_id] = affinity.get(item_id, 0.0) - 1.0
        return affinity


def _normalize(name: str) -> str:
    return " ".join(str(name).strip().lower().replace("-", " ").split())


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
        names, resolved, item_labels=labels, require_complete=True
    )["is_valid"]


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

    for template in _templates():
        required = [
            [entry for role in roles for entry in by_role.get(role, [])]
            for _, roles in template["required"]
        ]
        if any(not options for options in required):
            continue
        for chosen in islice(product(*required), 400):
            parts = {slot: entry for (slot, _), entry in zip(template["required"], chosen)}
            _add(template, parts)
            # Greedy optional pieces, as in the V4 recommender: add the best
            # option for each slot if it does not lower the outfit score.
            base, _, _ = score_outfit(parts, template)
            for slot, roles in template["optional"]:
                options = [entry for role in roles for entry in by_role.get(role, [])]
                best, best_score = None, base - 0.015
                for option in options:
                    trial = {**parts, slot: option}
                    score, _, _ = score_outfit(trial, template)
                    if score > best_score and _is_valid(tuple(p["_item"] for p in trial.values())):
                        best, best_score = option, score
                if best is not None:
                    parts = {**parts, slot: best}
                    base = best_score
                    _add(template, parts)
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
    if occasion in OCCASION_FORMALITY:
        return OCCASION_FORMALITY[occasion]
    kind = occasion_kind(occasion)
    return 2.0 if kind == "desi" else 0.0 if kind == "casual" else 1.0


OCCASION_FORMALITY: dict[str, float] = {
    "Casual": 0, "University": 0, "Daily Wear": 0, "Travel": 0,
    "Office": 1, "Formal": 1.5, "Party": 1.5, "Festive": 2, "Wedding": 2.5, "Other": 1,
}


def _occasion_scores(
    combos: Sequence[Sequence[WardrobeItem]],
    occasion: str | None,
    text_embedder: Callable[[Sequence[str]], np.ndarray] | None,
) -> np.ndarray:
    """Relative occasion fit in [-1, 1] per combo (0 when no occasion)."""
    if not occasion or not combos:
        return np.zeros(len(combos))
    scores = np.zeros(len(combos))
    if text_embedder is not None:
        prompt = OCCASION_PROMPTS.get(occasion, f"an outfit for {occasion}")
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
    target = _target_formality(occasion)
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
        if vote.occasion.lower() != occasion.lower():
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


def recommend_outfits(
    items: Sequence[WardrobeItem],
    predict_fn: Callable[[Mapping[str, float | int | None]], dict],
    *,
    occasion: str | None = None,
    feedback: FeedbackProfile | None = None,
    text_embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
    max_results: int = 5,
    piece_counts: Iterable[int] = (2, 3, 4),
) -> dict:
    from inference.stylista_recommender import score_outfit

    feedback = feedback or FeedbackProfile()
    candidates, groups = generate_candidates(items, piece_counts)
    candidates = [
        candidate
        for candidate in candidates
        if frozenset(item.item_id for item in candidate["items"]) not in feedback.disliked
    ]
    if not candidates:
        message = missing_pieces_message(groups) or (
            "No new valid combinations are available. Add more clothes or "
            "reset your dislikes."
        )
        return {"recommendations": [], "message": message, "candidates_checked": 0}

    combos = [candidate["items"] for candidate in candidates]
    occasion_fit = _occasion_scores(combos, occasion, text_embedder)
    affinity = feedback.item_affinity()
    kind = occasion_kind(occasion)
    has_desi_option = any(c["template"]["style"] == "desi" for c in candidates)

    scored = []
    for index, candidate in enumerate(candidates):
        combo = candidate["items"]
        template = candidate["template"]
        rule_score, _, rule_reasons = score_outfit(candidate["parts"], template)
        resolved = [_resolve(item) or "" for item in combo]
        features = aggregate_outfit_features(
            np.stack([item.embedding for item in combo]),
            [{"color_1_hex": item.color_hex} for item in combo],
            resolved,
        )
        prediction = predict_fn(features)
        probability = float(prediction["score"])
        key = frozenset(item.item_id for item in combo)
        feedback_bonus = 0.15 if key in feedback.liked else 0.0
        feedback_bonus += float(
            np.clip(sum(affinity.get(item.item_id, 0.0) for item in combo) * 0.04, -0.2, 0.2)
        )
        style = template["style"]
        learned, excluded = _occasion_learning(
            occasion, key, template["name"], style, category_key(resolved),
            feedback.occasion_votes,
        )
        if excluded:
            continue
        dress_code = 0.0
        if kind == "desi" and has_desi_option:
            dress_code = 0.2 if style == "desi" else -0.4 if style == "western" else 0.0
        rank = (
            0.5 * rule_score
            + 0.2 * probability
            + 0.35 * float(occasion_fit[index])
            + dress_code
            + learned
            + feedback_bonus
        )
        reasons = [reason[0].upper() + reason[1:] + "." for reason in rule_reasons[:3]]
        if prediction["compatibility_class"] == 1:
            reasons.append("Compatibility model predicts these pieces work together.")
        if occasion and occasion_fit[index] > 0.3:
            reasons.append(f"Looks like a good fit for {occasion}.")
        if feedback_bonus > 0:
            reasons.append("Matches outfits you liked before.")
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
            "look_signature": tuple(sorted(
                (
                    str(item.item_id) if i == 0
                    else f"{item.category_name}:{item.color_name or item.color_hex[:3]}"
                    for i, item in enumerate(combo)
                ),
            )),
            "rank_score": rank,
            "reasons": reasons,
        })

    if kind == "desi" and any(e["style"] != "western" for e in scored):
        scored = [e for e in scored if e["style"] != "western"]
    if not scored:
        return {
            "recommendations": [],
            "message": (
                f"You've ruled out every current combination for {occasion}. "
                "Add more clothes or reset your feedback."
            ),
            "candidates_checked": len(candidates),
        }
    scored.sort(key=lambda entry: entry["rank_score"], reverse=True)
    picked: list[dict] = []
    usage: dict[int, int] = {}
    for entry in scored:
        if any(usage.get(item_id, 0) >= MAX_ITEM_REPEATS for item_id in entry["item_ids"]):
            continue
        if sum(p["template"] == entry["template"] for p in picked) >= 2:
            continue
        if entry["look_signature"] in {p["look_signature"] for p in picked}:
            continue  # e.g. the same kurti with two near-identical black jeans
        picked.append(entry)
        for item_id in entry["item_ids"]:
            usage[item_id] = usage.get(item_id, 0) + 1
        if len(picked) >= max_results:
            break
    if len(picked) < max_results:
        chosen = {tuple(entry["item_ids"]) for entry in picked}
        for entry in scored:
            if len(picked) >= max_results:
                break
            signatures = {p["look_signature"] for p in picked}
            if (
                tuple(entry["item_ids"]) not in chosen
                and entry["look_signature"] not in signatures
                and entry["rank_score"] > 0
            ):
                picked.append(entry)
                chosen.add(tuple(entry["item_ids"]))

    for entry in picked:
        entry.pop("look_signature", None)
    message = ""
    if kind == "desi" and len(picked) < max_results:
        message = f"Add more desi pieces (shalwar, dupatta, khussa…) for more {occasion} options."
    return {
        "recommendations": picked,
        "message": message,
        "candidates_checked": len(candidates),
    }


def match_inspiration(
    inspiration_embedding: np.ndarray,
    items: Sequence[WardrobeItem],
    *,
    per_category: int = 3,
    close_match_threshold: float = 0.80,
) -> dict:
    """Rank wardrobe items by visual similarity to an inspiration photo.

    Similarity is CLIP cosine similarity: it reflects overall look (colour,
    shape, style), not exact brand, fabric or texture.
    """
    query = inspiration_embedding / max(float(np.linalg.norm(inspiration_embedding)), 1e-12)
    by_category: dict[str, list[dict]] = {}
    for item in items:
        resolved = _resolve(item)
        if resolved is None:
            continue
        similarity = float(np.dot(query, item.embedding))
        by_category.setdefault(resolved, []).append({
            "item_id": item.item_id,
            "label": item.label,
            "category": resolved,
            "similarity": similarity,
        })

    groups = []
    for category, entries in by_category.items():
        entries.sort(key=lambda entry: entry["similarity"], reverse=True)
        best = entries[0]
        top = entries[:per_category]
        for entry in top:
            entry["match_type"] = (
                "close_match" if entry["similarity"] >= close_match_threshold else "alternative"
            )
        groups.append({
            "category": category,
            "best_similarity": best["similarity"],
            "has_close_match": best["similarity"] >= close_match_threshold,
            "matches": top,
        })
    groups.sort(key=lambda group: group["best_similarity"], reverse=True)

    # Suggest one complete look assembled from the best match per slot.
    best_ids: dict[str, int] = {g["category"]: g["matches"][0]["item_id"] for g in groups}
    lookup = {item.item_id: item for item in items}
    suggested: list[int] = []
    top_score = max(
        (g["best_similarity"] for g in groups if g["category"] == "all-body"), default=-1
    )
    pair_score = min(
        (g["best_similarity"] for g in groups if g["category"] in ("tops", "bottoms")),
        default=-1,
    ) if {"tops", "bottoms"} <= best_ids.keys() else -1
    if top_score >= pair_score and "all-body" in best_ids:
        suggested = [best_ids["all-body"]]
    elif pair_score > -1:
        suggested = [best_ids["tops"], best_ids["bottoms"]]
    for extra in ("shoes", "outerwear"):
        if suggested and extra in best_ids:
            trial = suggested + [best_ids[extra]]
            check = validate_outfit_structure(
                [lookup[i].category_name for i in trial],
                [_resolve(lookup[i]) or "" for i in trial],
                require_complete=True,
            )
            if check["is_valid"]:
                suggested = trial
    return {"groups": groups, "suggested_outfit_item_ids": suggested}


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
