"""Selection-driven complete outfit generator.

Given one or more clothing items selected by the authenticated user from their
wardrobe:
  1. Classifies every selected item into its garment slot and separates
     mutually exclusive alternatives (e.g. two shirts, or jeans and a skirt)
     from complementary slots (e.g. shirt + jeans + handbag).
  2. Builds valid mandatory seeds covering the user's alternative choices.
  3. Completes each seed with compatible complementary items from the user's
     own wardrobe (never inventing unavailable items).
  4. Evaluates every candidate with the existing Stylista LightGBM
     compatibility model (543-feature aggregation pipeline) alongside color,
     pattern, formality, and style rules.
  5. Ranks and returns multiple diverse, complete outfit suggestions.
"""
from __future__ import annotations

from itertools import combinations, islice, product
from typing import Callable, Mapping, Sequence

import numpy as np

from inference.aggregation import aggregate_outfit_features
from inference.category_inference import CategoryInferenceError, resolve_category
from inference.fashion_compatibility import (
    assess_fashion_compatibility,
    classify_garment,
)
from inference.recommendation import (
    FeedbackProfile,
    preference_adjustment,
    WardrobeItem,
    _as_v4_item,
    _hex_rgb,
    _is_funeral_accessory,
    _is_funeral_festive_item,
    _is_funeral_sober_item,
    _normalize,
    _occasion_scores,
    category_key,
    funeral_style_adjustment,
    normalize_occasion,
    occasion_kind,
    role_and_label,
)
from inference.structural_validation import validate_outfit_structure
from inference.stylista_recommender import (
    FORMALITY_NAMES,
    color_name as rgb_color_name,
    colors_match,
    harmony,
    piece as label_piece,
)

MAX_SEEDS = 24
MAX_EVALUATIONS = 140

def resolve_slot(item: WardrobeItem) -> str | None:
    try:
        return resolve_category(item.category_name)
    except CategoryInferenceError:
        return None


def _item_style_family(item: WardrobeItem) -> str:
    profile = classify_garment(
        item.category_name,
        resolve_slot(item) or "",
        item.label,
        item.style_name,
        model_label=item.model_label,
    )
    if profile.context == "traditional":
        return "desi"
    return profile.context if profile.context == "western" else "neutral"


def _fashion_assessment(combo: Sequence[WardrobeItem]):
    return assess_fashion_compatibility(
        [item.category_name for item in combo],
        [resolve_slot(item) or "" for item in combo],
        [item.label for item in combo],
        [item.style_name for item in combo],
        model_labels=[item.model_label for item in combo],
    )


def _validate_combo(combo: Sequence[WardrobeItem], *, require_complete: bool) -> dict:
    return validate_outfit_structure(
        [item.category_name for item in combo],
        [resolve_slot(item) or "" for item in combo],
        item_labels=[item.label for item in combo],
        require_complete=require_complete,
        item_styles=[item.style_name for item in combo],
        item_formality=[item.formality for item in combo],
        model_labels=[item.model_label for item in combo],
    )


def _combo_style_label(combo: Sequence[WardrobeItem]) -> str:
    families = {_item_style_family(item) for item in combo} - {"neutral"}
    if families == {"desi"}:
        return "desi"
    if families == {"western"}:
        return "western"
    if len(families) > 1:
        return "fusion"
    return "western"


def _is_valid_combo(combo: Sequence[WardrobeItem], *, require_complete: bool) -> bool:
    return bool(combo) and all(resolve_slot(item) for item in combo) and bool(
        _validate_combo(combo, require_complete=require_complete)["is_valid"]
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def _fast_item_fit(
    candidate: WardrobeItem,
    existing: Sequence[WardrobeItem],
    style_hint: str,
) -> float:
    """Fast heuristic score used only for candidate pre-filtering before LightGBM."""
    if not existing:
        return 0.5
    cand_rgb = _hex_rgb(candidate.color_hex)
    color_scores = [harmony(cand_rgb, _hex_rgb(item.color_hex))[0] for item in existing]
    color_avg = float(np.mean(color_scores))

    mean_formality = float(np.mean([item.formality for item in existing]))
    formality_score = max(0.0, 1.0 - abs(candidate.formality - mean_formality) / 2.0)

    clip_sims = [_cosine(candidate.embedding, item.embedding) for item in existing]
    clip_score = float(np.clip((float(np.mean(clip_sims)) - 0.35) / 0.55, 0.0, 1.0))

    busy_count = sum(1 for item in existing if item.busy > 0.6)
    pattern_score = 0.45 if (candidate.busy > 0.6 and busy_count >= 1) else 0.9
    fashion_score = _fashion_assessment((*existing, candidate)).score

    cand_family = _item_style_family(candidate)
    if style_hint == "desi":
        style_score = 1.0 if cand_family in ("desi", "neutral") else 0.72
    elif style_hint == "western":
        style_score = 1.0 if cand_family in ("western", "neutral") else 0.68
    else:
        style_score = 0.85

    return (
        0.30 * color_avg
        + 0.18 * formality_score
        + 0.14 * clip_score
        + 0.10 * pattern_score
        + 0.10 * style_score
        + 0.18 * fashion_score
    )


def score_combo_rules(combo: Sequence[WardrobeItem]) -> tuple[float, list[str], str]:
    """Explainable styling rule score in [0, 1] supporting tops, bottoms,
    all-body, shoes, bags, scarves/dupattas, outerwear, and accessories."""
    reasons: list[str] = []
    v4_items = [_as_v4_item(item) for item in combo]
    slots = [resolve_slot(item) or "" for item in combo]
    fashion = _fashion_assessment(combo)
    reasons.extend(fashion.notes)

    # 1. Color harmony across all pairs
    pairs = list(combinations(range(len(combo)), 2))
    if pairs:
        pair_harmonies = [
            harmony(v4_items[i]["color_rgb"], v4_items[j]["color_rgb"])[0]
            for i, j in pairs
        ]
        color_score = float(np.mean(pair_harmonies))
        first_i, first_j = pairs[0]
        _, why = harmony(v4_items[first_i]["color_rgb"], v4_items[first_j]["color_rgb"])
        a_name = combo[first_i].db_color or combo[first_i].color_name or rgb_color_name(v4_items[first_i]["color_rgb"])
        b_name = combo[first_j].db_color or combo[first_j].color_name or rgb_color_name(v4_items[first_j]["color_rgb"])
        reasons.append(
            f"{a_name.capitalize()} {label_piece(v4_items[first_i])} + "
            f"{b_name.lower()} {label_piece(v4_items[first_j])}: {why}."
        )
    else:
        color_score = 0.75

    # 2. Pattern balance
    busy_items = [item for item in combo if item.busy > 0.6]
    n_busy = len(busy_items)
    has_ensemble = any(
        _normalize(item.category_name) in ("lehenga", "saree", "sherwani", "shalwar kameez")
        for item in combo
    )
    if has_ensemble:
        pattern_score = 0.85 if n_busy <= 2 else 0.7
    else:
        pattern_score = {0: 0.78, 1: 1.0, 2: 0.55}.get(n_busy, 0.35)
        if n_busy == 1:
            star_idx = max(range(len(combo)), key=lambda idx: combo[idx].busy)
            reasons.append(
                f"The {label_piece(v4_items[star_idx])} stands out as the statement piece while the rest stays balanced."
            )
        elif n_busy >= 2:
            reasons.append("Multiple busy prints compete slightly; simpler complements keep it cleaner.")

    # 3. Formality consistency
    formalities = [item.formality for item in combo]
    spread = max(formalities) - min(formalities) if formalities else 0
    formality_score = float(max(0.0, 1.0 - spread / 1.8))
    avg_level = FORMALITY_NAMES[int(round(np.clip(float(np.mean(formalities)), 0, 3)))]
    reasons.append(
        f"Overall look: {avg_level}"
        + ("." if spread <= 1 else " (some pieces differ in formality).")
    )

    # 4. CLIP visual coherence
    if len(combo) >= 2:
        sims = [_cosine(combo[i].embedding, combo[j].embedding) for i, j in pairs]
        coherence_score = float(np.clip((float(np.mean(sims)) - 0.45) / 0.45, 0.0, 1.0))
    else:
        coherence_score = 0.5

    # 5. Dupatta / scarf coordination bonus
    dupatta_indices = [
        idx for idx, item in enumerate(combo) if _normalize(item.category_name) == "dupatta"
    ]
    dupatta_score = 0.65
    if dupatta_indices:
        d_idx = dupatta_indices[0]
        d_v4 = v4_items[d_idx]
        top_idx = next((i for i, s in enumerate(slots) if s in ("tops", "all-body")), None)
        bot_idx = next((i for i, s in enumerate(slots) if s == "bottoms"), None)
        bonus = 0.55
        if top_idx is not None and (combo[top_idx].busy > 0.6) != (combo[d_idx].busy > 0.6):
            bonus += 0.22
            reasons.append("Dupatta balances the top with complementary visual weight.")
        if bot_idx is not None and colors_match(d_v4["color_rgb"], v4_items[bot_idx]["color_rgb"]):
            bonus += 0.23
            reasons.append("Dupatta colour ties in with the bottom.")
        dupatta_score = min(bonus, 1.0)

    # 6. Style coherence (desi vs western vs fusion)
    style_label = _combo_style_label(combo)
    style_score = 0.95 if style_label in ("desi", "western") else 0.80

    # 7. Completeness (core + optional finishing pieces)
    has_core = ("all-body" in slots) or ("tops" in slots and "bottoms" in slots)
    extras_present = sum(1 for s in set(slots) if s in ("shoes", "bags", "scarves", "outerwear", "accessories"))
    completeness_score = (0.72 if has_core else 0.35) + min(extras_present * 0.09, 0.28)

    total = (
        0.27 * color_score
        + 0.12 * pattern_score
        + 0.13 * formality_score
        + 0.08 * coherence_score
        + 0.05 * dupatta_score
        + 0.10 * style_score
        + 0.18 * fashion.score
        + 0.07 * completeness_score
    )
    return float(np.clip(total, 0.0, 1.0)), reasons, style_label


def _template_name(combo: Sequence[WardrobeItem]) -> str:
    slots = [resolve_slot(item) or item.category_name for item in combo]
    ordered = []
    for preferred in ("all-body", "tops", "bottoms", "outerwear", "scarves", "shoes", "bags", "accessories"):
        for item, slot in zip(combo, slots):
            if slot == preferred and item.category_name not in ordered:
                ordered.append(item.category_name)
    for item in combo:
        if item.category_name not in ordered:
            ordered.append(item.category_name)
    return " + ".join(ordered)


def evaluate_outfit(
    combo: Sequence[WardrobeItem],
    predict_fn: Callable[[Mapping[str, float | int | None]], dict],
    *,
    selected_ids: frozenset[int] = frozenset(),
    occasion: str | None = None,
    occasion_fit_score: float = 0.0,
    feedback: FeedbackProfile | None = None,
    prediction: Mapping | None = None,
) -> dict:
    """Score one outfit using the LightGBM compatibility model and styling rules."""
    resolved = [resolve_slot(item) or "" for item in combo]
    rule_score, reasons, style_label = score_combo_rules(combo)

    if len(combo) >= 2:
        features = aggregate_outfit_features(
            np.stack([item.embedding for item in combo]),
            [{"color_1_hex": item.color_hex} for item in combo],
            resolved,
        )
        if prediction is None:
            prediction = predict_fn(features)
        model_class = int(prediction["compatibility_class"])
        model_probability = float(prediction["score"])
    else:
        model_class = 0
        model_probability = 0.0

    is_structurally_valid = _is_valid_combo(combo, require_complete=False)
    if not is_structurally_valid:
        model_class = 0
        model_probability = 0.0

    preference_score = 0.0
    if feedback is not None and is_structurally_valid:
        preference_score = preference_adjustment(
            combo,
            _template_name(combo),
            style_label,
            resolved,
            feedback,
        )

    taste_score = 0.0
    if feedback is not None and is_structurally_valid:
        taste_score = feedback.taste_bonus(combo, style_label, occasion)

    dress_code = 0.0
    kind = occasion_kind(occasion)
    if kind == "desi":
        dress_code = 0.15 if style_label == "desi" else -0.25 if style_label == "western" else 0.0
    elif normalize_occasion(occasion) == "Funeral":
        dress_code = funeral_style_adjustment(combo)

    if len(combo) >= 2 and is_structurally_valid:
        compatibility_score = float(np.clip(0.55 * model_probability + 0.45 * rule_score, 0.0, 1.0))
    else:
        compatibility_score = float(rule_score if is_structurally_valid else 0.0)

    rank_score = (
        0.48 * rule_score
        + 0.28 * model_probability
        + 0.24 * float(occasion_fit_score)
        + dress_code
        + preference_score
        + taste_score
    )

    display_reasons = list(reasons[:3])
    if model_class == 1 and len(combo) >= 2:
        display_reasons.append("Compatibility model predicts these pieces work well together.")
    if occasion and occasion_fit_score > 0.25:
        display_reasons.append(f"Fits the {occasion} occasion.")
    if preference_score > 0.025:
        display_reasons.append("Aligned with preferences learned from your feedback.")
    if taste_score > 0.05:
        display_reasons.append("Matches the taste Stylista has learned from you.")
    elif preference_score < -0.025:
        display_reasons.append("Your previous feedback lowers this match.")

    ordered_combo = _order_items_for_display(combo)
    ordered_ids = [item.item_id for item in ordered_combo]
    ordered_resolved = [resolve_slot(item) or "" for item in ordered_combo]

    return {
        "item_ids": ordered_ids,
        "selected_item_ids": [i for i in ordered_ids if i in selected_ids],
        "added_item_ids": [i for i in ordered_ids if i not in selected_ids],
        "labels": [item.label for item in ordered_combo],
        "categories": ordered_resolved,
        "piece_count": len(ordered_combo),
        "template": _template_name(ordered_combo),
        "style": style_label,
        "model_class": model_class,
        "model_probability": model_probability,
        "compatibility_score": compatibility_score,
        "rule_score": rule_score,
        "category_key": category_key(ordered_resolved),
        "rank_score": float(rank_score),
        "reasons": display_reasons,
    }


DISPLAY_SLOT_ORDER = {
    "all-body": 0,
    "tops": 1,
    "bottoms": 2,
    "outerwear": 3,
    "scarves": 4,
    "shoes": 5,
    "bags": 6,
    "accessories": 7,
    "jewellery": 8,
    "sunglasses": 9,
    "hats": 10,
}


EXCLUSIVE_SLOTS = frozenset({
    "tops", "bottoms", "all-body", "outerwear", "shoes", "bags", "scarves", "hats",
})
ADDITIVE_SLOTS = frozenset({"accessories", "jewellery", "sunglasses"})


def _order_items_for_display(combo: Sequence[WardrobeItem]) -> list[WardrobeItem]:
    return sorted(
        combo,
        key=lambda item: (DISPLAY_SLOT_ORDER.get(resolve_slot(item) or "", 99), item.item_id),
    )


def is_complete_fixed_selection(selected_items: Sequence[WardrobeItem]) -> bool:
    """Return True when the user's selected items already form a single,
    complete, structurally valid outfit with no conflicting alternatives.

    Note: a single all-body item alone (len == 1, e.g. one dress) is NOT treated
    as a fixed complete look so the user still receives complementary styling
    suggestions (shoes, bags, dupatta, outerwear) from their wardrobe.
    """
    if len(selected_items) < 2:
        return False
    slots: list[str] = []
    seen_exclusive: set[str] = set()
    for item in selected_items:
        slot = resolve_slot(item)
        if slot is None:
            return False
        if slot in EXCLUSIVE_SLOTS:
            if slot in seen_exclusive:
                return False
            seen_exclusive.add(slot)
        slots.append(slot)
    return _is_valid_combo(selected_items, require_complete=True)


def build_selection_seeds(selected_items: Sequence[WardrobeItem]) -> list[tuple[WardrobeItem, ...]]:
    """Partition selected items into valid alternative seeds.

    - Items in the SAME exclusive category slot (e.g. 2 shirts, or jeans + skirt)
      are treated as alternatives, never combined into the same outfit.
    - Non-exclusive additive items (e.g. multiple accessories such as a cap and
      watch) stay together in every seed rather than splitting into alternatives.
    - Items in complementary slots (e.g. shirt + jeans + bag) stay together.
    - If both an all-body garment and incompatible tops/bottoms are selected,
      they are split into separate core branches.
    """
    exclusive_by_slot: dict[str, list[WardrobeItem]] = {}
    additive_items: list[WardrobeItem] = []
    for item in selected_items:
        slot = resolve_slot(item)
        if slot is None:
            continue
        if slot in ADDITIVE_SLOTS:
            additive_items.append(item)
        else:
            exclusive_by_slot.setdefault(slot, []).append(item)

    if not exclusive_by_slot and not additive_items:
        return []

    if not exclusive_by_slot:
        combo = tuple(additive_items)
        return [combo] if _is_valid_combo(combo, require_complete=False) else []

    has_all_body = "all-body" in exclusive_by_slot
    has_split_core = ("tops" in exclusive_by_slot) or ("bottoms" in exclusive_by_slot)

    raw_seeds: list[tuple[WardrobeItem, ...]] = []
    if has_all_body and has_split_core:
        non_core_slots = [
            items for slot, items in exclusive_by_slot.items()
            if slot not in ("all-body", "tops", "bottoms")
        ]
        # Branch 1: all-body (+ any structurally valid top/bottom like saree+blouse, suit+shirt, gown+shalwar)
        for body in exclusive_by_slot["all-body"]:
            valid_tops = [
                t for t in exclusive_by_slot.get("tops", [])
                if _is_valid_combo((body, t), require_complete=False)
            ]
            valid_bottoms = [
                b for b in exclusive_by_slot.get("bottoms", [])
                if _is_valid_combo((body, b), require_complete=False)
            ]
            groups: list[list[WardrobeItem]] = [[body]]
            if valid_tops:
                groups.append(valid_tops)
            if valid_bottoms:
                groups.append(valid_bottoms)
            groups.extend(non_core_slots)
            for combo in islice(product(*groups), MAX_SEEDS):
                full_combo = (*combo, *additive_items)
                if _is_valid_combo(full_combo, require_complete=False):
                    raw_seeds.append(full_combo)

        # Branch 2: tops x bottoms + non-core
        split_groups: list[list[WardrobeItem]] = []
        if "tops" in exclusive_by_slot:
            split_groups.append(exclusive_by_slot["tops"])
        if "bottoms" in exclusive_by_slot:
            split_groups.append(exclusive_by_slot["bottoms"])
        split_groups.extend(non_core_slots)
        for combo in islice(product(*split_groups), MAX_SEEDS):
            full_combo = (*combo, *additive_items)
            if _is_valid_combo(full_combo, require_complete=False):
                raw_seeds.append(full_combo)
    else:
        ordered_slots = [
            exclusive_by_slot[slot]
            for slot in sorted(exclusive_by_slot.keys(), key=lambda s: DISPLAY_SLOT_ORDER.get(s, 99))
        ]
        for combo in islice(product(*ordered_slots), MAX_SEEDS * 2):
            full_combo = (*combo, *additive_items)
            if _is_valid_combo(full_combo, require_complete=False):
                raw_seeds.append(full_combo)

    # Deduplicate seeds while preserving order
    unique: list[tuple[WardrobeItem, ...]] = []
    seen: set[frozenset[int]] = set()
    for seed in raw_seeds:
        key = frozenset(item.item_id for item in seed)
        if key not in seen:
            seen.add(key)
            unique.append(seed)
            if len(unique) >= MAX_SEEDS:
                break
    return unique


def _expand_seed_core(
    seed: tuple[WardrobeItem, ...],
    wardrobe_by_slot: Mapping[str, list[WardrobeItem]],
    *,
    core_limit: int,
) -> tuple[list[tuple[WardrobeItem, ...]], list[str]]:
    """Ensure a seed has a complete core (top + bottom, or all-body)."""
    seed_slots = {resolve_slot(item) for item in seed}
    seed_ids = {item.item_id for item in seed}
    style_hint = _combo_style_label(seed)
    missing: list[str] = []

    has_all_body = "all-body" in seed_slots
    has_top = "tops" in seed_slots
    has_bottom = "bottoms" in seed_slots

    if has_all_body or (has_top and has_bottom):
        return [seed], missing

    completions: list[tuple[WardrobeItem, ...]] = []

    if has_top and not has_bottom:
        bottoms = [
            item for item in wardrobe_by_slot.get("bottoms", [])
            if item.item_id not in seed_ids
            and _is_valid_combo((*seed, item), require_complete=True)
        ]
        if not bottoms:
            missing.append("bottoms")
            return [], missing
        bottoms.sort(key=lambda b: _fast_item_fit(b, seed, style_hint), reverse=True)
        for bottom in bottoms[:core_limit]:
            completions.append((*seed, bottom))
        return completions, missing

    if has_bottom and not has_top:
        tops = [
            item for item in wardrobe_by_slot.get("tops", [])
            if item.item_id not in seed_ids
            and _is_valid_combo((*seed, item), require_complete=True)
        ]
        # Also allow compatible all-body items (e.g. Gown / Sherwani with Shalwar)
        bodies = [
            item for item in wardrobe_by_slot.get("all-body", [])
            if item.item_id not in seed_ids
            and _is_valid_combo((*seed, item), require_complete=True)
        ]
        pool = tops + bodies
        if not pool:
            missing.append("tops")
            return [], missing
        pool.sort(key=lambda t: _fast_item_fit(t, seed, style_hint), reverse=True)
        for top in pool[:core_limit]:
            completions.append((*seed, top))
        return completions, missing

    # Seed has only accessories / shoes / bags / outerwear / scarves:
    # pair with all-body pieces and top+bottom pairs from wardrobe.
    bodies = [
        item for item in wardrobe_by_slot.get("all-body", [])
        if item.item_id not in seed_ids
        and _is_valid_combo((*seed, item), require_complete=True)
    ]
    bodies.sort(key=lambda b: _fast_item_fit(b, seed, style_hint), reverse=True)
    for body in bodies[: max(2, core_limit // 2)]:
        completions.append((*seed, body))

    tops = [
        item for item in wardrobe_by_slot.get("tops", [])
        if item.item_id not in seed_ids
    ]
    bottoms = [
        item for item in wardrobe_by_slot.get("bottoms", [])
        if item.item_id not in seed_ids
    ]
    tops.sort(key=lambda t: _fast_item_fit(t, seed, style_hint), reverse=True)
    bottoms.sort(key=lambda b: _fast_item_fit(b, seed, style_hint), reverse=True)
    pair_candidates: list[tuple[float, tuple[WardrobeItem, ...]]] = []
    for top in tops:
        for bottom in bottoms:
            combo = (*seed, top, bottom)
            if _is_valid_combo(combo, require_complete=True):
                fit = (
                    _fast_item_fit(top, seed, style_hint)
                    + _fast_item_fit(bottom, (*seed, top), style_hint)
                ) / 2.0
                pair_candidates.append((fit, combo))
    pair_usage: dict[int, int] = {}
    pair_slots = {
        item.item_id: resolve_slot(item)
        for _, combo in pair_candidates
        for item in combo
        if item.item_id not in seed_ids
    }
    pair_category_counts = {
        slot: len(wardrobe_by_slot.get(slot, []))
        for slot in set(pair_slots.values())
        if slot
    }
    while pair_candidates and len(completions) < core_limit:
        def pair_priority(
            candidate: tuple[float, tuple[WardrobeItem, ...]],
        ) -> tuple[float, float, float, float]:
            fit, combo = candidate
            core_items = [
                item for item in combo
                if item.item_id not in seed_ids
                and resolve_slot(item) in ("tops", "bottoms", "all-body")
            ]
            exposures = [
                (pair_usage.get(item.item_id, 0) + 1)
                / max(1, pair_category_counts.get(resolve_slot(item), 1))
                for item in core_items
            ]
            unseen = sum(pair_usage.get(item.item_id, 0) == 0 for item in core_items)
            return (
                -float(unseen),
                max(exposures, default=0.0),
                sum(exposures),
                -fit,
            )

        selected = min(pair_candidates, key=pair_priority)
        pair_candidates.remove(selected)
        _, combo = selected
        completions.append(combo)
        for item in combo:
            if item.item_id not in seed_ids:
                pair_usage[item.item_id] = pair_usage.get(item.item_id, 0) + 1

    if not completions:
        missing.append("a top and bottom (or a dress / shalwar kameez)")
    return completions, missing


def _enrich_core_combo(
    core: tuple[WardrobeItem, ...],
    wardrobe_by_slot: Mapping[str, list[WardrobeItem]],
    *,
    need_variations: bool,
) -> list[tuple[WardrobeItem, ...]]:
    """Attach compatible complementary pieces (shoes, bags, dupatta/scarf,
    outerwear, accessories) from the user's wardrobe to create complete,
    visually varied outfits."""
    core_slots = {resolve_slot(item) for item in core}
    core_ids = {item.item_id for item in core}
    style_hint = _combo_style_label(core)

    if style_hint == "desi":
        optional_order = ("scarves", "shoes", "bags", "accessories", "outerwear")
    else:
        optional_order = ("shoes", "bags", "outerwear", "accessories", "scarves")

    slot_options: dict[str, list[WardrobeItem]] = {}
    for slot in optional_order:
        if slot in core_slots:
            continue
        options = [
            item for item in wardrobe_by_slot.get(slot, [])
            if item.item_id not in core_ids
            and _is_valid_combo((*core, item), require_complete=True)
        ]
        if not options:
            continue
        # Don't randomly throw a western hoodie/jacket onto a bridal saree,
        # or a dupatta onto western jeans + tee unless it's explicitly needed.
        if slot == "scarves" and style_hint == "western":
            options = [o for o in options if _normalize(o.category_name) != "dupatta"]
            if not options:
                continue
        options.sort(key=lambda o: _fast_item_fit(o, core, style_hint), reverse=True)
        slot_options[slot] = options

    results: list[tuple[WardrobeItem, ...]] = []
    seen: set[frozenset[int]] = set()

    def _add(combo: tuple[WardrobeItem, ...]) -> None:
        key = frozenset(item.item_id for item in combo)
        if len(combo) >= 2 and key not in seen and _is_valid_combo(combo, require_complete=True):
            seen.add(key)
            results.append(combo)

    # Always keep the base core if it already has >= 2 pieces
    if len(core) >= 2:
        _add(core)

    if not slot_options:
        return results

    # Primary complete styled look: greedily add best match from up to 3 optional slots
    styled = list(core)
    added_slots: list[str] = []
    for slot in optional_order:
        if slot not in slot_options or len(styled) >= 5:
            continue
        best = max(slot_options[slot], key=lambda o: _fast_item_fit(o, styled, style_hint))
        if _is_valid_combo((*styled, best), require_complete=True):
            styled.append(best)
            added_slots.append(slot)
            _add(tuple(styled))

    if need_variations:
        # Generate visually different styling variations for the same core:
        # 1) Alternate single-slot / two-slot pairings using different complementary categories
        available_slots = [s for s in optional_order if s in slot_options]
        for slot in available_slots:
            for alt in slot_options[slot]:
                _add((*core, alt))
        for s1, s2 in combinations(available_slots[:4], 2):
            for o1 in slot_options[s1]:
                for o2 in slot_options[s2]:
                    _add((*core, o1, o2))
                    if len(results) >= 14:
                        return results
        # 2) Swap secondary items in the richest styled combo
        if len(styled) >= 3:
            for slot in added_slots:
                for alt in slot_options[slot][1:3]:
                    swapped = tuple(
                        alt if resolve_slot(item) == slot else item for item in styled
                    )
                    _add(swapped)

    return results


def _missing_message(
    selected_items: Sequence[WardrobeItem],
    missing_categories: Sequence[str],
    has_single_all_body: bool,
    *,
    funeral: bool = False,
) -> str:
    names = ", ".join(item.label for item in selected_items[:3])
    if funeral:
        return (
            "No suitable clothing combinations are available for Funeral. "
            "Choose understated clothing; accessories and festive garments "
            "are not used."
        )
    if has_single_all_body:
        return (
            f"Your wardrobe doesn't have enough complementary pieces (such as shoes, "
            f"a bag, dupatta, or jacket) to style complete looks around {names}. "
            "Add a few complementary items to your wardrobe to generate full outfits."
        )
    if missing_categories:
        missing_text = ", ".join(dict.fromkeys(missing_categories))
        return (
            f"Your wardrobe doesn't have compatible {missing_text} to pair with {names}. "
            f"Add {missing_text} to your wardrobe so Stylista can build complete outfits."
        )
    return (
        f"Stylista couldn't form a valid complete outfit from {names} with the "
        "items currently in your wardrobe. Try adding more complementary pieces."
    )


def generate_outfits_from_selection(
    selected_item_ids: Sequence[int],
    wardrobe_items: Sequence[WardrobeItem],
    predict_fn: Callable[[Mapping[str, float | int | None]], dict],
    *,
    occasion: str | None = None,
    feedback: FeedbackProfile | None = None,
    text_embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
    max_results: int = 6,
) -> dict:
    """Generate ranked, diverse, complete outfit suggestions from selected items."""
    feedback = feedback or FeedbackProfile()
    is_funeral = normalize_occasion(occasion) == "Funeral"
    requested_ids = list(dict.fromkeys(selected_item_ids))
    omitted_funeral_ids: set[int] = set()
    if is_funeral:
        funeral_clothing_slots = {"tops", "bottoms", "all-body", "outerwear"}
        available_ids = {item.item_id for item in wardrobe_items}
        eligible_wardrobe = [
            item for item in wardrobe_items
            if resolve_slot(item) in funeral_clothing_slots
            and not _is_funeral_accessory(item)
            and _is_funeral_sober_item(item)
            and not _is_funeral_festive_item(item)
        ]
        eligible_ids = {item.item_id for item in eligible_wardrobe}
        omitted_funeral_ids = set(requested_ids).intersection(available_ids) - eligible_ids
        wardrobe_items = eligible_wardrobe
        selected_ids_ordered = [
            item_id for item_id in requested_ids if item_id in eligible_ids
        ]
    else:
        selected_ids_ordered = requested_ids
    by_id = {item.item_id: item for item in wardrobe_items}
    selected_items = [by_id[i] for i in selected_ids_ordered if i in by_id]

    if not selected_items:
        return {
            "outfits": [],
            "selected_item_ids": selected_ids_ordered,
            "message": (
                "Select suitable clothing items for a Funeral look. "
                "Accessories and festive garments are not used."
                if is_funeral
                else "None of the selected items have images ready for AI outfit generation."
            ),
            "missing_categories": [],
            "candidates_checked": 0,
        }

    # Preserve a complete selection once it already includes a finishing piece.
    # A bare top-and-bottom pair can still benefit from styling items in the closet.
    if is_complete_fixed_selection(selected_items):
        selected_slots = {resolve_slot(item) for item in selected_items}
        has_styling_piece = bool(
            selected_slots & {"shoes", "bags", "scarves", "outerwear", "accessories", "hats"}
        )
        if has_styling_piece:
            fixed_combo = tuple(selected_items)
            fixed_ids = frozenset(item.item_id for item in fixed_combo)
            occasion_fit = _occasion_scores([fixed_combo], occasion, text_embedder)
            entry = evaluate_outfit(
                fixed_combo,
                predict_fn,
                selected_ids=fixed_ids,
                occasion=occasion,
                occasion_fit_score=float(occasion_fit[0]),
                feedback=feedback,
            )
            entry["outfit_number"] = 1
            return {
                "outfits": [entry],
                "selected_item_ids": selected_ids_ordered,
                "message": "Your selected items already form a complete outfit.",
                "missing_categories": [],
                "candidates_checked": 1,
            }

    wardrobe_by_slot: dict[str, list[WardrobeItem]] = {}
    for item in wardrobe_items:
        slot = resolve_slot(item)
        if slot is not None:
            wardrobe_by_slot.setdefault(slot, []).append(item)

    seeds = build_selection_seeds(selected_items)
    if not seeds:
        validation = _validate_combo(selected_items, require_complete=False)
        return {
            "outfits": [],
            "selected_item_ids": selected_ids_ordered,
            "message": (
                validation["issues"][0]
                if validation["issues"]
                else "The selected items could not be matched to supported clothing categories."
            ),
            "missing_categories": [],
            "candidates_checked": 0,
        }

    single_seed_mode = len(seeds) == 1
    core_limit = 8 if single_seed_mode else 3

    # Build (seed_key, core_key, combo) candidates while avoiding duplicates
    candidate_records: list[tuple[frozenset[int], frozenset[int], tuple[WardrobeItem, ...]]] = []
    seen_combos: set[frozenset[int]] = set()
    missing_categories: list[str] = []

    for seed in seeds:
        seed_key = frozenset(item.item_id for item in seed)
        seed_slots = {resolve_slot(item) for item in seed}
        has_styling_piece = bool(
            seed_slots & {"shoes", "bags", "scarves", "outerwear", "accessories", "hats"}
        )
        if (
            len(seed) >= 2
            and has_styling_piece
            and _is_valid_combo(seed, require_complete=True)
        ):
            if seed_key not in seen_combos:
                seen_combos.add(seed_key)
                candidate_records.append((seed_key, seed_key, seed))
            continue

        core_combos, seed_missing = _expand_seed_core(
            seed, wardrobe_by_slot, core_limit=core_limit
        )
        missing_categories.extend(seed_missing)
        need_variations = not has_styling_piece
        for core in core_combos:
            core_key = frozenset(item.item_id for item in core)
            enriched_list = _enrich_core_combo(
                core, wardrobe_by_slot, need_variations=need_variations
            )
            if (
                is_funeral
                and len(core) == 1
                and resolve_slot(core[0]) == "all-body"
                and _is_valid_combo(core, require_complete=True)
            ):
                enriched_list.insert(0, core)
            for combo in enriched_list:
                combo_key = frozenset(item.item_id for item in combo)
                if combo_key in seen_combos:
                    continue
                seen_combos.add(combo_key)
                candidate_records.append((seed_key, core_key, combo))
                if len(candidate_records) >= MAX_EVALUATIONS:
                    break
            if len(candidate_records) >= MAX_EVALUATIONS:
                break
        if len(candidate_records) >= MAX_EVALUATIONS:
            break

    non_disliked = [
        record for record in candidate_records
        if frozenset(item.item_id for item in record[2]) not in feedback.disliked
    ]
    if non_disliked:
        candidate_records = non_disliked

    if not candidate_records:
        has_single_all_body = (
            len(selected_items) == 1 and resolve_slot(selected_items[0]) == "all-body"
        )
        dedup_missing = list(dict.fromkeys(missing_categories))
        if has_single_all_body and not dedup_missing and not is_funeral:
            dedup_missing = ["shoes", "bags", "accessories"]
        return {
            "outfits": [],
            "selected_item_ids": selected_ids_ordered,
            "message": _missing_message(
                selected_items,
                dedup_missing,
                has_single_all_body,
                funeral=is_funeral,
            ),
            "missing_categories": dedup_missing,
            "candidates_checked": 0,
        }

    combos = [rec[2] for rec in candidate_records]
    occasion_fit = _occasion_scores(combos, occasion, text_embedder)

    from inference.recommendation import predict_all

    multi = [i for i, (_, _, combo) in enumerate(candidate_records) if len(combo) >= 2]
    batch_predictions = dict(zip(multi, predict_all(predict_fn, [
        aggregate_outfit_features(
            np.stack([item.embedding for item in candidate_records[i][2]]),
            [{"color_1_hex": item.color_hex} for item in candidate_records[i][2]],
            [resolve_slot(item) or "" for item in candidate_records[i][2]],
        )
        for i in multi
    ])))

    scored_records: list[tuple[frozenset[int], frozenset[int], dict]] = []
    for index, (seed_key, core_key, combo) in enumerate(candidate_records):
        entry = evaluate_outfit(
            combo,
            predict_fn,
            selected_ids=seed_key,
            occasion=occasion,
            occasion_fit_score=float(occasion_fit[index]),
            feedback=feedback,
            prediction=batch_predictions.get(index),
        )
        # Prefer richer complete outfits (3-4 pieces) over bare 2-piece outfits
        # when complementary wardrobe items exist and are compatible.
        if entry["piece_count"] >= 3:
            entry["rank_score"] += 0.04
        if entry["piece_count"] >= 4:
            entry["rank_score"] += 0.02
        scored_records.append((seed_key, core_key, entry))

    scored_records.sort(key=lambda item: item[2]["rank_score"], reverse=True)

    picked: list[dict] = []
    picked_keys: set[frozenset[int]] = set()
    limit = max(1, max_results)

    if len(seeds) > 1:
        # Fair representation across EVERY valid user-selected alternative seed!
        best_per_seed: dict[frozenset[int], dict] = {}
        for seed_key, _, entry in scored_records:
            if seed_key not in best_per_seed:
                best_per_seed[seed_key] = entry
        ordered_seed_winners = sorted(
            best_per_seed.values(), key=lambda e: e["rank_score"], reverse=True
        )
        for entry in ordered_seed_winners:
            key = frozenset(entry["item_ids"])
            if key not in picked_keys:
                picked.append(entry)
                picked_keys.add(key)
                if len(picked) >= limit:
                    break
    else:
        # Single seed (e.g. 1 selected black kameez): maximize visual diversity
        # Round 1: pick the highest-ranked complete outfit for each distinct core completion
        # (e.g. kameez + beige trousers + ..., kameez + white trousers + ..., kameez + jeans + ...)
        used_cores: set[frozenset[int]] = set()
        used_complements: dict[int, int] = {}
        seed_only_ids = frozenset(item.item_id for item in seeds[0])

        while len(picked) < limit:
            eligible = [
                (core_key, entry)
                for _, core_key, entry in scored_records
                if core_key not in used_cores
                and frozenset(entry["item_ids"]) not in picked_keys
            ]
            if not eligible:
                break

            def exposure_priority(
                record: tuple[frozenset[int], dict],
            ) -> tuple[float, float, float, float]:
                _, entry = record
                core_items = [
                    (item_id, category)
                    for item_id, category in zip(
                        entry["item_ids"], entry["categories"]
                    )
                    if item_id not in seed_only_ids
                    and category in ("tops", "bottoms", "all-body")
                ]
                exposures = [
                    (used_complements.get(item_id, 0) + 1)
                    / max(1, len(wardrobe_by_slot.get(category, [])))
                    for item_id, category in core_items
                ]
                unseen = sum(
                    used_complements.get(item_id, 0) == 0
                    for item_id, _ in core_items
                )
                return (
                    -float(unseen),
                    max(exposures, default=0.0),
                    sum(exposures),
                    -float(entry["rank_score"]),
                )

            core_key, entry = min(eligible, key=exposure_priority)
            key = frozenset(entry["item_ids"])
            picked.append(entry)
            picked_keys.add(key)
            used_cores.add(core_key)
            for item_id in entry["item_ids"]:
                if item_id not in seed_only_ids:
                    used_complements[item_id] = used_complements.get(item_id, 0) + 1
            if len(picked) >= limit:
                break

        # Round 2: if fewer distinct cores than limit, add visually distinct styling variations
        if len(picked) < limit:
            for _, _, entry in scored_records:
                if len(picked) >= limit:
                    break
                key = frozenset(entry["item_ids"])
                if key in picked_keys:
                    continue
                # Must differ meaningfully from already-picked outfits (not just adding/dropping one tiny piece identically)
                added = set(entry["item_ids"]) - seed_only_ids
                too_similar = False
                for existing in picked:
                    existing_added = set(existing["item_ids"]) - seed_only_ids
                    if added and existing_added and added == existing_added:
                        too_similar = True
                        break
                    # Avoid picking a bare subset of an already-picked richer outfit unless needed
                    if added and added < existing_added and len(picked) >= 2:
                        too_similar = True
                        break
                if too_similar:
                    continue
                picked.append(entry)
                picked_keys.add(key)

    # Number final outfits cleanly
    for idx, entry in enumerate(picked, start=1):
        entry["outfit_number"] = idx

    # Build helpful note if complementary categories could expand styling options
    extra_missing: list[str] = []
    if not is_funeral:
        if not wardrobe_by_slot.get("shoes"):
            extra_missing.append("shoes")
        if not wardrobe_by_slot.get("bags"):
            extra_missing.append("bags")
    dedup_missing = list(dict.fromkeys([*missing_categories, *extra_missing]))

    message = ""
    if len(picked) == 1 and single_seed_mode:
        message = (
            "A suitable Funeral look is available without accessories."
            if is_funeral
            else (
                "Only 1 complete outfit could be formed from your current wardrobe. "
                "Add more complementary pieces (such as different bottoms, shoes, or bags) "
                "for more variety."
            )
        )
    elif missing_categories:
        message = (
            f"Some combinations couldn't be completed because your wardrobe is missing: "
            f"{', '.join(dict.fromkeys(missing_categories))}."
        )
    if is_funeral and omitted_funeral_ids and picked:
        message = (
            "Funeral outfit suggestions use suitable clothing only; selected "
            "accessories or unsuitable garments were omitted."
        )

    return {
        "outfits": picked,
        "selected_item_ids": selected_ids_ordered,
        "message": message,
        "missing_categories": dedup_missing,
        "candidates_checked": len(candidate_records),
    }
