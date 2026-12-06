"""Natural-language AI outfit editing engine.

Interprets ordinary human instructions to modify an existing generated outfit
using ONLY the authenticated user's wardrobe items, preserving unaffected and
explicitly kept pieces, validating outfit structure, and recalculating
compatibility with the existing LightGBM compatibility model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Callable, Mapping, Sequence

from inference.outfit_generator import (
    _item_style_family,
    _is_valid_combo,
    evaluate_outfit,
    resolve_slot,
)
from inference.recommendation import FeedbackProfile, WardrobeItem, _hex_rgb, _normalize
from inference.stylista_recommender import color_name as rgb_color_name, is_neutral
from inference.stylist_assistant import COLOUR_WORDS

# piece_key -> (spoken_words, item_text_keywords, resolved_slot, specific_subtype)
EDIT_PIECE_SPECS: dict[str, tuple[tuple[str, ...], tuple[str, ...], str, bool]] = {
    "jeans": (("jeans", "jean", "denim"), ("jean", "denim"), "bottoms", True),
    "skirt": (("skirt", "skirts"), ("skirt",), "bottoms", True),
    "trousers": (
        ("trouser", "trousers", "pant", "pants", "pent", "chinos", "slacks"),
        ("trouser", "pant", "chino", "slack"),
        "bottoms",
        True,
    ),
    "shalwar": (("shalwar", "salwar", "churidar"), ("shalwar", "salwar", "churidar"), "bottoms", True),
    "palazzo": (("palazzo", "plazo"), ("palazzo",), "bottoms", True),
    "shorts": (("shorts", "short"), ("short",), "bottoms", True),
    "leggings": (("leggings", "legging", "tights"), ("legging", "tight"), "bottoms", True),
    "lehenga": (("lehenga", "lehnga", "lengha"), ("lehenga",), "bottoms", True),
    "bottom": (("bottom", "bottoms"), (), "bottoms", False),
    "sweater": (
        ("sweater", "sweaters", "jumper", "pullover", "knit", "knitwear"),
        ("sweater", "jumper", "pullover", "knit"),
        "tops",
        True,
    ),
    "hoodie": (("hoodie", "hoodies", "sweatshirt", "sweatshirts"), ("hoodie", "sweatshirt"), "tops", True),
    "kurti": (("kurti", "kurtis", "kurta", "kameez", "qameez"), ("kurti", "kurta", "kameez"), "tops", True),
    "t-shirt": (("t-shirt", "tshirt", "tshirts", "tee", "tees"), ("t-shirt", "tshirt", "tee"), "tops", True),
    "shirt": (
        ("shirt", "shirts", "blouse", "blouses", "polo"),
        ("shirt", "blouse", "polo"),
        "tops",
        True,
    ),
    "top": (("top", "tops"), (), "tops", False),
    "dress": (("dress", "dresses", "frock", "maxi", "jumpsuit"), ("dress", "frock", "maxi", "jumpsuit"), "all-body", True),
    "shalwar kameez": (("shalwar kameez",), ("shalwar kameez", "traditional"), "all-body", True),
    "gown": (("gown", "gowns", "anarkali"), ("gown", "anarkali"), "all-body", True),
    "saree": (("saree", "sari", "saari"), ("saree", "sari"), "all-body", True),
    "sherwani": (("sherwani",), ("sherwani",), "all-body", True),
    "suit": (("suit", "suits"), ("suit",), "all-body", True),
    "bag": (
        ("bag", "bags", "handbag", "handbags", "purse", "purses", "clutch", "tote", "crossbody", "satchel", "backpack"),
        ("bag", "handbag", "purse", "clutch", "tote", "crossbody", "satchel", "backpack"),
        "bags",
        False,
    ),
    "sneakers": (("sneaker", "sneakers", "trainer", "trainers", "joggers"), ("sneaker", "trainer", "jogger"), "shoes", True),
    "heels": (("heel", "heels", "pump", "pumps", "stiletto"), ("heel", "pump", "stiletto"), "shoes", True),
    "sandals": (("sandal", "sandals", "flat", "flats", "loafer", "loafers"), ("sandal", "flat", "loafer"), "shoes", True),
    "khussa": (("khussa", "khussas", "mojari", "kolhapuri"), ("khussa", "mojari", "kolhapuri"), "shoes", True),
    "boots": (("boot", "boots"), ("boot",), "shoes", True),
    "shoes": (("shoe", "shoes", "footwear"), (), "shoes", False),
    "dupatta": (("dupatta", "dupattas", "chunri", "chunni"), ("dupatta",), "scarves", True),
    "hijab": (("hijab", "hijabs", "scarf", "scarves", "stole", "shawl"), ("hijab", "scarf", "stole", "shawl"), "scarves", True),
    "jacket": (
        ("jacket", "jackets", "coat", "coats", "blazer", "blazers", "outerwear", "cardigan", "shrug", "waistcoat", "vest"),
        ("jacket", "coat", "blazer", "outerwear", "cardigan", "shrug", "waistcoat", "vest"),
        "outerwear",
        False,
    ),
    "accessory": (
        ("accessory", "accessories", "jewelry", "jewellery", "watch", "necklace", "earrings", "bracelet", "belt", "sunglasses"),
        ("accessor", "jewel", "watch", "necklace", "earring", "bracelet", "belt", "sunglass"),
        "accessories",
        False,
    ),
}

LIGHT_COLOUR_NAMES = frozenset({
    "white", "off-white", "off white", "cream", "beige", "ivory", "nude",
    "pastel", "mint", "peach", "lavender", "lilac", "sky blue", "light",
    "silver", "yellow", "pink", "khaki", "sand", "camel",
})
DARK_COLOUR_NAMES = frozenset({
    "black", "charcoal", "navy", "maroon", "burgundy", "wine", "dark",
    "bottle green", "brown", "chocolate", "plum", "indigo",
})

EXTRA_COLOUR_WORDS: dict[str, tuple[str, ...]] = {
    **COLOUR_WORDS,
    "cream": ("cream", "ivory", "off-white", "off white"),
    "pastel": ("pastel",),
}

LIGHTER_WORDS = ("lighter", "light", "brighter", "paler", "pastel", "softer")
DARKER_WORDS = ("darker", "dark", "deeper")
NEUTRAL_WORDS = ("neutral", "neutrals")
CASUAL_WORDS = ("casual", "relaxed", "comfy", "comfortable", "everyday", "simple", "laid back", "chill", "dressed down", "dress down")
FORMAL_WORDS = ("formal", "dressy", "dressier", "fancy", "elegant", "classy", "polished", "office", "smart", "party", "festive", "dress up", "dressed up", "glam")
DESI_WORDS = ("desi", "traditional", "eastern", "ethnic", "pakistani", "indian")
WESTERN_WORDS = ("western", "modern")

NON_TROUSER_BOTTOM_HINTS = ("jean", "denim", "skirt", "short", "legging", "shalwar", "salwar", "lehenga")


@dataclass
class EditIntent:
    action: str  # "add", "remove", "replace", "style_shift", "ambiguous"
    target_piece: str | None = None  # piece in current outfit to remove/replace
    target_colour: str | None = None
    replacement_piece: str | None = None  # desired piece to add or swap in
    replacement_colour: str | None = None
    tone: str | None = None  # "lighter", "darker", "neutral"
    preserve_pieces: list[str] = field(default_factory=list)
    style_direction: str | None = None  # "casual", "formal", "desi", "western"
    plain_preference: str | None = None  # "plain", "patterned"


def _luminance(hex_color: str) -> float:
    r, g, b = _hex_rgb(hex_color)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _effective_luminance(item: WardrobeItem) -> float:
    """Combines extracted hex luminance with user-entered colour names so both
    photo-extracted and user-tagged colours behave accurately."""
    hex_lum = _luminance(item.color_hex)
    colour_text = f"{item.db_color or ''} {item.color_name or ''} {item.label}".lower()
    if any(w in colour_text for w in ("white", "ivory", "cream", "off-white", "off white")):
        return max(hex_lum, 225.0)
    if any(w in colour_text for w in ("beige", "khaki", "sand", "pastel", "peach", "mint", "lavender", "sky blue", "light ")):
        return max(hex_lum, 185.0)
    if any(w in colour_text for w in ("black", "charcoal")):
        return min(hex_lum, 40.0)
    if any(w in colour_text for w in ("navy", "maroon", "burgundy", "dark ")):
        return min(hex_lum, 70.0)
    return hex_lum


def _item_search_text(item: WardrobeItem) -> str:
    return f"{item.label} {item.category_name} {item.model_label or ''}".lower()


def _item_colour_text(item: WardrobeItem) -> str:
    rgb_name = rgb_color_name(_hex_rgb(item.color_hex))
    return f"{item.db_color or ''} {item.color_name or ''} {item.label} {rgb_name}".lower()


def _matches_colour(item: WardrobeItem, colour: str) -> bool:
    words = EXTRA_COLOUR_WORDS.get(colour, (colour,))
    text = _item_colour_text(item)
    return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)


def _matches_piece(item: WardrobeItem, piece_key: str) -> bool:
    spec = EDIT_PIECE_SPECS.get(piece_key)
    if spec is None:
        return piece_key in _item_search_text(item)
    _, text_keywords, expected_slot, is_specific = spec
    slot = resolve_slot(item)
    text = _item_search_text(item)

    if piece_key == "accessory":
        return slot in ("accessories", "jewellery", "sunglasses", "hats") or any(
            kw in text for kw in text_keywords
        )
    if not is_specific:
        return slot == expected_slot or any(kw in text for kw in text_keywords)

    # Specific subtype matching (e.g. skirt vs jeans vs trousers)
    if any(kw in text for kw in text_keywords):
        return True
    # Special case: "trousers" can match generic "Bottoms" items that aren't jeans/skirts/shorts/shalwar/lehenga
    if piece_key == "trousers" and slot == "bottoms":
        if not any(other in text for other in NON_TROUSER_BOTTOM_HINTS):
            return True
    # Special case: "shirt" can match generic "Tops" items that aren't sweaters/hoodies/kurtis/tees
    if piece_key == "shirt" and slot == "tops":
        if not any(other in text for other in ("sweater", "hoodie", "sweatshirt", "kurti", "kurta", "kameez", "tee", "t-shirt")):
            return True
    return False


def _find_pieces_in_text(text: str) -> list[tuple[int, str]]:
    """Return ordered list of (char_pos, piece_key) found in text."""
    found: list[tuple[int, str]] = []
    used_spans: list[tuple[int, int]] = []
    # Check multi-word piece keys first (e.g. "shalwar kameez")
    ordered_specs = sorted(
        EDIT_PIECE_SPECS.items(),
        key=lambda kv: max(len(w) for w in kv[1][0]),
        reverse=True,
    )
    for piece_key, (spoken_words, _, _, _) in ordered_specs:
        for word in sorted(spoken_words, key=len, reverse=True):
            for match in re.finditer(rf"\b{re.escape(word)}\b", text):
                span = match.span()
                if any(not (span[1] <= s[0] or span[0] >= s[1]) for s in used_spans):
                    continue
                used_spans.append(span)
                found.append((span[0], piece_key))
                break
    found.sort(key=lambda entry: entry[0])
    return found


def _find_colours_in_text(text: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for colour, words in EXTRA_COLOUR_WORDS.items():
        for word in sorted(words, key=len, reverse=True):
            match = re.search(rf"\b{re.escape(word)}\b", text)
            if match:
                found.append((match.start(), colour))
                break
    found.sort(key=lambda entry: entry[0])
    return found


def _has_phrase(text: str, phrases: tuple[str, ...]) -> bool:
    return any(re.search(rf"\b{re.escape(p)}\b", text) for p in phrases)


def _extract_tone(text: str) -> str | None:
    if _has_phrase(text, LIGHTER_WORDS):
        return "lighter"
    if _has_phrase(text, DARKER_WORDS):
        return "darker"
    if _has_phrase(text, NEUTRAL_WORDS):
        return "neutral"
    return None


def _extract_style_direction(text: str) -> str | None:
    if _has_phrase(text, CASUAL_WORDS):
        return "casual"
    if _has_phrase(text, FORMAL_WORDS):
        return "formal"
    if _has_phrase(text, DESI_WORDS):
        return "desi"
    if _has_phrase(text, WESTERN_WORDS):
        return "western"
    return None


def parse_edit_instruction(instruction: str) -> EditIntent:
    """Parse a natural-language outfit modification request into a structured EditIntent."""
    clean = " ".join(instruction.lower().strip().split())
    intent = EditIntent(action="ambiguous")

    # 1. Detect explicitly preserved items ("same sweater", "keep the shirt", "keep my kurta")
    for match in re.finditer(r"\b(?:same|keep(?:\s+the|\s+my|\s+this)?)\s+([a-z\s\-]{2,30})", clean):
        segment = match.group(1)
        pieces_in_seg = _find_pieces_in_text(segment)
        if pieces_in_seg:
            piece = pieces_in_seg[0][1]
            if piece not in intent.preserve_pieces:
                intent.preserve_pieces.append(piece)

    # 2. Pattern A: "... <replacement> instead of <target>" or "... rather than <target>"
    instead_match = re.search(r"\b(?:instead\s+of|rather\s+than)\b", clean)
    if instead_match:
        before = clean[: instead_match.start()].strip()
        after = clean[instead_match.end():].strip()

        target_pieces = _find_pieces_in_text(after)
        target_colours = _find_colours_in_text(after)
        if target_pieces:
            intent.target_piece = target_pieces[0][1]
        if target_colours:
            intent.target_colour = target_colours[0][1]

        # In the 'before' clause, look for replacement piece (preferring one after 'with'/'to'/'for',
        # and skipping preserved pieces like "same sweater")
        with_match = re.search(r"\b(?:with|to|for|in)\b", before)
        repl_clause = before[with_match.end():].strip() if with_match else before
        repl_pieces = [
            p for _, p in _find_pieces_in_text(repl_clause)
            if p not in intent.preserve_pieces
        ]
        if not repl_pieces:
            repl_pieces = [
                p for _, p in _find_pieces_in_text(before)
                if p not in intent.preserve_pieces and p != intent.target_piece
            ]
        repl_colours = _find_colours_in_text(repl_clause)
        intent.replacement_piece = repl_pieces[0] if repl_pieces else intent.target_piece
        intent.replacement_colour = repl_colours[0][1] if repl_colours else None
        intent.tone = _extract_tone(repl_clause)
        intent.action = "replace"
        return intent

    # 3. Pattern B: "replace/swap/change/switch <target> with/for/to <replacement>"
    swap_match = re.search(
        r"\b(?:replace|swap|change|switch|trade)\s+(.+?)\s+\b(?:with|for|to|into)\b\s+(.+)",
        clean,
    )
    if swap_match:
        target_clause = swap_match.group(1).strip()
        repl_clause = swap_match.group(2).strip()

        target_pieces = _find_pieces_in_text(target_clause)
        target_colours = _find_colours_in_text(target_clause)
        repl_pieces = _find_pieces_in_text(repl_clause)
        repl_colours = _find_colours_in_text(repl_clause)

        intent.target_piece = target_pieces[0][1] if target_pieces else None
        intent.target_colour = target_colours[0][1] if target_colours else None
        intent.replacement_piece = repl_pieces[0][1] if repl_pieces else intent.target_piece
        intent.replacement_colour = repl_colours[0][1] if repl_colours else None
        intent.tone = _extract_tone(repl_clause)
        intent.style_direction = _extract_style_direction(repl_clause)
        if intent.target_piece or intent.target_colour or intent.replacement_piece or intent.tone or intent.replacement_colour:
            intent.action = "replace"
            return intent

    # 4. Pattern C: Remove ("remove the handbag", "take off the jacket", "without dupatta", "drop shoes")
    if re.search(r"\b(?:remove|take\s+off|drop|delete|lose|skip|without|no)\b", clean):
        pieces = _find_pieces_in_text(clean)
        colours = _find_colours_in_text(clean)
        if pieces:
            intent.action = "remove"
            intent.target_piece = pieces[0][1]
            intent.target_colour = colours[0][1] if colours else None
            return intent

    # 5. Pattern D: Add ("add a bag", "include a dupatta", "pair with a jacket", "put on heels")
    if re.search(r"\b(?:add|include|put\s+on|throw\s+on|give\s+me|need\s+a|needs\s+a|pair\s+(?:this|it)?\s*with|match\s+with)\b", clean):
        pieces = [p for _, p in _find_pieces_in_text(clean) if p not in intent.preserve_pieces]
        colours = _find_colours_in_text(clean)
        if pieces:
            intent.action = "add"
            intent.replacement_piece = pieces[0]
            intent.replacement_colour = colours[0][1] if colours else None
            intent.tone = _extract_tone(clean)
            intent.style_direction = _extract_style_direction(clean)
            return intent

    # 6. Pattern E: Implicit replace ("use a skirt instead", "try a beige bag", "different shoes", "lighter trousers", "white shirt instead")
    pieces = [p for _, p in _find_pieces_in_text(clean) if p not in intent.preserve_pieces]
    colours = _find_colours_in_text(clean)
    tone = _extract_tone(clean)
    style_dir = _extract_style_direction(clean)

    if pieces and (
        re.search(r"\b(?:instead|different|another|other|try|use|wear|change|swap|replace|switch|make)\b", clean)
        or colours
        or tone
    ):
        intent.action = "replace"
        intent.target_piece = pieces[0]
        intent.replacement_piece = pieces[-1]
        intent.replacement_colour = colours[-1][1] if colours else None
        intent.tone = tone
        intent.style_direction = style_dir
        return intent

    # 7. Pattern F: Overall style / formality shift ("make this outfit more casual", "dress it up", "more formal", "more desi")
    if style_dir is not None:
        intent.action = "style_shift"
        intent.style_direction = style_dir
        return intent

    # 8. Pattern G: Color / tone shift on the outfit ("something lighter", "something darker", "make it brighter")
    if tone is not None or colours:
        if pieces:
            intent.action = "replace"
            intent.target_piece = pieces[0]
            intent.replacement_piece = pieces[0]
            intent.replacement_colour = colours[0][1] if colours else None
            intent.tone = tone
            return intent
        # If user said "make it lighter" / "something in blue" without naming a piece,
        # treat as ambiguous or ask which piece to change if there's no target piece.
        intent.action = "ambiguous"
        intent.tone = tone
        intent.replacement_colour = colours[0][1] if colours else None
        return intent

    return intent


def _find_target_in_outfit(
    current_items: Sequence[WardrobeItem],
    target_piece: str | None,
    target_colour: str | None,
    preserve_pieces: Sequence[str] = (),
) -> WardrobeItem | None:
    """Locate the item in the current outfit targeted for removal or replacement."""
    candidates = list(current_items)
    if target_piece:
        matched = [item for item in candidates if _matches_piece(item, target_piece)]
        if not matched:
            # Fallback: match by resolved slot if specific subtype didn't match current outfit
            spec = EDIT_PIECE_SPECS.get(target_piece)
            if spec is not None:
                slot = spec[2]
                matched = [
                    item for item in candidates
                    if resolve_slot(item) == slot
                    and not any(_matches_piece(item, p) for p in preserve_pieces)
                ]
        candidates = matched

    if target_colour and candidates:
        coloured = [item for item in candidates if _matches_colour(item, target_colour)]
        if coloured:
            candidates = coloured

    if not candidates:
        return None
    return candidates[0]


def _filter_wardrobe_candidates(
    wardrobe_items: Sequence[WardrobeItem],
    *,
    exclude_ids: set[int],
    piece_key: str | None,
    expected_slot: str | None,
    colour: str | None,
    tone: str | None,
    reference_item: WardrobeItem | None,
) -> tuple[list[WardrobeItem], str]:
    """Filter authenticated user's wardrobe for valid replacement/addition options."""
    pool = [item for item in wardrobe_items if item.item_id not in exclude_ids]

    if piece_key:
        pool = [item for item in pool if _matches_piece(item, piece_key)]
        if not pool:
            return [], f"I couldn't find any {piece_key} in your wardrobe."
    elif expected_slot:
        pool = [item for item in pool if resolve_slot(item) == expected_slot]
        if not pool:
            return [], f"I couldn't find another {expected_slot} item in your wardrobe."

    if colour:
        coloured = [item for item in pool if _matches_colour(item, colour)]
        if not coloured:
            piece_label = piece_key or expected_slot or "item"
            return [], f"I couldn't find a {colour} {piece_label} in your wardrobe."
        pool = coloured

    if tone == "lighter":
        ref_lum = _effective_luminance(reference_item) if reference_item else 120.0
        lighter = [
            item for item in pool
            if _effective_luminance(item) > ref_lum + 25.0
            or (_effective_luminance(item) >= 170.0 and _effective_luminance(item) > ref_lum + 5.0)
        ]
        if not lighter:
            piece_label = piece_key or expected_slot or "item"
            return [], f"Your wardrobe doesn't have a lighter-coloured {piece_label} to swap in."
        pool = lighter
    elif tone == "darker":
        ref_lum = _effective_luminance(reference_item) if reference_item else 140.0
        darker = [
            item for item in pool
            if _effective_luminance(item) < ref_lum - 25.0
            or (_effective_luminance(item) <= 85.0 and _effective_luminance(item) < ref_lum - 5.0)
        ]
        if not darker:
            piece_label = piece_key or expected_slot or "item"
            return [], f"Your wardrobe doesn't have a darker-coloured {piece_label} to swap in."
        pool = darker
    elif tone == "neutral":
        neutrals = [item for item in pool if is_neutral(_hex_rgb(item.color_hex))]
        if not neutrals:
            piece_label = piece_key or expected_slot or "item"
            return [], f"Your wardrobe doesn't have a neutral-coloured {piece_label} to swap in."
        pool = neutrals

    return pool, ""


def _pick_best_outfit(
    candidate_combos: Sequence[tuple[WardrobeItem, ...]],
    predict_fn: Callable[[Mapping[str, float | int | None]], dict],
    *,
    locked_ids: frozenset[int],
    occasion: str | None,
    feedback: FeedbackProfile | None,
    bonus_fn: Callable[[Sequence[WardrobeItem]], float] | None = None,
) -> dict | None:
    best_entry: dict | None = None
    best_score = -1e9
    for combo in candidate_combos:
        if not _is_valid_combo(combo, require_complete=False):
            continue
        entry = evaluate_outfit(
            combo,
            predict_fn,
            selected_ids=locked_ids,
            occasion=occasion,
            feedback=feedback,
        )
        score = entry["rank_score"] + (bonus_fn(combo) if bonus_fn else 0.0)
        if score > best_score:
            best_score = score
            best_entry = entry
    return best_entry


def edit_outfit_with_instruction(
    current_item_ids: Sequence[int],
    instruction: str,
    wardrobe_items: Sequence[WardrobeItem],
    predict_fn: Callable[[Mapping[str, float | int | None]], dict],
    *,
    locked_item_ids: Sequence[int] = (),
    occasion: str | None = None,
    feedback: FeedbackProfile | None = None,
) -> dict:
    """Apply a natural-language modification to an outfit using only the user's wardrobe."""
    by_id = {item.item_id: item for item in wardrobe_items}
    current_items = [by_id[i] for i in dict.fromkeys(current_item_ids) if i in by_id]
    if not current_items:
        return {
            "modified": False,
            "status": "invalid_request",
            "message": "The current outfit items could not be found in your wardrobe.",
            "intent": "invalid",
            "outfit": None,
            "added_item_ids": [],
            "removed_item_ids": [],
            "preserved_item_ids": [],
        }

    locked_set = frozenset(i for i in locked_item_ids if i in by_id)
    intent = parse_edit_instruction(instruction)

    # 1. Ambiguous instruction -> ask a short clarification question
    if intent.action == "ambiguous":
        if intent.tone or intent.replacement_colour:
            piece_names = ", ".join(item.label for item in current_items)
            return {
                "modified": False,
                "status": "needs_clarification",
                "message": (
                    f"Which piece would you like to change? Current pieces: {piece_names}. "
                    "For example, say 'replace the trousers with something lighter'."
                ),
                "intent": "clarification",
                "outfit": None,
                "added_item_ids": [],
                "removed_item_ids": [],
                "preserved_item_ids": [item.item_id for item in current_items],
            }
        return {
            "modified": False,
            "status": "needs_clarification",
            "message": (
                "I'm not sure what change you'd like. Try telling me what to add, remove, "
                "or swap — for example: 'Add a bag', 'Replace the trousers with something lighter', "
                "'Remove the handbag', or 'Make this outfit more casual'."
            ),
            "intent": "clarification",
            "outfit": None,
            "added_item_ids": [],
            "removed_item_ids": [],
            "preserved_item_ids": [item.item_id for item in current_items],
        }

    # 2. REMOVE an item ("Remove the handbag", "Without the dupatta")
    if intent.action == "remove":
        target = _find_target_in_outfit(
            current_items, intent.target_piece, intent.target_colour
        )
        if target is None:
            current_names = ", ".join(item.label for item in current_items)
            return {
                "modified": False,
                "status": "not_found",
                "message": (
                    f"There isn't a {intent.target_piece or 'matching item'} in this outfit right now "
                    f"(current pieces: {current_names})."
                ),
                "intent": "remove",
                "outfit": None,
                "added_item_ids": [],
                "removed_item_ids": [],
                "preserved_item_ids": [item.item_id for item in current_items],
            }
        remaining = [item for item in current_items if item.item_id != target.item_id]
        if not remaining:
            return {
                "modified": False,
                "status": "invalid_request",
                "message": f"Cannot remove {target.label} because it is the only piece left in the outfit.",
                "intent": "remove",
                "outfit": None,
                "added_item_ids": [],
                "removed_item_ids": [],
                "preserved_item_ids": [item.item_id for item in current_items],
            }
        updated_locked = locked_set - {target.item_id}
        entry = evaluate_outfit(
            remaining,
            predict_fn,
            selected_ids=updated_locked,
            occasion=occasion,
            feedback=feedback,
        )
        return {
            "modified": True,
            "status": "updated",
            "message": f"Removed {target.label} from the outfit.",
            "intent": "remove",
            "outfit": entry,
            "added_item_ids": [],
            "removed_item_ids": [target.item_id],
            "preserved_item_ids": [item.item_id for item in remaining],
        }

    # 3. ADD an item ("Add a bag that complements this look", "Add a jacket")
    if intent.action == "add":
        piece_key = intent.replacement_piece
        spec = EDIT_PIECE_SPECS.get(piece_key or "")
        expected_slot = spec[2] if spec else None
        current_ids = {item.item_id for item in current_items}

        # Check if that slot is already occupied (e.g. outfit already has a bag)
        existing_in_slot = [
            item for item in current_items
            if expected_slot and resolve_slot(item) == expected_slot
        ]
        # Exclude items currently in outfit so we pick a new wardrobe item
        candidates, err = _filter_wardrobe_candidates(
            wardrobe_items,
            exclude_ids=current_ids,
            piece_key=piece_key,
            expected_slot=expected_slot,
            colour=intent.replacement_colour,
            tone=intent.tone,
            reference_item=existing_in_slot[0] if existing_in_slot else None,
        )
        if not candidates:
            return {
                "modified": False,
                "status": "no_match",
                "message": err or f"Your wardrobe doesn't contain a suitable {piece_key or 'item'} to add.",
                "intent": "add",
                "outfit": None,
                "added_item_ids": [],
                "removed_item_ids": [],
                "preserved_item_ids": [item.item_id for item in current_items],
            }

        # If the slot is empty, add to current outfit; if occupied (and structurally can't have 2),
        # replace the existing item in that slot only if adding both fails structure.
        valid_combos: list[tuple[WardrobeItem, ...]] = []
        replaced_item: WardrobeItem | None = None
        for cand in candidates:
            trial = (*current_items, cand)
            if _is_valid_combo(trial, require_complete=False):
                valid_combos.append(trial)

        if not valid_combos and existing_in_slot:
            replaced_item = existing_in_slot[0]
            base = [item for item in current_items if item.item_id != replaced_item.item_id]
            for cand in candidates:
                trial = (*base, cand)
                if _is_valid_combo(trial, require_complete=False):
                    valid_combos.append(trial)

        if not valid_combos:
            return {
                "modified": False,
                "status": "no_match",
                "message": (
                    f"Could not add a {piece_key or 'piece'} without breaking outfit structure."
                ),
                "intent": "add",
                "outfit": None,
                "added_item_ids": [],
                "removed_item_ids": [],
                "preserved_item_ids": [item.item_id for item in current_items],
            }

        best = _pick_best_outfit(
            valid_combos,
            predict_fn,
            locked_ids=locked_set,
            occasion=occasion,
            feedback=feedback,
        )
        assert best is not None
        added_ids = [i for i in best["item_ids"] if i not in current_ids]
        removed_ids = [replaced_item.item_id] if replaced_item else []
        added_item = by_id[added_ids[0]]
        if replaced_item:
            msg = f"Swapped {replaced_item.label} for {added_item.label} to complement your outfit."
        else:
            msg = f"Added {added_item.label} from your wardrobe to complete the look."
        return {
            "modified": True,
            "status": "updated",
            "message": msg,
            "intent": "add",
            "outfit": best,
            "added_item_ids": added_ids,
            "removed_item_ids": removed_ids,
            "preserved_item_ids": [
                item.item_id for item in current_items if item.item_id not in removed_ids
            ],
        }

    # 4. REPLACE an item ("pair the same sweater with a skirt instead of jeans",
    #    "replace the black trousers with something lighter")
    if intent.action == "replace":
        repl_piece = intent.replacement_piece
        repl_spec = EDIT_PIECE_SPECS.get(repl_piece or "")
        repl_slot = repl_spec[2] if repl_spec else None

        target = _find_target_in_outfit(
            current_items,
            intent.target_piece or repl_piece,
            intent.target_colour,
            preserve_pieces=intent.preserve_pieces,
        )
        if target is None and repl_slot:
            # Find any item currently occupying the same slot as the replacement piece
            slot_matches = [
                item for item in current_items
                if resolve_slot(item) == repl_slot
                and not any(_matches_piece(item, p) for p in intent.preserve_pieces)
            ]
            if slot_matches:
                target = slot_matches[0]

        if target is None:
            current_names = ", ".join(item.label for item in current_items)
            return {
                "modified": False,
                "status": "not_found",
                "message": (
                    f"I couldn't find {intent.target_piece or 'the requested item'} in this outfit "
                    f"(current pieces: {current_names})."
                ),
                "intent": "replace",
                "outfit": None,
                "added_item_ids": [],
                "removed_item_ids": [],
                "preserved_item_ids": [item.item_id for item in current_items],
            }

        target_slot = resolve_slot(target)
        desired_slot = repl_slot or target_slot
        # If user said "replace black trousers with something lighter" (same piece key, tone set),
        # search within the same category slot if specific trouser keyword would miss generic bottoms
        search_piece = repl_piece
        if (
            intent.target_piece == repl_piece
            and (intent.tone or intent.replacement_colour)
            and search_piece in ("trousers", "shirt")
        ):
            # Keep specific match first, fallback to slot if empty
            pass

        current_ids = {item.item_id for item in current_items}
        candidates, err = _filter_wardrobe_candidates(
            wardrobe_items,
            exclude_ids=current_ids,
            piece_key=search_piece,
            expected_slot=desired_slot,
            colour=intent.replacement_colour,
            tone=intent.tone,
            reference_item=target,
        )
        if not candidates and intent.target_piece == repl_piece and (intent.tone or intent.replacement_colour):
            candidates, err = _filter_wardrobe_candidates(
                wardrobe_items,
                exclude_ids=current_ids,
                piece_key=None,
                expected_slot=desired_slot,
                colour=intent.replacement_colour,
                tone=intent.tone,
                reference_item=target,
            )

        if not candidates:
            return {
                "modified": False,
                "status": "no_match",
                "message": err or f"No suitable replacement for {target.label} was found in your wardrobe.",
                "intent": "replace",
                "outfit": None,
                "added_item_ids": [],
                "removed_item_ids": [],
                "preserved_item_ids": [item.item_id for item in current_items],
            }

        preserved_items = [item for item in current_items if item.item_id != target.item_id]
        valid_combos = [
            (*preserved_items, cand)
            for cand in candidates
            if _is_valid_combo((*preserved_items, cand), require_complete=False)
        ]
        if not valid_combos:
            return {
                "modified": False,
                "status": "no_match",
                "message": (
                    f"None of the matching {repl_piece or desired_slot} items in your wardrobe "
                    "form a valid outfit with the remaining pieces."
                ),
                "intent": "replace",
                "outfit": None,
                "added_item_ids": [],
                "removed_item_ids": [],
                "preserved_item_ids": [item.item_id for item in current_items],
            }

        updated_locked = locked_set - {target.item_id}
        best = _pick_best_outfit(
            valid_combos,
            predict_fn,
            locked_ids=updated_locked,
            occasion=occasion,
            feedback=feedback,
        )
        assert best is not None
        added_ids = [i for i in best["item_ids"] if i not in current_ids]
        added_item = by_id[added_ids[0]]
        return {
            "modified": True,
            "status": "updated",
            "message": f"Replaced {target.label} with {added_item.label} from your wardrobe.",
            "intent": "replace",
            "outfit": best,
            "added_item_ids": added_ids,
            "removed_item_ids": [target.item_id],
            "preserved_item_ids": [item.item_id for item in preserved_items],
        }

    # 5. STYLE SHIFT ("Make this outfit more casual", "Make it more formal", "Make it more desi/western")
    if intent.action == "style_shift":
        direction = intent.style_direction or "casual"
        current_ids = {item.item_id for item in current_items}
        current_formality = sum(item.formality for item in current_items) / len(current_items)

        # Preserve locked/explicitly-kept items first; if none are unlocked, allow swapping non-primary items
        explicitly_preserved = {
            item.item_id for item in current_items
            if any(_matches_piece(item, p) for p in intent.preserve_pieces)
        }
        protected = locked_set | explicitly_preserved
        swappable = [item for item in current_items if item.item_id not in protected]
        if not swappable:
            # Keep the primary core garment (top / all-body) protected, allow swapping other pieces
            primary = next(
                (i for i in current_items if resolve_slot(i) in ("all-body", "tops")),
                current_items[0],
            )
            swappable = [item for item in current_items if item.item_id != primary.item_id]

        def _improves_style(combo: Sequence[WardrobeItem]) -> tuple[bool, float]:
            new_formality = sum(item.formality for item in combo) / len(combo)
            if direction == "casual":
                # Also reward casual pieces like jeans, sneakers, t-shirts, hoodies
                casual_hits = sum(
                    1 for i in combo
                    if any(w in _item_search_text(i) for w in ("jean", "denim", "sneaker", "tee", "t-shirt", "hoodie", "casual"))
                )
                old_casual_hits = sum(
                    1 for i in current_items
                    if any(w in _item_search_text(i) for w in ("jean", "denim", "sneaker", "tee", "t-shirt", "hoodie", "casual"))
                )
                improved = (new_formality < current_formality - 0.05) or (casual_hits > old_casual_hits and new_formality <= current_formality)
                delta = (current_formality - new_formality) * 0.35 + (casual_hits - old_casual_hits) * 0.12
                return improved, delta
            if direction == "formal":
                formal_hits = sum(
                    1 for i in combo
                    if any(w in _item_search_text(i) for w in ("heel", "blazer", "trouser", "formal", "festive", "gown", "suit", "saree", "dupatta"))
                )
                old_formal_hits = sum(
                    1 for i in current_items
                    if any(w in _item_search_text(i) for w in ("heel", "blazer", "trouser", "formal", "festive", "gown", "suit", "saree", "dupatta"))
                )
                improved = (new_formality > current_formality + 0.05) or (formal_hits > old_formal_hits and new_formality >= current_formality)
                delta = (new_formality - current_formality) * 0.35 + (formal_hits - old_formal_hits) * 0.12
                return improved, delta
            if direction == "desi":
                old_desi = sum(1 for i in current_items if _item_style_family(i) == "desi")
                new_desi = sum(1 for i in combo if _item_style_family(i) == "desi")
                return new_desi > old_desi, (new_desi - old_desi) * 0.3
            if direction == "western":
                old_west = sum(1 for i in current_items if _item_style_family(i) == "western")
                new_west = sum(1 for i in combo if _item_style_family(i) == "western")
                return new_west > old_west, (new_west - old_west) * 0.3
            return False, 0.0

        candidate_combos: list[tuple[WardrobeItem, ...]] = []
        combo_bonuses: dict[frozenset[int], float] = {}

        # A. Single-item swaps on swappable pieces
        for target in swappable:
            slot = resolve_slot(target)
            if not slot:
                continue
            others = [item for item in current_items if item.item_id != target.item_id]
            for cand in wardrobe_items:
                if cand.item_id in current_ids or resolve_slot(cand) != slot:
                    continue
                trial = (*others, cand)
                if not _is_valid_combo(trial, require_complete=False):
                    continue
                improved, delta = _improves_style(trial)
                if improved:
                    key = frozenset(item.item_id for item in trial)
                    if key not in combo_bonuses:
                        candidate_combos.append(trial)
                        combo_bonuses[key] = delta

        # B. Adding a style-defining optional piece (e.g. dupatta for desi, blazer for formal, sneakers for casual)
        for cand in wardrobe_items:
            if cand.item_id in current_ids:
                continue
            slot = resolve_slot(cand)
            if slot not in ("outerwear", "scarves", "shoes", "bags", "accessories"):
                continue
            trial = (*current_items, cand)
            if not _is_valid_combo(trial, require_complete=False):
                continue
            improved, delta = _improves_style(trial)
            if improved:
                key = frozenset(item.item_id for item in trial)
                if key not in combo_bonuses:
                    candidate_combos.append(trial)
                    combo_bonuses[key] = delta

        # C. Removing a formal/casual optional piece (e.g. drop formal blazer/heels when making casual)
        for target in swappable:
            slot = resolve_slot(target)
            if slot not in ("outerwear", "scarves", "bags", "accessories"):
                continue
            trial = tuple(item for item in current_items if item.item_id != target.item_id)
            if len(trial) < 2 or not _is_valid_combo(trial, require_complete=True):
                continue
            improved, delta = _improves_style(trial)
            if improved:
                key = frozenset(item.item_id for item in trial)
                if key not in combo_bonuses:
                    candidate_combos.append(trial)
                    combo_bonuses[key] = delta

        if not candidate_combos:
            return {
                "modified": False,
                "status": "no_match",
                "message": (
                    f"Your wardrobe doesn't have more {direction} alternatives that keep your "
                    "selected piece(s) and improve this outfit."
                ),
                "intent": f"style_shift:{direction}",
                "outfit": None,
                "added_item_ids": [],
                "removed_item_ids": [],
                "preserved_item_ids": [item.item_id for item in current_items],
            }

        best = _pick_best_outfit(
            candidate_combos,
            predict_fn,
            locked_ids=locked_set,
            occasion=occasion,
            feedback=feedback,
            bonus_fn=lambda c: combo_bonuses.get(frozenset(i.item_id for i in c), 0.0),
        )
        assert best is not None
        new_ids = set(best["item_ids"])
        added_ids = [i for i in best["item_ids"] if i not in current_ids]
        removed_ids = [item.item_id for item in current_items if item.item_id not in new_ids]
        preserved_ids = [item.item_id for item in current_items if item.item_id in new_ids]

        if added_ids and removed_ids:
            msg = (
                f"Made the outfit more {direction} by swapping "
                f"{by_id[removed_ids[0]].label} for {by_id[added_ids[0]].label}."
            )
        elif added_ids:
            msg = f"Made the outfit more {direction} by adding {by_id[added_ids[0]].label}."
        else:
            msg = f"Made the outfit more {direction} by removing {by_id[removed_ids[0]].label}."

        return {
            "modified": True,
            "status": "updated",
            "message": msg,
            "intent": f"style_shift:{direction}",
            "outfit": best,
            "added_item_ids": added_ids,
            "removed_item_ids": removed_ids,
            "preserved_item_ids": preserved_ids,
        }

    return {
        "modified": False,
        "status": "needs_clarification",
        "message": "Please clarify which piece or style you'd like to change.",
        "intent": "clarification",
        "outfit": None,
        "added_item_ids": [],
        "removed_item_ids": [],
        "preserved_item_ids": [item.item_id for item in current_items],
    }
