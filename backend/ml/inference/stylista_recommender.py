"""
Stylista — desi outfit recommender.

Builds complete outfits from a wardrobe of classified garments and ranks them with explainable rules:
  • outfit templates (what goes with what in desi dressing)
  • colour harmony (matching, analogous, complementary, neutrals)
  • pattern balance (one statement piece, calmer pieces around it)
  • formality consistency (casual / semi-formal / festive / bridal should not be mixed)
  • dupatta coordination (contrast with the kurta, tie in with the shalwar)
  • visual coherence from CLIP image embeddings (optional)

Each wardrobe item is a dict:
  {"id": str, "label": str, "image": path, "color_rgb": (r,g,b), "busy": 0..1, "formality": 0..3, "emb": np.ndarray|None}
"""
import colorsys, itertools, random
import numpy as np

# --------------------------------------------------------------------------------------------
# 1. Garment roles (works with IndoFashion label spellings and Stylista's 23 western classes)
# --------------------------------------------------------------------------------------------
# The 23 western classes (DeepFashion) → outfit roles
WESTERN_ROLES = {
    "women_tees_tanks": "w_top", "women_graphic_tees": "w_top", "women_blouses_shirts": "w_top",
    "women_sweaters": "w_top", "women_sweatshirts_hoodies": "w_top",
    "women_cardigans": "w_layer", "women_jackets_coats": "w_layer",
    "women_dresses": "w_dress", "women_rompers_jumpsuits": "w_dress",
    "women_pants": "bottom_pants", "women_denim": "bottom_denim", "women_leggings": "bottom_leggings",
    "women_shorts": "bottom_shorts", "women_skirts": "bottom_skirt",
    "men_tees_tanks": "m_top", "men_shirts_polos": "m_top", "men_sweaters": "m_top",
    "men_sweatshirts_hoodies": "m_top", "men_jackets_vests": "m_layer", "men_suiting": "m_suit",
    "men_pants": "m_bottom", "men_denim": "m_bottom", "men_shorts": "m_shorts",
}

# Labels added by the V6 garment model.
NEW_ROLES = {"shoes": "shoes", "heels": "w_shoes", "sandals_flats": "shoes", "bag": "bag", "scarf_hijab": "hijab"}


def role_of(label):
    l = str(label).lower().replace("-", "_").replace(" ", "_")
    if l in WESTERN_ROLES:
        return WESTERN_ROLES[l]
    if l in NEW_ROLES:
        return NEW_ROLES[l]
    if "mojari" in l:
        return "m_shoes" if ("men" in l and "women" not in l) else "w_shoes"
    if "kurta" in l:
        return "m_kurta" if ("men" in l and "women" not in l) else "kurta"
    for key, role in (("sherwani", "m_sherwani"), ("nehru", "m_jacket"), ("lehenga", "lehenga"),
                      ("saree", "saree"), ("sari", "saree"), ("gown", "gown"), ("dupatta", "dupatta"),
                      ("blouse", "blouse"), ("petticoat", "petticoat"), ("palazzo", "bottom_palazzo"),
                      ("dhoti", "bottom_dhoti"), ("legging", "bottom_salwar"), ("salwar", "bottom_salwar"),
                      ("shalwar_kameez", "suit_desi"), ("traditional", "suit_desi"),
                      ("hijab", "hijab"), ("scarf", "hijab"),
                      ("bag", "bag"), ("purse", "bag"), ("clutch", "bag"), ("handbag", "bag"),
                      ("accessor", "accessory"), ("jewel", "accessory"), ("watch", "accessory")):
        if key in l:
            return role
    return None

BOTTOM_NAMES = {"bottom_salwar": "shalwar / churidar", "bottom_leggings": "leggings", "bottom_palazzo": "palazzo",
                "bottom_dhoti": "dhoti pants", "bottom_pants": "straight trousers", "bottom_denim": "jeans",
                "bottom_shorts": "shorts", "bottom_skirt": "skirt", "m_bottom": "trousers", "m_shorts": "shorts"}

# style: "desi", "western" or "fusion". pref = how well each bottom suits the top (1 = classic pairing).
TEMPLATES = [
    # ---------------- desi ----------------
    {"name": "Kurta + bottom (+ dupatta)", "style": "desi", "gender": "women",
     "required": [("kurta", ["kurta"]),
                  ("bottom", ["bottom_salwar", "bottom_leggings", "bottom_palazzo", "bottom_pants", "bottom_dhoti", "bottom_denim"])],
     "optional": [("dupatta", ["dupatta"]), ("shoes", ["w_shoes"])],
     "pref": {"bottom_salwar": 1.0, "bottom_leggings": 0.9, "bottom_pants": 0.9, "bottom_palazzo": 0.9, "bottom_dhoti": 0.75, "bottom_denim": 0.6},
     "ensemble": False, "key": ["dupatta"]},
    {"name": "Gown / Anarkali + churidar (+ dupatta)", "style": "desi", "gender": "women",
     "required": [("gown", ["gown"]), ("bottom", ["bottom_salwar", "bottom_leggings", "bottom_pants", "bottom_palazzo"])],
     "optional": [("dupatta", ["dupatta"]), ("shoes", ["w_shoes"])],
     "pref": {"bottom_salwar": 1.0, "bottom_leggings": 0.95, "bottom_pants": 0.8, "bottom_palazzo": 0.55},
     "ensemble": False, "key": ["dupatta"]},
    {"name": "Lehenga + blouse + dupatta", "style": "desi", "gender": "women",
     "required": [("lehenga", ["lehenga"]), ("blouse", ["blouse"])],
     "optional": [("dupatta", ["dupatta"]), ("shoes", ["w_shoes"])],
     "pref": {}, "ensemble": True, "key": ["dupatta"]},
    {"name": "Saree + blouse", "style": "desi", "gender": "women",
     "required": [("saree", ["saree"]), ("blouse", ["blouse"])],
     "optional": [("petticoat", ["petticoat"]), ("shoes", ["w_shoes"])],
     "pref": {}, "ensemble": True, "key": []},
    {"name": "Men's kurta + trousers (+ Nehru jacket)", "style": "desi", "gender": "men",
     "required": [("kurta", ["m_kurta"])],
     "optional": [("bottom", ["m_bottom"]), ("jacket", ["m_jacket"]), ("shoes", ["m_shoes"])],
     "pref": {}, "ensemble": False, "key": ["bottom", "jacket"]},
    {"name": "Sherwani (+ mojari)", "style": "desi", "gender": "men",
     "required": [("sherwani", ["m_sherwani"])],
     "optional": [("shoes", ["m_shoes"])],
     "pref": {}, "ensemble": True, "key": ["shoes"]},
    # ---------------- western ----------------
    {"name": "Top + bottom (+ layer)", "style": "western", "gender": "women",
     "required": [("top", ["w_top"]),
                  ("bottom", ["bottom_denim", "bottom_pants", "bottom_skirt", "bottom_shorts", "bottom_leggings"])],
     "optional": [("layer", ["w_layer"])],
     "pref": {"bottom_denim": 1.0, "bottom_pants": 0.95, "bottom_skirt": 0.9, "bottom_shorts": 0.8, "bottom_leggings": 0.7},
     "ensemble": False, "key": []},
    {"name": "Dress / jumpsuit (+ layer)", "style": "western", "gender": "women",
     "required": [("dress", ["w_dress"])],
     "optional": [("layer", ["w_layer"])],
     "pref": {}, "ensemble": False, "key": []},
    {"name": "Men's top + trousers (+ jacket)", "style": "western", "gender": "men",
     "required": [("top", ["m_top"]), ("bottom", ["m_bottom", "m_shorts"])],
     "optional": [("layer", ["m_layer"])],
     "pref": {"m_bottom": 1.0, "m_shorts": 0.8}, "ensemble": False, "key": []},
    {"name": "Suit (+ shirt)", "style": "western", "gender": "men",
     "required": [("suit", ["m_suit"])],
     "optional": [("top", ["m_top"])],
     "pref": {}, "ensemble": False, "key": ["top"]},
    # ---------------- fusion ----------------
    {"name": "Fusion: kurta + western layer", "style": "fusion", "gender": "women",
     "required": [("kurta", ["kurta"]), ("bottom", ["bottom_denim", "bottom_pants"]), ("layer", ["w_layer"])],
     "optional": [], "pref": {"bottom_denim": 0.9, "bottom_pants": 1.0}, "ensemble": False, "key": []},
    {"name": "Fusion: men's kurta + jeans/trousers + jacket", "style": "fusion", "gender": "men",
     "required": [("kurta", ["m_kurta"]), ("bottom", ["m_bottom"]), ("layer", ["m_layer", "m_jacket"])],
     "optional": [], "pref": {}, "ensemble": False, "key": []},
]

FORMALITY_NAMES = ["casual", "semi-formal", "festive", "bridal"]

# --------------------------------------------------------------------------------------------
# 2. Colour
# --------------------------------------------------------------------------------------------
NAMED = {"white": (245, 245, 240), "off-white": (235, 225, 205), "cream": (240, 228, 190), "beige": (210, 190, 155),
         "grey": (128, 128, 128), "charcoal": (60, 60, 65), "black": (20, 20, 20), "navy": (25, 35, 80),
         "blue": (40, 90, 190), "sky blue": (130, 185, 230), "teal": (0, 128, 128), "green": (40, 140, 70),
         "bottle green": (15, 75, 45), "mint": (170, 225, 195), "olive": (110, 115, 50), "yellow": (240, 205, 40),
         "mustard": (200, 150, 30), "orange": (235, 120, 30), "peach": (245, 180, 145), "rust": (170, 75, 40),
         "red": (200, 30, 40), "maroon": (115, 20, 35), "pink": (235, 120, 165), "hot pink": (220, 30, 120),
         "magenta": (190, 40, 150), "purple": (110, 50, 140), "lavender": (190, 170, 220), "gold": (200, 165, 80),
         "brown": (110, 70, 40), "silver": (190, 190, 195)}

def color_name(rgb):
    rgb = np.array(rgb, dtype=float)
    return min(NAMED, key=lambda n: np.sum((np.array(NAMED[n]) - rgb) ** 2))

def hsv(rgb):
    h, s, v = colorsys.rgb_to_hsv(*(np.array(rgb, dtype=float) / 255.0))
    return h * 360, s, v

def is_neutral(rgb):
    h, s, v = hsv(rgb)
    return s < 0.18 or v < 0.2 or (v > 0.88 and s < 0.25) or (color_name(rgb) in ("beige", "cream", "off-white", "gold", "silver"))

def colors_match(rgb1, rgb2):
    """True when two pieces are visibly the same colour family (used for 'ties in with')."""
    if color_name(rgb1) == color_name(rgb2):
        return True
    if is_neutral(rgb1) or is_neutral(rgb2):
        return False
    (h1, s1, v1), (h2, s2, v2) = hsv(rgb1), hsv(rgb2)
    d = abs(h1 - h2); d = min(d, 360 - d)
    return d <= 20 and abs(v1 - v2) < 0.35

def harmony(rgb1, rgb2):
    """0..1 score and the name of the relationship between two colours."""
    n1, n2 = is_neutral(rgb1), is_neutral(rgb2)
    if n1 and n2:
        return 0.8, "neutral + neutral"
    if n1 or n2:
        return 0.92, "a neutral that goes with anything"
    (h1, s1, _), (h2, s2, _) = hsv(rgb1), hsv(rgb2)
    d = abs(h1 - h2); d = min(d, 360 - d)
    if d <= 20:  return 0.88, "matching tones"
    if d <= 45:  return 0.8, "analogous colours"
    if d >= 140: return 0.86, "complementary contrast"
    if 100 <= d < 140: return 0.68, "triadic contrast"
    soft = min(s1, s2) < 0.35
    return (0.62 if soft else 0.42), ("soft contrast" if soft else "clashing colours")

# --------------------------------------------------------------------------------------------
# 3. Scoring
# --------------------------------------------------------------------------------------------
W = {"color": 0.30, "pattern": 0.18, "formality": 0.15, "role": 0.12, "coherence": 0.07, "dupatta": 0.06,
     "completeness": 0.12}

LABEL_NAMES = [("graphic", "graphic tee"), ("tees", "tee"), ("blouses", "blouse/shirt"), ("shirts_polos", "shirt/polo"),
               ("sweatshirt", "hoodie/sweatshirt"), ("cardigan", "cardigan"), ("sweater", "sweater"),
               ("jackets_coats", "jacket/coat"), ("jackets_vests", "jacket/vest"), ("rompers", "jumpsuit"),
               ("dresses", "dress"), ("suiting", "suit"), ("skirt", "skirt"), ("shorts", "shorts"),
               ("women_denim", "jeans"), ("men_denim", "jeans"), ("women_pants", "trousers"), ("men_pants", "trousers"),
               ("women_leggings", "leggings"), ("mojari", "khussa/mojari"), ("nehru", "waistcoat/Nehru jacket"),
               ("sherwani", "sherwani"), ("kurta", "kurta"), ("lehenga", "lehenga"), ("saree", "saree"),
               ("gown", "gown"), ("dupatta", "dupatta"), ("blouse", "blouse"), ("petticoat", "petticoat"),
               ("palazzo", "palazzo"), ("dhoti", "dhoti pants"), ("salwar", "shalwar"),
               ("shalwar_kameez", "shalwar kameez"), ("hijab", "hijab"), ("bag", "bag"),
               ("accessor", "accessory"), ("shoe", "shoes")]

def piece(item):
    l = str(item["label"]).lower().replace("-", "_")
    return next((name for key, name in LABEL_NAMES if key in l), str(item["label"]))

def _cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

def score_outfit(parts, template):
    """parts: dict slot -> item. Returns (score 0..1, component dict, list of reasons)."""
    items = list(parts.values())
    reasons, comp = [], {}
    # colour: average over all pairs, explained for the main pair
    pairs = list(itertools.combinations(parts.items(), 2))
    hs = [harmony(a["color_rgb"], b["color_rgb"])[0] for (_, a), (_, b) in pairs] or [0.8]
    comp["color"] = float(np.mean(hs))
    slots = list(parts)
    if len(slots) >= 2:
        a, b = parts[slots[0]], parts[slots[1]]
        h, why = harmony(a["color_rgb"], b["color_rgb"])
        reasons.append(f"{color_name(a['color_rgb'])} {piece(a)} + {color_name(b['color_rgb'])} {piece(b)}: {why}")
    # pattern: one statement piece is ideal; ensembles (lehenga, saree, sherwani) are allowed to be rich
    busy = [i["busy"] for i in items]
    n_busy = sum(b > 0.6 for b in busy)
    if template["ensemble"]:
        comp["pattern"] = 0.85 if n_busy <= 2 else 0.7
    else:
        comp["pattern"] = {0: 0.75, 1: 1.0, 2: 0.5}.get(n_busy, 0.3)
        if n_busy == 1:
            star = max(parts, key=lambda k: parts[k]["busy"])
            reasons.append(f"the {piece(parts[star])} is the statement piece; the rest stays calm")
        elif n_busy >= 2:
            reasons.append("several busy prints compete with each other")
    # formality: everything should be dressed up to the same level
    f = [i["formality"] for i in items]
    spread = max(f) - min(f)
    comp["formality"] = float(max(0.0, 1 - spread / 1.5))
    lvl = FORMALITY_NAMES[int(round(np.clip(np.mean(f), 0, 3)))]
    reasons.append(f"overall look: {lvl}" + ("" if spread < 1 else " (pieces differ in formality)"))
    # role preference (e.g. churidar is the classic choice under a gown)
    comp["role"] = 1.0
    if "bottom" in parts and template["pref"]:
        r = role_of(parts["bottom"]["label"])
        comp["role"] = template["pref"].get(r, 0.6)
        if comp["role"] >= 0.9:
            reasons.append(f"{BOTTOM_NAMES.get(r, r)} is a classic pairing for this look")
    # visual coherence from CLIP embeddings
    embs = [i.get("emb") for i in items if i.get("emb") is not None]
    if len(embs) >= 2:
        sims = [_cos(a, b) for a, b in itertools.combinations(embs, 2)]
        comp["coherence"] = float(np.clip((np.mean(sims) - 0.5) / 0.4, 0, 1))
    else:
        comp["coherence"] = 0.5
    # dupatta: contrast with the kurta's pattern, tie in with the bottom's colour
    comp["dupatta"] = 0.5
    if "dupatta" in parts:
        d = parts["dupatta"]; top = parts.get("kurta") or parts.get("gown") or parts.get("blouse") or parts.get("top")
        bonus = 0.5
        if top is not None and (top["busy"] > 0.6) != (d["busy"] > 0.6):
            bonus += 0.25; reasons.append("dupatta balances the top (one printed, one plain)")
        if "bottom" in parts and colors_match(d["color_rgb"], parts["bottom"]["color_rgb"]):
            if True:
                bonus += 0.25; reasons.append(f"{color_name(d['color_rgb'])} dupatta ties in with the {piece(parts['bottom'])}")
        comp["dupatta"] = min(bonus, 1.0)
    # completeness: a kurta without a bottom, or a gown without a dupatta, is not a finished look
    key = template.get("key", [])
    n_req = len(template["required"])
    comp["completeness"] = (n_req + sum(k in parts for k in key)) / (n_req + len(key))
    missing = [k for k in key if k not in parts]
    if missing:
        reasons.append("would look more complete with a " + " and a ".join(missing))
    total = sum(W[k] * comp[k] for k in W)
    return float(total), comp, reasons

# --------------------------------------------------------------------------------------------
# 4. Generating outfits from a wardrobe
# --------------------------------------------------------------------------------------------
def enumerate_outfits(wardrobe, max_per_template=5000):
    by_role = {}
    for it in wardrobe:
        r = role_of(it["label"])
        if r: by_role.setdefault(r, []).append(it)
    outfits = []
    for t in TEMPLATES:
        req_lists = [[i for r in roles for i in by_role.get(r, [])] for _, roles in t["required"]]
        if any(len(l) == 0 for l in req_lists):
            continue
        for combo in itertools.islice(itertools.product(*req_lists), max_per_template):
            parts = {slot: it for (slot, _), it in zip(t["required"], combo)}
            base, _, _ = score_outfit(parts, t)
            # add each optional piece only if it improves (or barely changes) the outfit
            for slot, roles in t["optional"]:
                cands = [i for r in roles for i in by_role.get(r, [])]
                best, best_s = None, base - 0.015
                for c in cands:
                    s, _, _ = score_outfit({**parts, slot: c}, t)
                    if s > best_s: best, best_s = c, s
                if best is not None:
                    parts[slot] = best; base = best_s
            outfits.append((t, parts))
    return outfits

def recommend(wardrobe, top_k=10, max_item_reuse=2, max_per_template=4):
    scored = []
    for t, parts in enumerate_outfits(wardrobe):
        s, comp, reasons = score_outfit(parts, t)
        scored.append({"template": t["name"], "parts": parts, "score": s, "components": comp, "reasons": reasons})
    scored.sort(key=lambda o: -o["score"])
    picked, use = [], {}
    for o in scored:                       # keep the list varied: an item may appear at most `max_item_reuse` times
        ids = [p["id"] for p in o["parts"].values()]
        if any(use.get(i, 0) >= max_item_reuse for i in ids):
            continue
        if sum(p["template"] == o["template"] for p in picked) >= max_per_template:
            continue
        picked.append(o)
        for i in ids: use[i] = use.get(i, 0) + 1
        if len(picked) == top_k: break
    return picked, scored

def random_valid_outfits(wardrobe, n=10, seed=0):
    """Random but structurally valid outfits (same templates, random choices) — the comparison group."""
    rng = random.Random(seed); by_role = {}
    for it in wardrobe:
        r = role_of(it["label"])
        if r: by_role.setdefault(r, []).append(it)
    usable = [t for t in TEMPLATES if all(any(by_role.get(r) for r in roles) for _, roles in t["required"])]
    out = []
    for _ in range(n * 20):
        if not usable or len(out) == n: break
        t = rng.choice(usable); parts = {}
        for slot, roles in t["required"]:
            parts[slot] = rng.choice([i for r in roles for i in by_role.get(r, [])])
        for slot, roles in t["optional"]:
            c = [i for r in roles for i in by_role.get(r, [])]
            if c and rng.random() < 0.6: parts[slot] = rng.choice(c)
        s, comp, reasons = score_outfit(parts, t)
        out.append({"template": t["name"], "parts": parts, "score": s, "components": comp, "reasons": reasons})
    return out
