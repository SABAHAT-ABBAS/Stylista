"""Free, local "invisible mannequin" outfit composer.

Each garment cut-out is measured from its own mask (shoulder width for tops,
waistband width for trousers, face-opening width for hijabs), scaled to one
standard body and anchored at the shoulder / waist / hem lines, then layered
with soft contact shadows on a studio-grey background. No paid AI service.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

# Standard figure (pixels on the working canvas)
CANVAS_W, CANVAS_H = 900, 1600
CENTER_X = CANVAS_W // 2
SHOULDER_WIDTH = 300  # flat shoulder-to-shoulder width of a top
WAIST_WIDTH = 235  # flat waistband width of trousers / shalwar
SHOE_PAIR_WIDTH = 230
BACKGROUND = (236, 236, 236)

SLOTS = {
    "tops": "top", "saree blouse": "top", "blouse": "top", "kurti": "longTop", "kameez": "longTop",
    "kurta (men)": "longTop", "dresses": "body", "gown": "body", "saree": "body",
    "sherwani": "body", "suit": "body", "shalwar kameez": "body", "traditional wear": "body",
    "bottoms": "bottom",
    "shalwar": "bottom", "palazzo": "bottom", "petticoat": "bottom", "lehenga": "bottom",
    "outerwear": "layer", "waistcoat": "layer", "shoes": "shoes", "khussa": "shoes",
    "dupatta": "dupatta", "hijab": "hijab", "scarf": "scarf", "scarves": "scarf",
    "bags": "bag", "bag": "bag", "accessories": "accessory", "accessory": "accessory",
}


def slot_for(category_name: str, item_name: str = "") -> str:
    key = " ".join(category_name.strip().lower().split())
    name = " ".join(item_name.strip().lower().split())
    text = f"{key} {name}"
    if "hijab" in text or "headscarf" in text or "headwear" in text:
        return "hijab"
    if any(word in text for word in ("muffler", "scarf", "stole", "shawl")):
        return "scarf"
    if key in ("tops", "top") and any(
        word in name
        for word in (
            "sweater",
            "cardigan",
            "jacket",
            "coat",
            "blazer",
            "overshirt",
            "hoodie",
            "shrug",
            "vest",
            "sweatshirt",
        )
    ):
        return "layer"
    if key in SLOTS:
        return SLOTS[key]
    for words, slot in (
        (("shoe", "sneaker", "heel"), "shoes"), (("bag", "purse", "handbag", "clutch"), "bag"),
        (("accessor", "jewel", "watch"), "accessory"),
        (("jean", "trouser", "skirt"), "bottom"),
        (("jacket", "coat", "cardigan", "sweater", "blazer", "overshirt",
          "hoodie", "shrug", "vest", "sweatshirt"), "layer"),
        (("dress", "gown"), "body"),
        (("hijab",), "hijab"), (("bag",), "bag"),
    ):
        if any(word in text for word in words):
            return slot
    return "top"


# ---------------------------------------------------------------------------
# Mask helpers
# ---------------------------------------------------------------------------
def _alpha(image: Image.Image) -> np.ndarray:
    return np.asarray(image.getchannel("A")) > 40


def remove_small_blobs(image: Image.Image) -> Image.Image:
    """Drop leftover background bits the background remover missed."""
    from scipy import ndimage

    rgba = np.asarray(image.convert("RGBA")).copy()
    solid = rgba[..., 3] > 40
    labels, count = ndimage.label(solid)
    if count > 1:
        sizes = ndimage.sum(solid, labels, range(1, count + 1))
        keep = np.isin(labels, 1 + np.flatnonzero(sizes >= 0.12 * sizes.max()))
        soft_edge = (rgba[..., 3] <= 40) & ndimage.binary_dilation(keep, iterations=3)
        rgba[..., 3] = np.where(keep | soft_edge, rgba[..., 3], 0)
    return Image.fromarray(rgba, "RGBA")


def has_face_opening(image: Image.Image) -> bool:
    """A hijab photographed on a head / mannequin has an enclosed empty face
    opening in its upper half; a flat dupatta or stole does not."""
    from scipy import ndimage

    mask = _alpha(image)
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return False
    mask = mask[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]
    holes = ndimage.binary_fill_holes(mask) & ~mask
    labels, count = ndimage.label(holes)
    if count == 0:
        return False
    area = mask.size
    for index in range(1, count + 1):
        ys, xs = np.nonzero(labels == index)
        if ys.size > 0.015 * area and ys.mean() < 0.6 * mask.shape[0]:
            return True
    return False


def clean_cutout(image: Image.Image) -> Image.Image:
    """Crop to the garment and drop a thin hanger hook / stand above or below it."""
    image = remove_small_blobs(image)
    mask = _alpha(image)
    if not mask.any():
        return image
    widths = mask.sum(axis=1)
    peak = widths.max()
    rows = np.flatnonzero(widths > 0)
    top, bottom = rows[0], rows[-1]
    # Hanger hook / mannequin neck: leading rows much narrower than the garment.
    while top < bottom and widths[top] < 0.12 * peak:
        top += 1
    # Dress-form pole under a top: trailing narrow rows.
    while bottom > top and widths[bottom] < 0.12 * peak:
        bottom -= 1
    cleaned = np.asarray(image).copy()
    cleaned[:top, :, 3] = 0
    cleaned[bottom + 1:, :, 3] = 0
    out = Image.fromarray(cleaned, "RGBA")
    box = out.getchannel("A").point(lambda v: 255 if v > 40 else 0).getbbox()
    return out.crop(box) if box else out


def _central_segment(row: np.ndarray) -> tuple[int, int] | None:
    """Columns of the filled run that contains (or is nearest to) the centre."""
    cols = np.flatnonzero(row)
    if cols.size == 0:
        return None
    center = row.size // 2
    breaks = np.flatnonzero(np.diff(cols) > 2)
    starts = np.r_[cols[0], cols[breaks + 1]]
    ends = np.r_[cols[breaks], cols[-1]]
    best = min(range(len(starts)), key=lambda i: 0 if starts[i] <= center <= ends[i]
               else min(abs(starts[i] - center), abs(ends[i] - center)))
    return int(starts[best]), int(ends[best])


@dataclass
class Measure:
    width: float  # reference width in source pixels
    center_x: float  # reference centre column
    anchor_y: float  # source row that sits on the body anchor line


def measure_top(image: Image.Image) -> Measure:
    """Shoulder width of a top / kurti / dress, ignoring sleeves."""
    mask = _alpha(image)
    h = mask.shape[0]
    candidates = []
    for fraction in (0.25, 0.3, 0.35, 0.4):
        seg = _central_segment(mask[int(h * fraction)])
        if seg:
            candidates.append(seg)
    full = mask.sum(axis=1).max()
    if candidates:
        widths = [e - s for s, e in candidates]
        s, e = candidates[int(np.argmin(widths))]
        torso = e - s
        # Sleeves attached all the way down (no gap): estimate the torso.
        if torso > 0.85 * full:
            torso = 0.62 * full
            center = (s + e) / 2
        else:
            center = (s + e) / 2
    else:
        torso, center = 0.6 * mask.shape[1], mask.shape[1] / 2
    rows = np.flatnonzero(mask.any(axis=1))
    return Measure(width=max(torso, 10), center_x=center, anchor_y=float(rows[0]))


def measure_bottom(image: Image.Image) -> Measure:
    """Waistband width (top rows) of trousers / shalwar / skirt."""
    mask = _alpha(image)
    rows = np.flatnonzero(mask.any(axis=1))
    first = rows[0]
    band = mask[first: first + max(3, int(0.04 * mask.shape[0]))]
    cols = np.flatnonzero(band.any(axis=0))
    width = cols[-1] - cols[0] if cols.size else mask.shape[1]
    center = (cols[0] + cols[-1]) / 2 if cols.size else mask.shape[1] / 2
    return Measure(width=max(width, 10), center_x=center, anchor_y=float(first))


def measure_full(image: Image.Image) -> Measure:
    mask = _alpha(image)
    cols = np.flatnonzero(mask.any(axis=0))
    rows = np.flatnonzero(mask.any(axis=1))
    return Measure(width=float(cols[-1] - cols[0] + 1), center_x=(cols[0] + cols[-1]) / 2,
                   anchor_y=float(rows[0]))


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------
@dataclass
class Placed:
    slot: str
    image: Image.Image  # scaled RGBA
    x: int
    y: int
    z: int


# Realistic garment heights on the standard figure (min, max) in pixels: keeps a
# flat-laid cardigan or wide-leg jeans in proportion even when the width
# measurement is fooled by sleeves or a narrow waistband.
HEIGHT_RANGE = {
    "top": (340, 480), "longTop": (520, 780), "body": (430, 1200), "layer": (340, 600),
    "bottom": (640, 730), "hijab": (260, 440), "scarf": (120, 280), "shoes": (60, 160), "dupatta": (420, 700),
    "bag": (120, 220), "accessory": (40, 120),
}


def _scale(image: Image.Image, measure: Measure, target_width: float, slot: str | None = None):
    factor = target_width / measure.width
    if slot in HEIGHT_RANGE:
        low, high = HEIGHT_RANGE[slot]
        height = image.height * factor
        if height > high:
            factor = high / image.height
        elif height < low:
            factor = low / image.height
    size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
    return image.resize(size, Image.LANCZOS), factor


def _shadow(image: Image.Image, offset=(0, 10), blur=18, opacity=0.28) -> Image.Image:
    alpha = image.getchannel("A").point(lambda v: int(v * opacity))
    pad = blur * 3
    layer = Image.new("L", (image.width + 2 * pad, image.height + 2 * pad), 0)
    layer.paste(alpha, (pad + offset[0], pad + offset[1]))
    return layer.filter(ImageFilter.GaussianBlur(blur))


def compose_outfit(
    pieces: list[tuple[str, Image.Image] | tuple[str, str, Image.Image]],
) -> Image.Image:
    """pieces: (category name, RGBA cut-out). Returns an RGB portrait image."""
    by_slot: dict[str, Image.Image] = {}
    extras: list[tuple[str, Image.Image]] = []
    for piece in pieces:
        if len(piece) == 3:
            category, item_name, image = piece
        else:
            category, image = piece
            item_name = ""
        slot = slot_for(category, item_name)
        if slot == "dupatta" and has_face_opening(image):
            slot = "hijab"  # saved as dupatta, but it is a hijab worn on a head
        if slot in by_slot:
            extras.append((slot, image))
        else:
            by_slot[slot] = clean_cutout(image)

    placed: list[Placed] = []
    shoulder_y = 330
    if "hijab" in by_slot:
        hijab = by_slot["hijab"]
        m = measure_full(hijab)
        scaled, _ = _scale(hijab, m, SHOULDER_WIDTH * 0.78, "hijab")
        y = 40
        placed.append(Placed("hijab", scaled, int(CENTER_X - m.center_x * scaled.width / hijab.width), y, 7))
        shoulder_y = y + int(scaled.height * 0.55)
    else:
        shoulder_y = 120
    if "scarf" in by_slot:
        image = by_slot["scarf"]
        m = measure_full(image)
        scaled, _ = _scale(image, m, SHOULDER_WIDTH * 0.9, "scarf")
        placed.append(
            Placed(
                "scarf",
                scaled,
                CENTER_X - scaled.width // 2,
                shoulder_y + 25,
                8,
            )
        )

    def place_torso(slot: str, z: int) -> tuple[int, int]:
        image = by_slot[slot]
        m = measure_top(image)
        widen = 1.08 if slot == "layer" else (1.15 if worn_layer else 1.0)
        scaled, f = _scale(image, m, SHOULDER_WIDTH * widen, slot)
        x = int(CENTER_X - m.center_x * f)
        y = int(shoulder_y - (m.anchor_y * f) - (8 if slot == "layer" else 0))
        placed.append(Placed(slot, scaled, x, y, z))
        return y, y + scaled.height

    torso_slot = next((s for s in ("body", "longTop", "top") if s in by_slot), None)
    if torso_slot is None and "layer" in by_slot:
        by_slot["top"] = by_slot.pop("layer")
        torso_slot = "top"

    worn_layer = False
    if torso_slot and "layer" in by_slot:
        # Jacket / cardigan worn open over the top or dress: one combined piece,
        # so the shirt shows through the front instead of being hidden.
        from inference.outfit_board import _wear_layer

        by_slot[torso_slot] = _wear_layer(by_slot[torso_slot], by_slot.pop("layer"))
        worn_layer = True

    waist_y = shoulder_y + int(SHOULDER_WIDTH * 1.05)
    torso_bottom = waist_y
    if torso_slot:
        _, torso_bottom = place_torso(torso_slot, 5 if torso_slot != "body" else 4)
        if torso_slot == "top":
            # Short top: trousers start a little above its hem so it overlaps the waistband.
            waist_y = min(waist_y, torso_bottom - 25)

    hem_y = torso_bottom
    if "bottom" in by_slot:
        image = by_slot["bottom"]
        m = measure_bottom(image)
        scaled, f = _scale(image, m, WAIST_WIDTH, "bottom")
        x = int(CENTER_X - m.center_x * f)
        y = int(waist_y - m.anchor_y * f)
        placed.append(Placed("bottom", scaled, x, y, 2))
        hem_y = max(hem_y, y + scaled.height)

    if "layer" in by_slot:
        place_torso("layer", 6)

    if "shoes" in by_slot:
        image = by_slot["shoes"]
        m = measure_full(image)
        scaled, _ = _scale(image, m, SHOE_PAIR_WIDTH, "shoes")
        placed.append(Placed("shoes", scaled, int(CENTER_X - scaled.width / 2), hem_y - int(scaled.height * 0.35), 1))
        hem_y += int(scaled.height * 0.65)

    if "dupatta" in by_slot:
        image = by_slot["dupatta"]
        m = measure_full(image)
        scaled, _ = _scale(image, m, SHOULDER_WIDTH * 0.55, "dupatta")
        placed.append(Placed("dupatta", scaled, CENTER_X + int(SHOULDER_WIDTH * 0.22), shoulder_y - 10, 3))

    if "bag" in by_slot:
        image = by_slot["bag"]
        m = measure_full(image)
        scaled, _ = _scale(image, m, SHOULDER_WIDTH * 0.55, "bag")
        placed.append(Placed("bag", scaled, CENTER_X + int(SHOULDER_WIDTH * 0.55), waist_y - scaled.height // 2, 8))

    if "accessory" in by_slot:
        image = by_slot["accessory"]
        m = measure_full(image)
        scaled, _ = _scale(image, m, SHOULDER_WIDTH * 0.3)
        placed.append(Placed("accessory", scaled, CENTER_X - scaled.width // 2, shoulder_y + 10, 9))

    # Render on a tall working canvas, then crop/fit to a 3:4 portrait.
    work = Image.new("RGBA", (CANVAS_W, 3200), BACKGROUND + (255,))
    for piece in sorted(placed, key=lambda p: p.z):
        shadow = _shadow(piece.image)
        pad = 18 * 3
        dark = Image.new("RGBA", shadow.size, (60, 50, 45, 255))
        dark.putalpha(shadow)
        work.alpha_composite(dark, (max(piece.x - pad, 0), max(piece.y - pad, 0)))
        work.alpha_composite(piece.image, (max(piece.x, 0), max(piece.y, 0)))

    if not placed:
        return Image.new("RGB", (900, 1200), BACKGROUND)
    top = min(p.y for p in placed)
    bottom = max(p.y + p.image.height for p in placed)
    left = min(p.x for p in placed)
    right = max(p.x + p.image.width for p in placed)
    margin = 60
    box_h = bottom - top + 2 * margin
    box_w = max(right - left + 2 * margin, int(box_h * 0.75))
    cx = (left + right) // 2
    crop_box = (cx - box_w // 2, max(top - margin, 0), cx + box_w // 2, max(top - margin, 0) + box_h)
    framed = Image.new("RGBA", (box_w, box_h), BACKGROUND + (255,))
    region = work.crop((max(crop_box[0], 0), crop_box[1], min(crop_box[2], CANVAS_W), crop_box[3]))
    framed.alpha_composite(region, (max(0, -crop_box[0]), 0))
    final_h = 1600
    final = framed.resize((int(box_w * final_h / box_h), final_h), Image.LANCZOS).convert("RGB")
    return final
