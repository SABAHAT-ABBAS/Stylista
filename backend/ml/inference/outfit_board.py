"""Outfit board: a clean flat-lay collage of the user's own garments
(Pinterest / Polyvore style). Pieces never have to line up with a body, so
photos taken from different angles still look tidy together.

Layout: the main pieces (top + bottom, or a dress) fill a large left column,
smaller pieces (layer, hijab/dupatta, bag, shoes) stack in a right column.
"""
from __future__ import annotations

from PIL import Image, ImageFilter

from inference.outfit_composer import slot_for

BOARD_W, BOARD_H = 900, 1200
MARGIN = 44
BACKGROUND = (246, 242, 236)
SIDE_ORDER = ["dupatta", "layer", "scarf", "hijab", "accessory", "bag", "shoes"]
SIDE_WEIGHT = {"layer": 3.0, "dupatta": 2.4, "scarf": 2.0, "hijab": 2.0, "accessory": 1.0, "bag": 1.5, "shoes": 1.2}
MAX_UPSCALE = 2.5


def _tight(image: Image.Image) -> Image.Image:
    image = image.convert("RGBA")
    box = image.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
    return image.crop(box) if box else image


def _fit(image: Image.Image, width: int, height: int) -> Image.Image:
    scale = min(width / image.width, height / image.height, MAX_UPSCALE)
    size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(size, Image.LANCZOS)


def _paste(
    canvas: Image.Image,
    piece: Image.Image,
    box,
    valign: str = "center",
) -> tuple[Image.Image, int, int]:
    x0, y0, x1, y1 = box
    fitted = _fit(piece, x1 - x0, y1 - y0)
    x = x0 + (x1 - x0 - fitted.width) // 2
    if valign == "bottom":
        y = y1 - fitted.height
    elif valign == "top":
        y = y0
    else:
        y = y0 + (y1 - y0 - fitted.height) // 2
    alpha = fitted.getchannel("A")
    shadow = Image.new("RGBA", fitted.size, (60, 45, 35, 0))
    shadow.putalpha(alpha.point(lambda v: int(v * 0.22)))
    shadow = shadow.filter(ImageFilter.GaussianBlur(10))
    canvas.alpha_composite(shadow, (x + 6, y + 10))
    canvas.alpha_composite(fitted, (x, y))
    return fitted, x, y


def _open_front(
    layer: Image.Image,
    variation: str,
) -> Image.Image:
    """Create an open center while retaining the garment's two front panels."""
    import numpy as np

    top_open, hem_open = {
        "layered": (0.12, 0.15),
        "open": (0.18, 0.13),
    }.get(variation, (0.10, 0.16))
    rows = np.arange(layer.height, dtype=np.float32)[:, None] / max(1, layer.height)
    cols = (
        np.abs(np.arange(layer.width, dtype=np.float32)[None, :] - layer.width / 2)
        / layer.width
    )
    half_open = np.where(
        rows < 0.3,
        top_open - (top_open - hem_open) * rows / 0.3,
        hem_open,
    )
    opening = np.clip((half_open - cols) / 0.025, 0, 1)
    opened = layer.convert("RGBA").copy()
    alpha = np.asarray(opened.getchannel("A"), dtype=np.float32) * (1 - opening)
    opened.putalpha(Image.fromarray(alpha.astype(np.uint8)))
    return opened


def _wear_layer(top: Image.Image, layer: Image.Image, mode: str = "editorial") -> Image.Image:
    """Approximate an upper layer while keeping the base garment visible."""
    import numpy as np

    top_width = int(top.width * 1.08)
    top = top.resize(
        (top_width, max(1, int(top.height * top_width / top.width))),
        Image.LANCZOS,
    )
    layer_width_factor = {
        "sweater": 0.78,
        "closed": 1.08,
        "layered": 1.12,
        "editorial": 1.20,
        "open": 1.30,
    }.get(mode, 1.20)
    layer_width = int(top_width * layer_width_factor)
    layer = layer.resize(
        (layer_width, max(1, int(layer.height * layer_width / layer.width))),
        Image.LANCZOS,
    )
    width = max(top_width, layer_width)
    top_x = (width - top_width) // 2
    layer_x = (width - layer_width) // 2
    top_offset_y = 0 if mode == "sweater" else int(layer.height * 0.02)
    layer_offset_y = int(layer.height * 0.08) if mode == "sweater" else 0
    height = max(top_offset_y + top.height, layer_offset_y + layer.height)
    worn = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    worn.alpha_composite(top, (top_x, top_offset_y))

    rows = np.arange(layer.height, dtype=np.float32)[:, None] / max(1, layer.height)
    cols = (
        np.abs(np.arange(layer.width, dtype=np.float32)[None, :] - layer.width / 2)
        / layer.width
    )
    top_open, body_open = {
        "sweater": (0.0, 0.0),
        "closed": (0.07, 0.0),
        "layered": (0.10, 0.07),
        "editorial": (0.14, 0.09),
        "open": (0.18, 0.12),
    }.get(mode, (0.14, 0.09))
    half_open = np.where(
        rows < 0.3,
        top_open - (top_open - body_open) * rows / 0.3,
        body_open,
    )
    opening = np.clip((half_open - cols) / 0.025, 0, 1)
    if mode not in ("open",):
        underlay = np.zeros((layer.height, layer.width), dtype=np.float32)
        underlay_height = min(layer.height, worn.height)
        underlay[:underlay_height] = (
            np.asarray(worn.getchannel("A"), dtype=np.float32)[
                :underlay_height, layer_x:layer_x + layer.width
            ] / 255.0
        )
        opening *= underlay
    alpha = np.asarray(layer.getchannel("A"), dtype=np.float32) * (1 - opening)
    opened = layer.copy()
    opened.putalpha(Image.fromarray(alpha.astype(np.uint8)))

    shade = Image.new("RGBA", opened.size, (40, 30, 25, 0))
    shade.putalpha(opened.getchannel("A").point(lambda v: int(v * 0.28)))
    worn.alpha_composite(
        shade.filter(ImageFilter.GaussianBlur(7)),
        (layer_x, layer_offset_y + 4),
    )
    worn.alpha_composite(opened, (layer_x, layer_offset_y))
    return worn


def compose_board(
    pieces: list[tuple[str, Image.Image] | tuple[str, str, Image.Image]],
    variation: str = "editorial",
) -> Image.Image:
    """Lay the main garments together and arrange accessories alongside them."""
    canvas = Image.new("RGBA", (BOARD_W, BOARD_H), BACKGROUND + (255,))
    tops, bottoms, bodies, layers, hijabs, scarves, side = [], [], [], [], [], [], []
    coat_layers: list[tuple[Image.Image, str]] = []
    normalized_pieces = []
    for piece in pieces:
        if len(piece) == 3:
            category, item_name, image = piece
        else:
            category, image = piece
            item_name = ""
        normalized_pieces.append((category, item_name, image))

    top_indexes = [
        index
        for index, (category, item_name, _) in enumerate(normalized_pieces)
        if slot_for(category, item_name) in ("top", "longTop")
    ]
    open_shirt_index = None
    has_layer = any(
        slot_for(category, item_name) == "layer"
        for category, item_name, _ in normalized_pieces
    )
    if variation == "open" and not has_layer and len(top_indexes) > 1:
        open_shirt_index = next(
            (
                index
                for index in top_indexes
                if "button-down" in normalized_pieces[index][1].lower()
                or "button down" in normalized_pieces[index][1].lower()
                or "buttondown" in normalized_pieces[index][1].lower()
            ),
            None,
        )

    for index, (category, item_name, image) in enumerate(normalized_pieces):
        slot = slot_for(category, item_name)
        if index == open_shirt_index:
            slot = "layer"
        image = _tight(image)
        if slot == "body":
            bodies.append(image)
        elif slot in ("top", "longTop"):
            tops.append((slot, image, item_name))
        elif slot == "bottom":
            bottoms.append(image)
        elif slot == "layer":
            layers.append((image, item_name, category))
        elif slot == "hijab":
            hijabs.append(image)
        elif slot == "scarf":
            scarves.append(image)
        else:
            side.append((slot, image))

    main_body = bodies[0] if bodies else None
    main_top = (tops[0][0], tops[0][1]) if tops else None
    main_bottom = bottoms[0] if bottoms else None
    if main_body is not None:
        layers += [(image, item_name, "Tops") for _, image, item_name in tops]
        side += [("accessory", image) for image in bottoms]
        main_top = main_bottom = None
    else:
        layers += [(image, item_name, "Tops") for _, image, item_name in tops[1:]]

    def is_coat_layer(item_name: str) -> bool:
        return "coat" in item_name.lower() or "trench" in item_name.lower()

    coat_layers = [
        (image, item_name)
        for image, item_name, _ in layers
        if is_coat_layer(item_name)
    ]
    layers = [entry for entry in layers if not is_coat_layer(entry[1])]

    def layer_rank(entry: tuple[Image.Image, str, str]) -> int:
        name = entry[1].lower()
        if any(
            word in name
            for word in ("sweater", "pullover", "knit vest", "sweater vest")
        ):
            return 0
        if any(word in name for word in ("cardigan", "overshirt")):
            return 1
        if any(word in name for word in ("blazer", "jacket", "coat")):
            return 2
        return 1

    layers.sort(key=layer_rank)
    if main_body is None and main_top is None and layers:
        base_layer, _, _ = layers.pop(0)
        main_top = ("top", base_layer)

    if layers and (main_top is not None or main_body is not None):
        layer_mode = variation if variation in ("layered", "open") else "editorial"
        base = main_body if main_body is not None else main_top[1]
        for layer, item_name, _ in layers:
            name = item_name.lower()
            if any(
                word in name
                for word in ("sweater", "pullover", "knit vest", "sweater vest")
            ):
                mode = "sweater"
            else:
                mode = layer_mode
            base = _wear_layer(base, layer, mode)
        if main_body is not None:
            main_body = base
        else:
            main_top = (main_top[0], base)
        layers = []
    side += [("layer", image) for image, _, _ in layers]
    side += [("accessory", image) for image in bodies[1:]]
    side += [("accessory", image) for image in bottoms[1:]]
    if main_body is None and main_top is None and main_bottom is None and coat_layers:
        image, _ = coat_layers.pop(0)
        main_top = ("top", image)
    if main_body is None and main_top is None and main_bottom is None and side:
        slot, image = side.pop(0)
        main_top = (slot, image)

    if main_body is None and main_top is None:
        side += [("hijab", image) for image in hijabs]
        side += [("scarf", image) for image in scarves]
        hijabs.clear()
        scarves.clear()

    left, right = MARGIN, BOARD_W - MARGIN
    if side:
        right = int(BOARD_W * 0.62)
    top_y, bottom_y = MARGIN, BOARD_H - MARGIN

    base_placement: tuple[Image.Image, int, int] | None = None
    if side:
        side.sort(key=lambda entry: SIDE_ORDER.index(entry[0]) if entry[0] in SIDE_ORDER else 3)
        gap = 22
        x0, x1 = right + 24, BOARD_W - MARGIN
        weights = [SIDE_WEIGHT.get(slot, 1.2) for slot, _ in side]
        usable = (bottom_y - top_y) - gap * (len(side) - 1)
        y = top_y
        for (slot, image), weight in zip(side, weights):
            height = int(usable * weight / sum(weights))
            _paste(canvas, image, (x0, y, x1, y + height))
            y += height + gap

    if main_body is not None:
        base_placement = _paste(canvas, main_body, (left, top_y, right, bottom_y))
    else:
        height = bottom_y - top_y
        if main_top is not None and main_bottom is not None:
            split = 0.50 if main_top[0] == "longTop" else 0.43
            top_box = (left, top_y, right, top_y + int(height * split))
            if variation == "front-tuck":
                top_box = (left, top_y, right, top_y + int(height * 0.48))
                bottom_box = (left + 30, top_y + int(height * 0.41), right - 30, bottom_y)
                base_placement = _paste(canvas, main_top[1], top_box, valign="bottom")
                _paste(canvas, main_bottom, bottom_box, valign="top")
            else:
                waistband_y = top_y + int(height * (split - 0.025))
                bottom_box = (left + 30, waistband_y, right - 30, bottom_y)
                _paste(canvas, main_bottom, bottom_box, valign="top")
                base_placement = _paste(canvas, main_top[1], top_box, valign="bottom")
        elif main_top is not None:
            base_placement = _paste(
                canvas,
                main_top[1],
                (left, top_y, right, bottom_y),
            )
        elif main_bottom is not None:
            _paste(canvas, main_bottom, (left, top_y, right, bottom_y))

    main_width = right - left
    outfit_height = bottom_y - top_y
    if coat_layers:
        long_underlayer = (
            main_body is not None
            or (main_top is not None and main_top[0] == "longTop")
        )
        if base_placement is not None:
            base_image, base_x, base_y = base_placement
            center_x = base_x + base_image.width // 2
            target_width = int(base_image.width * (1.08 if long_underlayer else 1.02))
            anchor_y = base_y
        else:
            center_x = (left + right) // 2
            target_width = int(main_width * 0.58)
            anchor_y = top_y
        max_height = int(outfit_height * (0.90 if long_underlayer else 0.78))
        for coat, _ in coat_layers:
            scale = min(
                target_width / coat.width,
                max_height / coat.height,
                MAX_UPSCALE,
            )
            size = (
                max(1, int(coat.width * scale)),
                max(1, int(coat.height * scale)),
            )
            fitted = coat.convert("RGBA").resize(size, Image.LANCZOS)
            opened = _open_front(fitted, variation)
            x = center_x - opened.width // 2
            _paste(
                canvas,
                opened,
                (x, anchor_y, x + opened.width, anchor_y + opened.height),
                valign="top",
            )

    head_box = (
        left + int(main_width * 0.27),
        top_y + int(outfit_height * 0.015),
        right - int(main_width * 0.27),
        top_y + int(outfit_height * 0.19),
    )
    scarf_box = (
        left + int(main_width * 0.20),
        top_y + int(outfit_height * 0.15),
        right - int(main_width * 0.20),
        top_y + int(outfit_height * 0.255),
    )
    for hijab in hijabs:
        _paste(canvas, hijab, head_box, valign="top")
    for scarf in scarves:
        _paste(canvas, scarf, scarf_box, valign="top")

    return canvas.convert("RGB")
