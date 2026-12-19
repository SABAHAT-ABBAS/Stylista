"""Outfit board: a clean flat-lay collage of the user's own garments
(Pinterest / Polyvore style). Pieces never have to line up with a body, so
photos taken from different angles still look tidy together.

Layout: the main pieces (top + bottom, or a dress) fill a large left column,
smaller pieces (layer, hijab/dupatta, bag, shoes) stack in a right column.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from inference.outfit_composer import slot_for

BOARD_W, BOARD_H = 900, 1200
MARGIN = 44
BACKGROUND = (245, 243, 239)
SIDE_ORDER = ["dupatta", "layer", "scarf", "hijab", "accessory", "bag", "shoes"]
MAX_UPSCALE = 3.5


def _tight(image: Image.Image) -> Image.Image:
    image = image.convert("RGBA")
    box = image.getchannel("A").point(lambda v: 255 if v > 1 else 0).getbbox()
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
    canvas.alpha_composite(fitted, (x, y))
    return fitted, x, y


@dataclass(frozen=True)
class _GarmentLandmarks:
    y_shoulder: int
    shoulder_left: int
    shoulder_right: int
    shoulder_width: int
    torso_center: float
    hem_y: int


def _garment_landmarks(image: Image.Image) -> _GarmentLandmarks:
    """Measure shoulder and torso anchors from a tightly cropped alpha mask."""
    mask = np.asarray(_tight(image).getchannel("A")) > 16
    height, width = mask.shape
    row_widths = mask.sum(axis=1)
    visible_rows = np.flatnonzero(row_widths)
    if visible_rows.size == 0:
        return _GarmentLandmarks(0, 0, width, width, width / 2, height - 1)

    top_y = int(visible_rows[0])
    hem_y = int(visible_rows[-1])
    upper_end = min(hem_y + 1, top_y + max(2, int(height * 0.4)))
    shoulder_band = np.arange(top_y, upper_end)
    smoothed_widths = np.convolve(
        row_widths.astype(np.float32),
        np.ones(5, dtype=np.float32) / 5,
        mode="same",
    )
    peak_width = float(smoothed_widths[shoulder_band].max())
    shoulder_candidates = shoulder_band[
        smoothed_widths[shoulder_band] >= peak_width * 0.78
    ]
    y_shoulder = int(shoulder_candidates[0]) if shoulder_candidates.size else top_y
    shoulder_columns = np.flatnonzero(mask[y_shoulder])
    if shoulder_columns.size == 0:
        visible_shoulder_rows = shoulder_band[
            np.any(mask[shoulder_band], axis=1)
        ]
        y_shoulder = (
            int(
                visible_shoulder_rows[
                    np.argmin(np.abs(visible_shoulder_rows - y_shoulder))
                ]
            )
            if visible_shoulder_rows.size
            else top_y
        )
        shoulder_columns = np.flatnonzero(mask[y_shoulder])
    shoulder_left = int(shoulder_columns[0])
    shoulder_right = int(shoulder_columns[-1]) + 1

    torso_start = min(hem_y, max(y_shoulder, top_y + int(height * 0.32)))
    torso_end = min(hem_y + 1, max(torso_start + 1, top_y + int(height * 0.68)))
    torso_centers = []
    for row in range(torso_start, torso_end):
        columns = np.flatnonzero(mask[row])
        if columns.size:
            torso_centers.append((int(columns[0]) + int(columns[-1]) + 1) / 2)
    torso_center = float(np.median(torso_centers)) if torso_centers else width / 2

    return _GarmentLandmarks(
        y_shoulder=y_shoulder,
        shoulder_left=shoulder_left,
        shoulder_right=shoulder_right,
        shoulder_width=max(1, shoulder_right - shoulder_left),
        torso_center=torso_center,
        hem_y=hem_y,
    )


def _wear_layer(
    top: Image.Image,
    layer: Image.Image,
    mode: str = "editorial",
    bottom_layout: tuple[Image.Image, float, float, float] | None = None,
) -> Image.Image:
    """Align an outer layer to the inner shoulders and preserve its front opening."""
    top = _tight(top).convert("RGBA")
    layer = _tight(layer).convert("RGBA")
    if mode == "sweater":
        top_width = round(top.width * 1.08)
        top = top.resize(
            (top_width, max(1, round(top.height * top_width / top.width))),
            Image.LANCZOS,
        )
        layer_width = round(top_width * 0.78)
        layer = layer.resize(
            (layer_width, max(1, round(layer.height * layer_width / layer.width))),
            Image.LANCZOS,
        )
        width = max(top.width, layer.width)
        top_x = (width - top.width) // 2
        layer_x = (width - layer.width) // 2
        layer_y = round(layer.height * 0.08)
        worn = Image.new(
            "RGBA",
            (width, max(top.height, layer_y + layer.height)),
            (0, 0, 0, 0),
        )
        worn.alpha_composite(top, (top_x, 0))
        worn.alpha_composite(layer, (layer_x, layer_y))
        return worn

    inner_marks = _garment_landmarks(top)
    layer_marks = _garment_landmarks(layer)

    scale = min(
        inner_marks.shoulder_width * 1.15 / layer_marks.shoulder_width,
        MAX_UPSCALE,
    )
    layer = layer.resize(
        (
            max(1, round(layer.width * scale)),
            max(1, round(layer.height * scale)),
        ),
        Image.LANCZOS,
    )
    layer_marks = _garment_landmarks(layer)

    layer_x = round(inner_marks.torso_center - layer_marks.torso_center)
    layer_y = inner_marks.y_shoulder - layer_marks.y_shoulder - 3
    min_x = min(0, layer_x)
    min_y = min(0, layer_y)
    max_x = max(top.width, layer_x + layer.width)
    max_y = max(top.height, layer_y + layer.height)
    top_offset = (-min_x, -min_y)
    layer_offset = (layer_x - min_x, layer_y - min_y)

    top_alpha = np.array(top.getchannel("A"), copy=True)
    layer_alpha = np.array(layer.getchannel("A"), copy=True)
    outerwear_silhouette = layer_alpha > 16
    front_opening = np.zeros_like(outerwear_silhouette)

    if mode not in ("sweater", "closed"):
        opening_widths = {
            "layered": (0.1, 0.2),
            "open": (0.12, 0.23),
            "editorial": (0.14, 0.2),
        }
        top_open, hem_open = opening_widths.get(mode, opening_widths["editorial"])
        rows = np.arange(layer.height, dtype=np.float32)[:, None]
        columns = (
            np.abs(
                np.arange(layer.width, dtype=np.float32)[None, :]
                - layer_marks.torso_center
            )
            / layer.width
        )
        progress = np.clip(
            rows / max(1, layer_marks.hem_y),
            0,
            1,
        )
        half_open = top_open + (hem_open - top_open) * progress
        opening = np.clip((half_open - columns) / 0.025, 0, 1)

        source_rows = (
            np.arange(layer.height) + layer_offset[1] - top_offset[1]
        )
        source_columns = (
            np.arange(layer.width) + layer_offset[0] - top_offset[0]
        )
        valid_rows = np.flatnonzero(
            (source_rows >= 0) & (source_rows < top.height)
        )
        valid_columns = np.flatnonzero(
            (source_columns >= 0) & (source_columns < top.width)
        )
        underlay = np.zeros_like(opening)
        if valid_rows.size and valid_columns.size:
            underlay[np.ix_(valid_rows, valid_columns)] = (
                top_alpha[
                    np.ix_(source_rows[valid_rows], source_columns[valid_columns])
                ]
                / 255.0
            )
        base_hem_on_layer = (
            top_offset[1] + inner_marks.hem_y - layer_offset[1]
        )
        underlay[np.arange(layer.height) >= base_hem_on_layer, :] = 0
        if bottom_layout is not None:
            bottom, scale_ratio, bottom_left, bottom_top = bottom_layout
            bottom_alpha = np.asarray(_tight(bottom).getchannel("A"))
            bottom_rows_count = max(1, round(bottom.height * scale_ratio))
            bottom_columns_count = max(1, round(bottom.width * scale_ratio))
            bottom_alpha = np.asarray(
                Image.fromarray(bottom_alpha).resize(
                    (bottom_columns_count, bottom_rows_count),
                    Image.Resampling.LANCZOS,
                )
            )
            bottom_rows = (
                np.arange(layer.height) + layer_offset[1] - round(bottom_top)
            )
            bottom_columns = (
                np.arange(layer.width) + layer_offset[0] - round(bottom_left)
            )
            valid_rows = np.flatnonzero(
                (bottom_rows >= 0) & (bottom_rows < bottom_rows_count)
            )
            valid_columns = np.flatnonzero(
                (bottom_columns >= 0) & (bottom_columns < bottom_columns_count)
            )
            if valid_rows.size and valid_columns.size:
                underlay[np.ix_(valid_rows, valid_columns)] = (
                    bottom_alpha[
                        np.ix_(bottom_rows[valid_rows], bottom_columns[valid_columns])
                    ]
                    / 255.0
                )

        opening *= underlay
        front_opening = opening > 0.05
        layer_alpha = np.rint(layer_alpha * (1 - opening)).astype(np.uint8)

        top_rows = np.arange(top.height) + top_offset[1] - layer_offset[1]
        top_columns = np.arange(top.width) + top_offset[0] - layer_offset[0]
        for row, layer_row in enumerate(top_rows):
            if layer_row < 0:
                top_alpha[row] = 0
                continue
            if layer_row > layer_marks.hem_y:
                continue
            valid = (top_columns >= 0) & (top_columns < layer.width)
            allowed = np.zeros(top.width, dtype=bool)
            allowed[valid] = (
                outerwear_silhouette[layer_row, top_columns[valid]]
                | front_opening[layer_row, top_columns[valid]]
            )
            top_alpha[row, ~allowed] = 0

        top.putalpha(Image.fromarray(top_alpha))

    layer.putalpha(Image.fromarray(layer_alpha))
    worn = Image.new("RGBA", (max_x - min_x, max_y - min_y), (0, 0, 0, 0))
    worn.alpha_composite(top, top_offset)
    worn.alpha_composite(layer, layer_offset)
    return worn


def compose_board(
    pieces: list[tuple[str, Image.Image] | tuple[str, str, Image.Image]],
    variation: str = "editorial",
) -> Image.Image:
    """Lay the main garments together and arrange accessories alongside them."""
    canvas = Image.new("RGBA", (BOARD_W, BOARD_H), BACKGROUND + (255,))
    tops, bottoms, bodies, layers, side = [], [], [], [], []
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
        elif slot in ("hijab", "scarf"):
            side.append((slot, image))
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
        base_without_layers = main_body if main_body is not None else main_top[1]
        has_side_column = bool(side or len(bodies) > 1 or len(bottoms) > 1)

        def compose_layers(
            bottom_layout: tuple[Image.Image, float, float, float] | None = None,
        ) -> Image.Image:
            result = base_without_layers
            for layer, item_name, _ in layers:
                name = item_name.lower()
                if any(
                    word in name
                    for word in ("sweater", "pullover", "knit vest", "sweater vest")
                ):
                    mode = "sweater"
                else:
                    mode = layer_mode
                result = _wear_layer(
                    result,
                    layer,
                    mode,
                    bottom_layout=bottom_layout,
                )
            return result

        base = compose_layers()
        if main_bottom is not None and main_body is None:
            height = BOARD_H - MARGIN * 2
            right = int(BOARD_W * 0.62) if has_side_column else BOARD_W - MARGIN
            split = 0.50 if main_top[0] == "longTop" else 0.43
            top_box = (MARGIN, MARGIN, right, MARGIN + int(height * split))
            if variation == "front-tuck":
                top_box = (MARGIN, MARGIN, right, MARGIN + int(height * 0.48))
                bottom_box = (
                    MARGIN + 30,
                    MARGIN + int(height * 0.41),
                    right - 30,
                    BOARD_H - MARGIN,
                )
            else:
                waistband_y = MARGIN + int(height * (split - 0.025))
                bottom_box = (
                    MARGIN + 30,
                    waistband_y,
                    right - 30,
                    BOARD_H - MARGIN,
                )
            fitted_top = _fit(base, top_box[2] - top_box[0], top_box[3] - top_box[1])
            fitted_bottom = _fit(
                main_bottom,
                bottom_box[2] - bottom_box[0],
                bottom_box[3] - bottom_box[1],
            )
            top_x = top_box[0] + (top_box[2] - top_box[0] - fitted_top.width) // 2
            top_y = top_box[3] - fitted_top.height
            bottom_x = bottom_box[0] + (
                bottom_box[2] - bottom_box[0] - fitted_bottom.width
            ) // 2
            bottom_y = bottom_box[1]
            top_scale = fitted_top.width / base.width
            bottom_scale = fitted_bottom.width / main_bottom.width
            bottom_layout = (
                main_bottom,
                bottom_scale / top_scale,
                (bottom_x - top_x) / top_scale,
                (bottom_y - top_y) / top_scale,
            )
            base = compose_layers(bottom_layout)
        if main_body is not None:
            main_body = base
        else:
            main_top = (main_top[0], base)
        layers = []
    side += [("layer", image) for image, _, _ in layers]
    side += [("accessory", image) for image in bodies[1:]]
    side += [("accessory", image) for image in bottoms[1:]]
    if main_body is None and main_top is None and main_bottom is None and side:
        main_index = next(
            (
                index for index, (slot, _) in enumerate(side)
                if slot not in ("dupatta", "scarf", "hijab")
            ),
            None,
        )
        if main_index is not None:
            slot, image = side.pop(main_index)
            main_top = ("top", image)

    left, right = MARGIN, BOARD_W - MARGIN
    if side:
        right = int(BOARD_W * 0.62)
    top_y, bottom_y = MARGIN, BOARD_H - MARGIN

    if side:
        side.sort(key=lambda entry: SIDE_ORDER.index(entry[0]) if entry[0] in SIDE_ORDER else 3)
        x0, x1 = right + 24, BOARD_W - MARGIN
        usable = bottom_y - top_y
        if len(side) == 1:
            item_height = int(usable * 0.42)
            y = top_y + int(usable * 0.18)
            _paste(canvas, side[0][1], (x0, y, x1, y + item_height))
        else:
            gap = min(28, max(16, int(usable * 0.025)))
            item_height = (usable - gap * (len(side) - 1)) // len(side)
            for index, (_, image) in enumerate(side):
                y = top_y + index * (item_height + gap)
                _paste(canvas, image, (x0, y, x1, y + item_height))

    if main_body is not None:
        _paste(canvas, main_body, (left, top_y, right, bottom_y))
    else:
        height = bottom_y - top_y
        if main_top is not None and main_bottom is not None:
            split = 0.50 if main_top[0] == "longTop" else 0.43
            top_box = (left, top_y, right, top_y + int(height * split))
            if variation == "front-tuck":
                top_box = (left, top_y, right, top_y + int(height * 0.48))
                bottom_box = (left + 30, top_y + int(height * 0.41), right - 30, bottom_y)
                _paste(canvas, main_top[1], top_box, valign="bottom")
                _paste(canvas, main_bottom, bottom_box, valign="top")
            else:
                waistband_y = top_y + int(height * (split - 0.025))
                bottom_box = (left + 30, waistband_y, right - 30, bottom_y)
                _paste(canvas, main_bottom, bottom_box, valign="top")
                _paste(canvas, main_top[1], top_box, valign="bottom")
        elif main_top is not None:
            _paste(
                canvas,
                main_top[1],
                (left, top_y, right, bottom_y),
            )
        elif main_bottom is not None:
            _paste(canvas, main_bottom, (left, top_y, right, bottom_y))

    return canvas.convert("RGB")
