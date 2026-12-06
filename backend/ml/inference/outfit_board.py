"""Render the user's garment cut-outs as a clean, non-overlapping flat-lay grid."""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from inference.outfit_composer import slot_for

BOARD_W, BOARD_H = 900, 1200
MARGIN = 44
BACKGROUND = (246, 242, 236)
CARD_BACKGROUND = (253, 251, 248)
CARD_BORDER = (229, 220, 210)
GRID_COLUMNS = 3
GRID_GAP = 20
MIN_CARD_HEIGHT = 280
MAX_UPSCALE = 2.5


def _tight(image: Image.Image) -> Image.Image:
    image = image.convert("RGBA")
    box = image.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
    return image.crop(box) if box else image


def _fit(image: Image.Image, width: int, height: int) -> Image.Image:
    scale = min(width / image.width, height / image.height, MAX_UPSCALE)
    size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(size, Image.LANCZOS)


def _wear_layer(top: Image.Image, layer: Image.Image) -> Image.Image:
    """Shirt worn under an open jacket / cardigan / shrug: the layer is drawn
    over the shirt with its front opened (a soft V down the middle), so the
    layer's shoulders, sleeves and sides cover the shirt and the shirt shows
    through the front, with its hem peeking out below if it is longer."""
    import numpy as np

    width = int(top.width * 1.3)
    layer = layer.resize((width, max(1, int(layer.height * width / layer.width))), Image.LANCZOS)
    offset_y = int(layer.height * 0.02)  # shirt collar just inside the neckline
    height = max(layer.height, offset_y + top.height)
    worn = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    worn.alpha_composite(top, ((width - top.width) // 2, offset_y))

    # Open front: V-neck that narrows into a straight opening down the body.
    rows = np.arange(layer.height, dtype=np.float32)[:, None] / max(1, layer.height)
    cols = np.abs(np.arange(width, dtype=np.float32)[None, :] - width / 2) / width
    half_open = np.where(rows < 0.3, 0.17 - 0.06 * rows / 0.3, 0.11)
    opening = np.clip((half_open - cols) / 0.025, 0, 1)  # 1 inside the opening, soft edge
    # Only open the front where the shirt is behind it (no see-through gaps).
    shirt = np.asarray(worn.getchannel("A"), dtype=np.float32)[: layer.height] / 255.0
    if shirt.shape[0] < layer.height:
        shirt = np.vstack([shirt, np.zeros((layer.height - shirt.shape[0], width), np.float32)])
    opening = opening * shirt
    alpha = np.asarray(layer.getchannel("A"), dtype=np.float32) * (1 - opening)
    opened = layer.copy()
    opened.putalpha(Image.fromarray(alpha.astype(np.uint8)))

    # Shadow of the layer's edges on the shirt reads as depth.
    shade = Image.new("RGBA", opened.size, (40, 30, 25, 0))
    shade.putalpha(opened.getchannel("A").point(lambda v: int(v * 0.28)))
    worn.alpha_composite(shade.filter(ImageFilter.GaussianBlur(7)), (0, 4))
    worn.alpha_composite(opened, (0, 0))
    return worn


def _grid_layout(count: int) -> tuple[int, list[tuple[int, int, int, int]]]:
    if count <= 0:
        return BOARD_H, []
    columns = min(GRID_COLUMNS, count)
    rows = (count + columns - 1) // columns
    header_height = 72
    grid_top = MARGIN + header_height
    base_grid_height = BOARD_H - grid_top - MARGIN
    card_height = max(
        MIN_CARD_HEIGHT,
        (base_grid_height - GRID_GAP * (rows - 1)) // rows,
    )
    canvas_height = grid_top + rows * card_height + (rows - 1) * GRID_GAP + MARGIN
    usable_width = BOARD_W - 2 * MARGIN - GRID_GAP * (columns - 1)
    card_width = usable_width // columns
    boxes = []
    for index in range(count):
        column = index % columns
        row = index // columns
        row_count = min(columns, count - row * columns)
        row_width = row_count * card_width + (row_count - 1) * GRID_GAP
        row_left = (BOARD_W - row_width) // 2
        x0 = row_left + column * (card_width + GRID_GAP)
        y0 = grid_top + row * (card_height + GRID_GAP)
        boxes.append((x0, y0, x0 + card_width, y0 + card_height))
    return canvas_height, boxes


def compose_board(pieces: list[tuple[str, Image.Image]]) -> Image.Image:
    """Render every cut-out in its own non-overlapping flat-lay card."""
    count = len(pieces)
    if not count:
        return Image.new("RGB", (BOARD_W, BOARD_H), BACKGROUND)

    canvas_height, boxes = _grid_layout(count)
    canvas = Image.new("RGBA", (BOARD_W, canvas_height), BACKGROUND + (255,))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((MARGIN, 22), "STYLISTA  /  OUTFIT BOARD", fill=(67, 57, 48), font=font)
    draw.text(
        (BOARD_W - MARGIN, 22),
        f"{count} PIECES",
        fill=(130, 116, 102),
        font=font,
        anchor="ra",
    )

    for (category, source), (x0, y0, x1, y1) in zip(pieces, boxes):
        card_width = x1 - x0
        draw.rounded_rectangle(
            (x0, y0, x1, y1),
            radius=18,
            fill=CARD_BACKGROUND,
            outline=CARD_BORDER,
            width=2,
        )
        image = _tight(source)
        image_box = (x0 + 14, y0 + 14, x1 - 14, y1 - 48)
        fitted = _fit(image, image_box[2] - image_box[0], image_box[3] - image_box[1])
        image_x = image_box[0] + (image_box[2] - image_box[0] - fitted.width) // 2
        image_y = image_box[1] + (image_box[3] - image_box[1] - fitted.height) // 2
        canvas.alpha_composite(fitted, (image_x, image_y))

        label = " ".join(category.strip().split()).upper()
        max_label_width = card_width - 28
        while label and draw.textlength(label, font=font) > max_label_width:
            label = label[:-2].rstrip() + "..."
        draw.text(
            ((x0 + x1) // 2, y1 - 31),
            label or slot_for(category).upper(),
            fill=(92, 78, 64),
            font=font,
            anchor="mm",
        )

    return canvas.convert("RGB")
