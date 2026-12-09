from functools import lru_cache
import io
import logging
from pathlib import Path
from typing import Sequence

from PIL import Image, UnidentifiedImageError

from preprocessing.extract_colors import (
    extract_dominant_colors,
    extract_dominant_colors_from_rgba,
)

logger = logging.getLogger(__name__)


class ColorInferenceError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _background_removal_session():
    from rembg import new_session

    return new_session("u2net")


def _extract_foreground_colors(
    image_path: Path,
    cutout_path: Path | None = None,
) -> list[dict]:
    if cutout_path is not None and cutout_path.is_file():
        with Image.open(cutout_path) as cached_cutout:
            return extract_dominant_colors_from_rgba(
                cached_cutout,
                number_of_colors=5,
            )

    from rembg import remove

    source_bytes = image_path.read_bytes()
    isolated_bytes = remove(
        source_bytes,
        session=_background_removal_session(),
        post_process_mask=True,
    )
    if not isolated_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("The background remover did not return a PNG.")

    with Image.open(io.BytesIO(isolated_bytes)) as isolated_image:
        return extract_dominant_colors_from_rgba(
            isolated_image,
            number_of_colors=5,
        )


def extract_dominant_color_records(
    image_paths: Sequence[Path],
    cutout_paths: Sequence[Path | None] | None = None,
) -> list[dict]:
    if cutout_paths is not None and len(cutout_paths) != len(image_paths):
        raise ColorInferenceError(
            "cutout_paths must have the same length as image_paths."
        )

    records: list[dict] = []
    for index, image_path in enumerate(image_paths):
        cutout_path = cutout_paths[index] if cutout_paths is not None else None
        color_source = "foreground_mask"
        color_warning: str | None = None
        colors: list[dict] | None = None

        try:
            colors = _extract_foreground_colors(image_path, cutout_path=cutout_path)
        except ModuleNotFoundError:
            color_source = "raw_image_fallback"
            color_warning = (
                "Foreground segmentation (rembg) is not installed; raw image "
                "colours were used and may include background pixels."
            )
            logger.info(
                "rembg unavailable during colour extraction for %s", image_path.name
            )
        except (OSError, UnidentifiedImageError, ValueError, RuntimeError) as exc:
            color_source = "raw_image_fallback"
            color_warning = (
                f"Foreground segmentation could not isolate this garment ({exc}); "
                "raw image colours were used and may include background pixels."
            )
            logger.info(
                "Foreground colour extraction fell back to raw image for %s: %s",
                image_path.name,
                exc,
            )

        if colors is None:
            try:
                colors = extract_dominant_colors(str(image_path), number_of_colors=5)
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                raise ColorInferenceError(
                    f"Could not extract colours from {image_path}"
                ) from exc

        if len(colors) != 5:
            raise ColorInferenceError(
                f"Expected 5 dominant colours for {image_path}, got {len(colors)}."
            )
        records.append({
            "color_1_hex": colors[0]["hex"],
            "color_1_name": colors[0]["name"],
            "color_palette_hexes": [color["hex"] for color in colors],
            "color_palette_names": [color["name"] for color in colors],
            "color_palette_rgb": [color["rgb"] for color in colors],
            "color_palette_weights": [
                max(0.0, float(color.get("percentage", 0.0))) / 100.0
                for color in colors
            ],
            "color_source": color_source,
            "color_warning": color_warning,
        })
    return records
