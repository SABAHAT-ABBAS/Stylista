from pathlib import Path
from typing import Sequence

from preprocessing.extract_colors import extract_dominant_colors


class ColorInferenceError(RuntimeError):
    pass


def extract_dominant_color_records(image_paths: Sequence[Path]) -> list[dict]:
    records: list[dict] = []
    for image_path in image_paths:
        try:
            colors = extract_dominant_colors(str(image_path), number_of_colors=5)
        except (OSError, ValueError) as exc:
            raise ColorInferenceError(
                f"Could not extract colours from {image_path}"
            ) from exc
        if len(colors) != 5:
            raise ColorInferenceError(
                f"Expected 5 dominant colours for {image_path}, got {len(colors)}."
            )
        records.append({
            "color_1_hex": colors[0]["hex"],
        })
    return records
