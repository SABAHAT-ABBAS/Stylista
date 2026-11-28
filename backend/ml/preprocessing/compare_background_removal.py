import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from rembg import new_session, remove
from rembg.sessions.u2net import U2netSession


ML_DIR = Path(__file__).resolve().parents[1]
FEATURES_DIR = ML_DIR / "features"
IMAGE_DIR = ML_DIR / "datasets" / "images"
DIAGNOSTICS_DIR = FEATURES_DIR / "phase3_diagnostics_v1"
OUTPUT_DIR = DIAGNOSTICS_DIR / "background_removal"
MODEL_NAME = "u2net"
SAMPLE_SIZE = 12

sys.path.insert(0, str(ML_DIR))
from preprocessing.extract_colors import extract_dominant_colors


def _sample_paths() -> list[Path]:
    candidates = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not candidates:
        raise FileNotFoundError(f"No images available for comparison in {IMAGE_DIR}")
    count = min(SAMPLE_SIZE, len(candidates))
    if count == 1:
        return candidates
    indices = [round(index * (len(candidates) - 1) / (count - 1)) for index in range(count)]
    return [candidates[index] for index in indices]


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite background experiment: {OUTPUT_DIR}")

    cached_model = U2netSession.resolve_existing(f"{MODEL_NAME}.onnx")
    if cached_model is None:
        raise FileNotFoundError(
            f"rembg model {MODEL_NAME!r} is not cached; refusing to download it. "
            "Cache the model explicitly before running this experiment."
        )

    selected_paths = _sample_paths()
    OUTPUT_DIR.mkdir(parents=True)
    removed_dir = OUTPUT_DIR / "removed"
    removed_dir.mkdir()
    preview_dir = OUTPUT_DIR / "previews"
    preview_dir.mkdir()

    session = new_session(MODEL_NAME, providers=["CPUExecutionProvider"])
    records: list[dict[str, object]] = []
    preview_tiles: list[Image.Image] = []

    try:
        for image_path in selected_paths:
            with Image.open(image_path) as source:
                original = source.convert("RGB")
            removed = remove(original, session=session)
            if not isinstance(removed, Image.Image):
                raise TypeError(f"rembg returned an unexpected result for {image_path}")
            removed = removed.convert("RGBA")

            removed_path = removed_dir / f"{image_path.stem}.png"
            removed.save(removed_path, format="PNG")

            white_background = Image.new("RGBA", removed.size, (255, 255, 255, 255))
            white_background.alpha_composite(removed)
            foreground = white_background.convert("RGB")
            foreground_path = removed_dir / f"{image_path.stem}_white.png"
            foreground.save(foreground_path, format="PNG")

            original_colors = extract_dominant_colors(str(image_path), number_of_colors=5)
            foreground_colors = extract_dominant_colors(str(foreground_path), number_of_colors=5)
            original_top = original_colors[0]
            foreground_top = foreground_colors[0]
            original_rgb = original_top["rgb"]
            foreground_rgb = foreground_top["rgb"]
            top_rgb_distance = sum(
                (int(a) - int(b)) ** 2 for a, b in zip(original_rgb, foreground_rgb)
            ) ** 0.5 / (3 * 255**2) ** 0.5

            preview = Image.new("RGB", (640, 280), "white")
            original_thumb = original.copy()
            foreground_thumb = foreground.copy()
            original_thumb.thumbnail((300, 240))
            foreground_thumb.thumbnail((300, 240))
            preview.paste(original_thumb, (10, 28))
            preview.paste(foreground_thumb, (330, 28))
            draw = ImageDraw.Draw(preview)
            draw.text((10, 8), f"Original: {image_path.stem}", fill="black", font=ImageFont.load_default())
            draw.text((330, 8), "rembg foreground on white", fill="black", font=ImageFont.load_default())
            preview_path = preview_dir / f"{image_path.stem}.jpg"
            preview.save(preview_path, quality=90)
            preview_tiles.append(preview.copy())

            records.append(
                {
                    "item_id": image_path.stem,
                    "source_image": str(image_path),
                    "removed_rgba_image": str(removed_path),
                    "foreground_white_image": str(foreground_path),
                    "preview": str(preview_path),
                    "original_top_color_hex": original_top["hex"],
                    "foreground_top_color_hex": foreground_top["hex"],
                    "original_top_color_percentage": original_top["percentage"],
                    "foreground_top_color_percentage": foreground_top["percentage"],
                    "top_color_rgb_distance_normalized": top_rgb_distance,
                    "top_color_percentage_point_change": (
                        foreground_top["percentage"] - original_top["percentage"]
                    ),
                    "original_top_five_percentages_sum": sum(
                        color["percentage"] for color in original_colors
                    ),
                    "foreground_top_five_percentages_sum": sum(
                        color["percentage"] for color in foreground_colors
                    ),
                }
            )
            original.close()
            removed.close()
            white_background.close()
            foreground.close()

        contact_sheet = Image.new("RGB", (1280, ((len(preview_tiles) + 1) // 2) * 280), "white")
        for index, tile in enumerate(preview_tiles):
            contact_sheet.paste(tile, ((index % 2) * 640, (index // 2) * 280))
            tile.close()
        contact_sheet.save(OUTPUT_DIR / "comparison_contact_sheet.jpg", quality=90)

        with (OUTPUT_DIR / "color_comparison.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

        (OUTPUT_DIR / "experiment_report.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "model": MODEL_NAME,
                    "cached_model_path": str(cached_model),
                    "execution_provider": "CPUExecutionProvider",
                    "sample_size": len(records),
                    "color_extraction": {
                        "function": "extract_dominant_colors",
                        "number_of_colors": 5,
                        "thumbnail_size": [200, 200],
                        "kmeans_random_state": 42,
                        "kmeans_n_init": 10,
                    },
                    "decision": (
                        "Exploratory comparison only; no foreground-aware color "
                        "feature dataset was generated or substituted."
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    finally:
        del session

    print(f"Background removal comparison saved to {OUTPUT_DIR}")
    print(f"Sample images compared: {len(records)}")


if __name__ == "__main__":
    main()
