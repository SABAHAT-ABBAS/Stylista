import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
import numpy as np

# Allow importing the existing colour analysis module
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing.extract_colors import extract_dominant_colors


ML_DIR = Path(__file__).resolve().parents[1]
IMAGE_DIR = ML_DIR / "datasets" / "required_images"
LEGACY_IMAGE_DIR = ML_DIR / "datasets" / "images"
OUTPUT_FILE = ML_DIR / "features" / "color_features.csv"

NUMBER_OF_COLORS = 5


def main():
    image_paths = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    print(f"Images found: {len(image_paths)}")

    records = []
    existing_ids: set[str] = set()
    if OUTPUT_FILE.is_file():
        existing_frame = pd.read_csv(OUTPUT_FILE, dtype={"item_id": str})
        records.extend(existing_frame.to_dict(orient="records"))
        existing_ids = set(existing_frame["item_id"].fillna("").str.strip()) - {""}
    image_paths = [
        path for path in image_paths if path.stem not in existing_ids
    ]

    for count, image_path in enumerate(image_paths, start=1):
        try:
            colors = extract_dominant_colors(
                str(image_path),
                number_of_colors=NUMBER_OF_COLORS
            )

            record = {
                "item_id": image_path.stem
            }

            for i, color in enumerate(colors, start=1):
                record[f"color_{i}_name"] = color["name"]
                record[f"color_{i}_hex"] = color["hex"]
                record[f"color_{i}_percentage"] = color["percentage"]

                record[f"color_{i}_hue"] = color["hsv"]["hue"]
                record[f"color_{i}_saturation"] = color["hsv"]["saturation"]
                record[f"color_{i}_value"] = color["hsv"]["value"]

            records.append(record)

        except Exception as error:
            print(f"Error processing {image_path.name}: {error}")

        if count % 25 == 0:
            print(f"Processed {count}/{len(image_paths)} images")

    dataframe = pd.DataFrame(records)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(OUTPUT_FILE, index=False)

    print("\nColour feature extraction completed!")
    print("Successfully processed:", len(dataframe))
    print("Feature columns:", len(dataframe.columns))
    print("Saved to:", OUTPUT_FILE.resolve())


if __name__ == "__main__":
    main()
