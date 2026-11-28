
import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "datasets"

SPLITS = ["train", "valid", "test"]


def verify_split(split):
    outfit_path = DATASET_DIR / f"{split}.json"
    compatibility_path = DATASET_DIR / f"compatibility_{split}.txt"

    with open(outfit_path, "r", encoding="utf-8") as file:
        outfits = json.load(file)

    with open(compatibility_path, "r", encoding="utf-8") as file:
        compatibility_lines = file.readlines()

    # Build identifier-to-item mapping.
    mapping = {}

    for outfit in outfits:
        set_id = str(outfit["set_id"])

        for item in outfit.get("items", []):
            reference = f"{set_id}_{item['index']}"
            mapping[reference] = str(item["item_id"])

    total = 0
    matched = 0

    for line in compatibility_lines:
        tokens = line.strip().split()

        for reference in tokens[1:]:
            total += 1

            if reference in mapping:
                matched += 1

    coverage = matched / total * 100 if total else 0

    print(f"\n{split.upper()} SPLIT")
    print("Outfits:", len(outfits))
    print("Compatibility records:", len(compatibility_lines))
    print("Item references:", total)
    print("Mapped references:", matched)
    print("Unmapped references:", total - matched)
    print(f"Mapping coverage: {coverage:.2f}%")


if __name__ == "__main__":
    for split in SPLITS:
        verify_split(split)
