
import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "datasets"

OUTFIT_PATH = DATASET_DIR / "train.json"
METADATA_PATH = DATASET_DIR / "polyvore_item_metadata.json"
COMPATIBILITY_PATH = DATASET_DIR / "compatibility_train.txt"


def build_mapping():
    print("Loading outfit data...")

    with open(OUTFIT_PATH, "r", encoding="utf-8") as file:
        outfits = json.load(file)

    print("Loading item metadata...")

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    # Maps identifiers such as 199244701_3 to actual item IDs.
    item_mapping = {}

    for outfit in outfits:
        set_id = str(outfit["set_id"])

        for item in outfit.get("items", []):
            index = item["index"]
            item_id = str(item["item_id"])

            reference = f"{set_id}_{index}"
            item_mapping[reference] = item_id

    print("\nChecking compatibility references...")

    total_references = 0
    matched_references = 0
    metadata_matches = 0
    unmatched_references = []

    with open(COMPATIBILITY_PATH, "r", encoding="utf-8") as file:
        for line in file:
            tokens = line.strip().split()

            for reference in tokens[1:]:
                total_references += 1

                actual_item_id = item_mapping.get(reference)

                if actual_item_id is None:
                    if len(unmatched_references) < 10:
                        unmatched_references.append(reference)
                    continue

                matched_references += 1

                if actual_item_id in metadata:
                    metadata_matches += 1

    print("\n========== MAPPING RESULTS ==========")
    print("Outfits loaded:", len(outfits))
    print("Item references mapped:", len(item_mapping))
    print("Compatibility references:", total_references)
    print("Mapped references:", matched_references)
    print("Unmapped references:", total_references - matched_references)
    print("Mapped items found in metadata:", metadata_matches)

    if total_references:
        print(
            "Mapping coverage:",
            f"{matched_references / total_references * 100:.2f}%"
        )

    if unmatched_references:
        print("\nSample unmapped references:")
        for reference in unmatched_references:
            print(reference)

    print("=====================================")


if __name__ == "__main__":
    build_mapping()
