
import json
from pathlib import Path
from collections import Counter

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "polyvore_item_metadata.json"
)


def analyze_metadata():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    print("\n========== POLYVORE METADATA ANALYSIS ==========")
    print("Total records:", len(metadata))

    field_counts = Counter()
    categories = Counter()

    for item in metadata.values():
        for field in [
            "url_name",
            "description",
            "catgeories",
            "title",
            "related",
            "category_id",
            "semantic_category",
        ]:
            value = item.get(field)
            if value is not None and str(value).strip():
                field_counts[field] += 1

        category = item.get("semantic_category", "").strip()

        if category:
            categories[category] += 1

    print("\nField completeness:")

    for field in [
        "url_name",
        "description",
        "catgeories",
        "title",
        "related",
        "category_id",
        "semantic_category",
    ]:
        count = field_counts[field]
        percentage = count / len(metadata) * 100
        print(f"{field}: {count} ({percentage:.2f}%)")

    print("\nUnique semantic categories:", len(categories))

    print("\nMost common semantic categories:")

    for category, count in categories.most_common(20):
        print(f"{category}: {count}")

    print("\n===============================================")


if __name__ == "__main__":
    analyze_metadata()
