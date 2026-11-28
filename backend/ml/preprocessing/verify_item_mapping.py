
import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "datasets"

metadata_path = DATASET_DIR / "polyvore_item_metadata.json"
compatibility_path = DATASET_DIR / "compatibility_train.txt"

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

with open(compatibility_path, "r", encoding="utf-8") as file:
    lines = file.readlines()

item_ids = []

for line in lines:
    tokens = line.strip().split()

    if len(tokens) < 2:
        continue

    for token in tokens[1:]:
        item_id = token.rsplit("_", 1)[0]
        item_ids.append(item_id)

unique_ids = set(item_ids)
matched_ids = unique_ids.intersection(metadata.keys())

print("========== ITEM MAPPING VERIFICATION ==========")
print("Total item references:", len(item_ids))
print("Unique item IDs:", len(unique_ids))
print("Matched metadata IDs:", len(matched_ids))
print("Unmatched item IDs:", len(unique_ids) - len(matched_ids))

if unique_ids:
    percentage = len(matched_ids) / len(unique_ids) * 100
    print(f"Metadata coverage: {percentage:.2f}%")

print("\nSample ID checks:")

for item_id in list(unique_ids)[:10]:
    print(
        item_id,
        "FOUND" if item_id in metadata else "NOT FOUND"
    )

print("==============================================")
