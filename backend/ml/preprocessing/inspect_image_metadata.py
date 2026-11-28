
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets")

FILE_PATH = os.path.join(
    DATA_DIR,
    "polyvore_item_metadata.json"
)

print("Loading metadata...")

with open(FILE_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

print("\nTotal items:", len(metadata))

# Inspect the first five records
print("\nFIRST FIVE ITEM RECORDS")
print("=" * 60)

for item_id, item_data in list(metadata.items())[:5]:

    print("\nItem ID:", item_id)

    for key, value in item_data.items():
        print(f"{key}: {value}")

# Find fields that might contain image information
print("\nPOSSIBLE IMAGE-RELATED FIELDS")
print("=" * 60)

all_keys = set()

for item_data in metadata.values():
    all_keys.update(item_data.keys())

for key in sorted(all_keys):
    if any(word in key.lower() for word in
           ["image", "img", "photo", "url", "picture"]):
        print(key)

print("\nInspection completed.")
