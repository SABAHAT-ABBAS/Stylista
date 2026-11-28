
import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "datasets"

metadata_path = DATASET_DIR / "polyvore_item_metadata.json"
compatibility_path = DATASET_DIR / "compatibility_train.txt"

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

print("METADATA KEY INSPECTION")
print("Total metadata records:", len(metadata))

print("\nFirst 10 metadata keys:")
for key in list(metadata.keys())[:10]:
    print(key)

first_key = next(iter(metadata))
print("\nFirst metadata record:")
print(json.dumps(metadata[first_key], indent=2))

print("\nCOMPATIBILITY ID INSPECTION")

with open(compatibility_path, "r", encoding="utf-8") as file:
    first_line = file.readline().strip()

tokens = first_line.split()

print("Original record:", first_line)
print("Label:", tokens[0])
print("Item identifiers:")

for item_id in tokens[1:]:
    print(item_id)
