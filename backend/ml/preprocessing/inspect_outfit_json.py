
import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parents[1] / "datasets"

file_path = DATASET_DIR / "train.json"

with open(file_path, "r", encoding="utf-8") as file:
    outfits = json.load(file)

print("Total outfits:", len(outfits))

print("\nFirst outfit:")
print(json.dumps(outfits[0], indent=2))

print("\nFirst outfit ID:")
print(outfits[0].get("set_id"))

print("\nFirst outfit items:")

for item in outfits[0].get("items", []):
    print(item)
