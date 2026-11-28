
import json
import os
import pandas as pd
from itertools import combinations

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets")

TRAIN_FILE = os.path.join(DATA_DIR, "train.json")
METADATA_FILE = os.path.join(
    DATA_DIR, "polyvore_item_metadata.json"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "features")
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "train_outfit_features.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("Loading dataset...")

with open(TRAIN_FILE, "r", encoding="utf-8") as file:
    outfits = json.load(file)

with open(METADATA_FILE, "r", encoding="utf-8") as file:
    metadata = json.load(file)

print(f"Loaded {len(outfits)} outfits.")
print(f"Loaded {len(metadata)} metadata records.")


# --------------------------------------------------
# 3. DEFINE FASHION CATEGORIES
# --------------------------------------------------

categories = [
    "shoes",
    "bags",
    "jewellery",
    "tops",
    "bottoms",
    "all-body",
    "outerwear",
    "sunglasses",
    "hats",
    "accessories",
    "scarves"
]


# --------------------------------------------------
# 4. EXTRACT NUMERICAL FEATURES
# --------------------------------------------------

print("\nExtracting outfit features...")

all_features = []

for outfit in outfits:

    items = outfit.get("items", [])

    category_counts = {
        category: 0 for category in categories
    }

    valid_categories = []

    for item in items:

        item_id = str(item.get("item_id"))

        item_data = metadata.get(item_id)

        if item_data is None:
            continue

        category = item_data.get("semantic_category")

        if category in category_counts:
            category_counts[category] += 1
            valid_categories.append(category)

    # Start one feature record for this outfit
    features = {
        "set_id": outfit.get("set_id"),
        "total_items": len(items),
        "valid_items": len(valid_categories),
        "category_diversity": len(set(valid_categories))
    }

    # Add category counts and proportions
    for category in categories:

        count = category_counts[category]

        features[f"{category}_count"] = count

        if len(items) > 0:
            features[f"{category}_proportion"] = (
                count / len(items)
            )
        else:
            features[f"{category}_proportion"] = 0

    # Add category-pair presence features
    present_categories = sorted(set(valid_categories))

    for category_a, category_b in combinations(categories, 2):

        feature_name = (
            f"has_{category_a}_{category_b}"
        )

        features[feature_name] = int(
            category_a in present_categories
            and category_b in present_categories
        )

    all_features.append(features)


# --------------------------------------------------
# 5. CREATE DATAFRAME
# --------------------------------------------------

print("Creating feature table...")

df = pd.DataFrame(all_features)

# --------------------------------------------------
# 6. SAVE CSV
# --------------------------------------------------

df.to_csv(OUTPUT_FILE, index=False)

print("\nFeature extraction completed successfully.")

print(f"Total outfit rows: {len(df)}")
print(f"Total feature columns: {len(df.columns)}")
print(f"Output file: {OUTPUT_FILE}")

print("\nFirst five rows:")
print(df.head().to_string(index=False))

print("\nMissing values:")
print(df.isnull().sum().sum())
