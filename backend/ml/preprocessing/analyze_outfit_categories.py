
import json
import os
from collections import Counter

# Dataset directory
DATA_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "datasets"
)

# Load item metadata
metadata_path = os.path.join(
    DATA_DIR,
    "polyvore_item_metadata.json"
)

with open(metadata_path, "r", encoding="utf-8") as file:
    metadata = json.load(file)

# Load training outfits
train_path = os.path.join(DATA_DIR, "train.json")

with open(train_path, "r", encoding="utf-8") as file:
    outfits = json.load(file)

print("=" * 55)
print("POLYVORE OUTFIT CATEGORY ANALYSIS")
print("=" * 55)

print(f"\nTotal outfits: {len(outfits)}")
print(f"Total metadata items: {len(metadata)}")

# Count categories across all outfits
category_counts = Counter()
outfit_size_counts = Counter()
missing_items = 0

# Count category combinations
category_combinations = Counter()

for outfit in outfits:

    items = outfit.get("items", [])

    outfit_categories = []

    for item in items:

        item_id = str(item.get("item_id"))

        item_data = metadata.get(item_id)

        if item_data is None:
            missing_items += 1
            continue

        category = item_data.get("semantic_category")

        if category:
            category_counts[category] += 1
            outfit_categories.append(category)

    # Count number of items per outfit
    outfit_size_counts[len(items)] += 1

    # Count category combinations within each outfit
    unique_categories = sorted(set(outfit_categories))

    for i in range(len(unique_categories)):
        for j in range(i + 1, len(unique_categories)):
            pair = (
                unique_categories[i],
                unique_categories[j]
            )
            category_combinations[pair] += 1


# Display results
print("\n1. CATEGORY FREQUENCY")
print("-" * 55)

for category, count in category_counts.most_common():
    print(f"{category:20} {count}")


print("\n2. OUTFIT SIZE DISTRIBUTION")
print("-" * 55)

for size, count in sorted(outfit_size_counts.items()):
    print(f"{size} items: {count} outfits")


print("\n3. MOST COMMON CATEGORY COMBINATIONS")
print("-" * 55)

for pair, count in category_combinations.most_common(15):
    print(f"{pair[0]} + {pair[1]}: {count} outfits")


print("\n4. DATA QUALITY")
print("-" * 55)

print(f"Total outfits: {len(outfits)}")
print(f"Missing metadata items: {missing_items}")
print(f"Items with valid categories: {sum(category_counts.values())}")

print("\nAnalysis completed.")
