
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

FILE_PATH = os.path.join(
    BASE_DIR,
    "features",
    "train_labeled_features.csv"
)

df = pd.read_csv(FILE_PATH)

print("=" * 55)
print("LABELED DATASET ANALYSIS")
print("=" * 55)

# 1. Label distribution
print("\n1. LABEL DISTRIBUTION")
print(df["label"].value_counts())

# 2. Average outfit size by label
print("\n2. AVERAGE NUMBER OF ITEMS")
print(df.groupby("label")["total_items"].mean())

# 3. Average category diversity
print("\n3. AVERAGE CATEGORY DIVERSITY")
print(df.groupby("label")["category_diversity"].mean())

# 4. Category count comparison
category_columns = [
    col for col in df.columns if col.endswith("_count")
]

print("\n4. CATEGORY COUNTS BY LABEL")
print(df.groupby("label")[category_columns].mean().T)

# 5. Category proportion comparison
proportion_columns = [
    col for col in df.columns if col.endswith("_proportion")
]

print("\n5. CATEGORY PROPORTIONS BY LABEL")
print(df.groupby("label")[proportion_columns].mean().T)

# 6. Category pair comparison
pair_columns = [
    col for col in df.columns if col.startswith("has_")
]

print("\n6. CATEGORY PAIR FREQUENCY BY LABEL")
print(df.groupby("label")[pair_columns].mean().T)

print("\nAnalysis completed.")
