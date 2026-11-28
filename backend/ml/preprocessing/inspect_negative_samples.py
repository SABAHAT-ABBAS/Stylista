
import os
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets")

FILE_PATH = os.path.join(
    DATA_DIR, "compatibility_train.txt"
)

positive_sizes = Counter()
negative_sizes = Counter()

positive_examples = []
negative_examples = []

with open(FILE_PATH, "r", encoding="utf-8") as file:

    for line in file:
        parts = line.strip().split()

        if len(parts) < 3:
            continue

        label = int(parts[0])
        references = parts[1:]

        if label == 1:
            positive_sizes[len(references)] += 1
            if len(positive_examples) < 5:
                positive_examples.append(references)

        elif label == 0:
            negative_sizes[len(references)] += 1
            if len(negative_examples) < 5:
                negative_examples.append(references)


print("=" * 55)
print("NEGATIVE SAMPLE INSPECTION")
print("=" * 55)

print("\n1. POSITIVE OUTFIT SIZE DISTRIBUTION")
for size, count in sorted(positive_sizes.items()):
    print(f"{size} items: {count}")

print("\n2. NEGATIVE OUTFIT SIZE DISTRIBUTION")
for size, count in sorted(negative_sizes.items()):
    print(f"{size} items: {count}")

print("\n3. POSITIVE EXAMPLES")
for example in positive_examples:
    print(example)

print("\n4. NEGATIVE EXAMPLES")
for example in negative_examples:
    print(example)

print("\n5. SAMPLE REFERENCE COMPARISON")

for index in range(min(5, len(positive_examples),
                       len(negative_examples))):

    print(f"\nComparison {index + 1}")
    print("Positive:", positive_examples[index])
    print("Negative:", negative_examples[index])

print("\nInspection completed.")
