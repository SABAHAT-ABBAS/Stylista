
from pathlib import Path
from collections import Counter

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "datasets"
    / "compatibility_train.txt"
)


def analyze_dataset():
    labels = Counter()
    item_counts = Counter()
    malformed = []
    total_records = 0

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            tokens = line.strip().split()

            if len(tokens) < 3:
                malformed.append(line_number)
                continue

            try:
                label = int(tokens[0])
            except ValueError:
                malformed.append(line_number)
                continue

            if label not in (0, 1):
                malformed.append(line_number)
                continue

            item_ids = tokens[1:]

            labels[label] += 1
            item_counts[len(item_ids)] += 1
            total_records += 1

    print("\n========== POLYVORE DATASET ANALYSIS ==========")
    print("Total valid records:", total_records)

    print("\nCompatibility labels:")
    print("Compatible (1):", labels[1])
    print("Incompatible (0):", labels[0])

    print("\nLabel distribution:")

    for label, count in sorted(labels.items()):
        percentage = count / total_records * 100
        print(f"Label {label}: {percentage:.2f}%")

    print("\nItems per outfit:")

    for count, frequency in sorted(item_counts.items()):
        print(f"{count} items: {frequency} outfits")

    print("\nMalformed records:", len(malformed))

    if malformed:
        print("First malformed lines:", malformed[:10])


if __name__ == "__main__":
    analyze_dataset()
